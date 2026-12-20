"""Tests for Windows CLI path hardening in check_boundary.py (Issue #99).

Covers:
1. Lexical rejection of Windows UNC, device/pipe, NT namespace, and alternate-data-stream paths
   before any OS resolution, stat, open, or Win32 API call (SX-2 / SN-1).
2. Fail-closed stop in _find_cwd_ancestor on any link, junction, or non-directory on non-.git trees (SC-4).
3. Inner-CWD parent symlink/junction detection strictly below repo root across all CLI path spellings,
   while continuing to allow symlinks/junctions strictly above repo root (3-N-4).
"""

from __future__ import annotations

import contextlib
import ctypes
import io
import os
import shutil
import stat
import struct
import sys
import tempfile
import unittest
import unittest.mock
from collections.abc import Callable, Iterator
from pathlib import Path, PosixPath, PureWindowsPath
from typing import Any

import check_boundary
from check_boundary import check, check_config

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORKFLOW_PATH = ROOT / ".github" / "workflows" / "claude-review.yml"
CONFIG_OK = b'{"version": 1, "excluded": []}\n'


def _valid_workflow_bytes() -> bytes:
    return WORKFLOW_PATH.read_bytes()


def _unlink_links(links: list[Path]) -> None:
    isjunction = getattr(os.path, "isjunction", None)
    for link in reversed(links):
        try:
            if isjunction and isjunction(link):
                os.rmdir(link)
            elif link.is_symlink():
                if os.name == "nt" and link.is_dir():
                    os.rmdir(link)
                else:
                    link.unlink()
        except OSError:
            pass


def _rmtree_safe(root: Path, links: list[Path]) -> None:
    _unlink_links(links)

    def _chmod_and_retry(func: Callable[[str], Any], path: str, _exc: Any) -> None:
        try:
            os.chmod(path, 0o700)
            func(path)
        except OSError:
            pass

    if sys.version_info >= (3, 12):
        shutil.rmtree(root, onexc=_chmod_and_retry)
    else:
        shutil.rmtree(root, onerror=_chmod_and_retry)


def _create_windows_junction(link: Path, target: Path) -> None:
    """Create an NTFS directory junction (IO_REPARSE_TAG_MOUNT_POINT) using Win32 DeviceIoControl."""
    win_dll_cls = getattr(ctypes, "WinDLL", None)
    if win_dll_cls is None:
        raise unittest.SkipTest("Win32 ctypes.WinDLL is only available on Windows")
    kernel32 = win_dll_cls("kernel32", use_last_error=True)
    link.mkdir()
    target_abs = os.path.abspath(os.fspath(target))
    print_name = target_abs
    sub_name = "\\??\\" + target_abs
    sub_bytes = sub_name.encode("utf-16-le")
    print_bytes = print_name.encode("utf-16-le")
    path_buf = sub_bytes + b"\x00\x00" + print_bytes + b"\x00\x00"
    reparse_data_len = 8 + len(path_buf)
    header = struct.pack(
        "<LHHHHHH",
        0xA0000003,  # IO_REPARSE_TAG_MOUNT_POINT
        reparse_data_len,
        0,
        0,
        len(sub_bytes),
        len(sub_bytes) + 2,
        len(print_bytes),
    )
    payload = header + path_buf

    generic_write = 0x40000000
    file_share_all = 0x00000007
    open_existing = 3
    flags = 0x02000000 | 0x00200000  # FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT
    fsctl_set_reparse_point = 0x000900A4
    invalid_handle = ctypes.c_void_p(-1).value

    create_file = kernel32.CreateFileW
    create_file.argtypes = [
        ctypes.c_wchar_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
    ]
    create_file.restype = ctypes.c_void_p

    device_io = kernel32.DeviceIoControl
    device_io.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_void_p,
    ]
    device_io.restype = ctypes.c_int

    close_handle = kernel32.CloseHandle
    close_handle.argtypes = [ctypes.c_void_p]
    close_handle.restype = ctypes.c_int

    handle = create_file(os.fspath(link), generic_write, file_share_all, None, open_existing, flags, None)
    if not handle or handle == invalid_handle:
        link.rmdir()
        raise OSError(f"CreateFileW failed for junction {link}: err={ctypes.get_last_error()}")
    try:
        returned = ctypes.c_uint32(0)
        ok = device_io(handle, fsctl_set_reparse_point, payload, len(payload), None, 0, ctypes.byref(returned), None)
        if not ok:
            raise OSError(f"FSCTL_SET_REPARSE_POINT failed for {link}: err={ctypes.get_last_error()}")
    except Exception:
        close_handle(handle)
        try:
            link.rmdir()
        except OSError:
            pass
        raise
    close_handle(handle)


class _DriveRelativeProxy:
    """Minimal os.PathLike stand-in for a Windows drive-relative path like C:claude-review.yml on POSIX."""

    def __init__(self, raw: str, drive: str, tail: tuple[str, ...]) -> None:
        self._raw = raw
        self.drive = drive
        self.root = ""
        self.anchor = drive
        self.parts = (drive, *tail)

    def __fspath__(self) -> str:
        return self._raw


class _SimDriveAnchor(PosixPath):
    """PosixPath('.') stand-in for drive 'C:' so abspath('C:') resolves to logical CWD on POSIX."""

    def with_segments(self, *pathsegments: Any) -> PosixPath:
        return PosixPath(*pathsegments)


class _WindowsSimContext:
    """Simulate Windows logical CWD preservation on POSIX with real on-disk symlinks."""

    def __init__(self, logical_cwd: Path, real_cwd: Path) -> None:
        self.logical_cwd = logical_cwd
        self.real_cwd = real_cwd
        self._stack = contextlib.ExitStack()
        self._prev_cwd = os.getcwd()

    def __enter__(self) -> _WindowsSimContext:
        os.chdir(self.real_cwd)
        orig_abspath = os.path.abspath
        orig_realpath = os.path.realpath
        logical_str = os.fspath(self.logical_cwd)
        real_str = os.fspath(self.real_cwd)

        def _fake_abspath(path: Any) -> str:
            if isinstance(path, _SimDriveAnchor):
                return logical_str
            text = os.fspath(path)
            if text in (".", "C:", "c:"):
                return logical_str
            if text.startswith("/"):
                return text
            return orig_abspath(os.path.join(logical_str, text))

        def _fake_realpath(path: Any, *, strict: bool = False) -> Any:
            if isinstance(path, _SimDriveAnchor):
                target: Any = real_str
            else:
                text = os.fspath(path)
                if isinstance(text, bytes):
                    target = text
                elif text in ("", ".", "C:", "c:"):
                    target = real_str
                elif os.path.isabs(text):
                    target = text
                else:
                    target = os.path.join(real_str, text)
            with unittest.mock.patch.object(os.path, "abspath", orig_abspath):
                return orig_realpath(target, strict=strict)

        def _fake_path(*args: Any) -> Any:
            if len(args) == 1 and isinstance(args[0], str):
                raw = args[0]
                if raw in ("C:", "c:"):
                    return _SimDriveAnchor(".")
                if len(raw) > 2 and raw[0] in ("C", "c") and raw[1] == ":" and raw[2] not in ("/", "\\"):
                    tail = tuple(part for part in raw[2:].replace("\\", "/").split("/") if part and part != ".")
                    return _DriveRelativeProxy(raw, raw[:2], tail)
            return PosixPath(*args)

        class _SimPathFactory:
            def __new__(cls, *args: Any) -> Any:
                return _fake_path(*args)

            @staticmethod
            def cwd() -> Path:
                return PosixPath(logical_str)

        self._stack.enter_context(unittest.mock.patch.object(os, "name", "nt"))
        self._stack.enter_context(unittest.mock.patch.object(check_boundary, "_USE_DIR_FD", False))
        self._stack.enter_context(unittest.mock.patch.object(check_boundary, "Path", _SimPathFactory))
        self._stack.enter_context(unittest.mock.patch.object(os.path, "abspath", side_effect=_fake_abspath))
        self._stack.enter_context(unittest.mock.patch.object(os.path, "realpath", side_effect=_fake_realpath))
        return self

    def __exit__(self, *exc: Any) -> None:
        try:
            self._stack.close()
        finally:
            os.chdir(self._prev_cwd)


class WindowsCliHardeningSimulatedTest(unittest.TestCase):
    """Cross-platform tests covering SX-2/SN-1, SC-4, and 3-N-4 under simulated Windows semantics."""

    def _symlink_or_skip(self, link: Path, target: Path | str, links: list[Path], is_dir: bool = False) -> None:
        try:
            link.symlink_to(target, target_is_directory=is_dir)
            links.append(link)
        except OSError:
            self.skipTest("this account cannot create symlinks")

    def test_windows_unc_device_pipe_nt_and_ads_rejected_lexically_before_os_calls(self) -> None:
        # SX-2 / SN-1: UNC, device/pipe, NT object namespace, and colon/ADS spellings must fail lexically
        # with exit 2 and fixed text BEFORE any cwd, abspath, realpath, lstat, stat, or open call.
        bad_paths = [
            r"\\server\share\claude-review.yml",
            "//server/share/claude-review.yml",
            r"\/server\share\claude-review.yml",
            r"/\server/share/claude-review.yml",
            r"\\server\share\\",
            r"\\.\pipe\mas_sn_probe",
            "//./pipe/mas_sn_probe",
            r"\\?\pipe\mas_sn_probe",
            "//?/pipe/mas_sn_probe",
            r"\\?\UNC\server\share\claude-review.yml",
            r"\\?\C:\repo\.github\workflows\claude-review.yml",
            r"\\?\GLOBALROOT\Device\NamedPipe\mas_sn_probe",
            r"\??\C:\repo\.github\workflows\claude-review.yml",
            "/??/C:/repo/.github/workflows/claude-review.yml",
            r"\??\pipe\mas_sn_probe",
            r"\??",
            "/??",
            "claude-review.yml:stream",
            r"C:\repo\.github\workflows\claude-review.yml:stream",
            "C:claude-review.yml:stream",
            "C::stream",
            "1:claude-review.yml",
            ":claude-review.yml",
            "dir:ads\\claude-review.yml",
            "\\\\",
            "//",
        ]

        os_calls: list[tuple[str, Any]] = []

        def _spy(name: str) -> Callable[..., Any]:
            def _record(*args: Any, **kwargs: Any) -> Any:
                os_calls.append((name, args))
                raise OSError(f"unexpected OS call {name}({args!r}, {kwargs!r})")

            return _record

        class _SimWinPath(PureWindowsPath):
            @classmethod
            def cwd(cls) -> PureWindowsPath:
                return _spy("Path.cwd")()

        with (
            unittest.mock.patch.object(os, "name", "nt"),
            unittest.mock.patch.object(check_boundary, "_USE_DIR_FD", False),
            unittest.mock.patch.object(check_boundary, "Path", _SimWinPath),
            unittest.mock.patch.object(os.path, "realpath", side_effect=_spy("realpath")),
            unittest.mock.patch.object(os.path, "abspath", side_effect=_spy("abspath")),
            unittest.mock.patch.object(os, "lstat", side_effect=_spy("lstat")),
            unittest.mock.patch.object(os, "stat", side_effect=_spy("stat")),
            unittest.mock.patch.object(os, "open", side_effect=_spy("open")),
            unittest.mock.patch.object(Path, "cwd", side_effect=_spy("Path.cwd")),
        ):
            for raw in bad_paths:
                for is_config, label in ((False, "the workflow"), (True, "the review config")):
                    with self.subTest(entry="cli", raw=raw, is_config=is_config):
                        os_calls.clear()
                        code, msgs = check_boundary._check_cli_target(raw, is_config)
                        self.assertEqual(code, 2, f"{raw!r}: {msgs}")
                        self.assertEqual(msgs, [f"{label} can't be read"], f"{raw!r}: {msgs}")
                        self.assertEqual(os_calls, [], f"{raw!r} triggered OS calls: {os_calls}")

                path_obj: Any = _SimWinPath(raw)
                for fn, label in ((check, "the workflow"), (check_config, "the review config")):
                    with self.subTest(entry=fn.__name__, raw=raw):
                        os_calls.clear()
                        code, msgs = fn(path_obj)
                        self.assertEqual(code, 2, f"{raw!r}: {msgs}")
                        self.assertEqual(msgs, [f"{label} can't be read"], f"{raw!r}: {msgs}")
                        self.assertEqual(os_calls, [], f"{raw!r} triggered OS calls: {os_calls}")

    def test_posix_colon_in_filename_is_not_blocked_by_windows_lexical_check(self) -> None:
        if os.name == "nt":
            self.skipTest("colons are not valid filename characters on Windows")
        valid_bytes = _valid_workflow_bytes()
        with tempfile.TemporaryDirectory(prefix="fdev99-posix-colon-") as tmp:
            target = Path(tmp) / "wf:valid.yml"
            target.write_bytes(valid_bytes)
            code, msgs = check_boundary._check_cli_target(str(target), False)
            self.assertEqual(code, 0, msgs)

    def test_windows_main_stubbed_check_still_sanitizes_ok_line(self) -> None:
        # Non-drive colons are rejected lexically inside _valid_fs_path (zero OS calls) without breaking
        # main()'s stubbed OK-line sanitization test on Windows (BoundaryTest.test_the_ok_line_is_one_line).
        out = io.StringIO()
        with (
            unittest.mock.patch.object(os, "name", "nt"),
            unittest.mock.patch.object(check_boundary, "check", return_value=(0, [])),
            contextlib.redirect_stdout(out),
        ):
            code = check_boundary.main(["check_boundary.py", "a\n::error::b##[error]c\ud800d"])
        self.assertEqual(code, 0)
        self.assertEqual(len(out.getvalue().splitlines()), 1, out.getvalue())
        self.assertNotRegex(out.getvalue().rstrip("\n"), r"::|##|[\x00-\x1f\x7f-\x9f\u2028\u2029\ud800-\udfff]")

    def test_find_cwd_ancestor_stops_at_symlink_without_traversing_child_on_non_git_tree(self) -> None:
        # SC-4: on an unpacked archive tree with no .git, _find_cwd_ancestor must break on a planted
        # .github symlink instead of continuing and calling os.lstat on .github/workflows.
        valid_bytes = _valid_workflow_bytes()
        root = Path(tempfile.mkdtemp(prefix="fdev99-sc4-"))
        links: list[Path] = []
        try:
            outside = root / "outside"
            (outside / "workflows").mkdir(parents=True)
            (outside / "workflows" / "claude-review.yml").write_bytes(valid_bytes)

            archive = root / "archive"
            archive.mkdir()
            self._symlink_or_skip(archive / ".github", outside, links, is_dir=True)

            other_cwd = root / "other_cwd"
            other_cwd.mkdir()
            other_tmp = root / "other_tmp"
            other_tmp.mkdir()

            target = archive / ".github" / "workflows" / "claude-review.yml"
            forbidden = archive / ".github" / "workflows"
            lstat_seen: list[Path] = []
            orig_lstat = os.lstat

            def _spy_lstat(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
                if "dir_fd" not in kwargs or kwargs["dir_fd"] is None:
                    lstat_seen.append(Path(os.fspath(path)))
                return orig_lstat(path, *args, **kwargs)

            with unittest.mock.patch.object(os, "lstat", side_effect=_spy_lstat):
                matched = check_boundary._find_cwd_ancestor(target.parts, other_cwd, os.stat(other_cwd))
            self.assertEqual(matched, 0)
            traversed = [p for p in lstat_seen if p == forbidden or forbidden in p.parents]
            self.assertEqual(traversed, [], f"_find_cwd_ancestor traversed past .github link: {lstat_seen}")

            lstat_seen.clear()
            with (
                unittest.mock.patch.object(Path, "cwd", return_value=other_cwd),
                unittest.mock.patch.object(tempfile, "gettempdir", return_value=str(other_tmp)),
                unittest.mock.patch.object(os, "lstat", side_effect=_spy_lstat),
            ):
                code, msgs = check_boundary._check_cli_target(str(target), False)
            self.assertEqual(code, 1, msgs)
            self.assertTrue(any("link" in m for m in msgs), msgs)
            traversed_cli = [p for p in lstat_seen if p == forbidden or forbidden in p.parents]
            self.assertEqual(traversed_cli, [], f"CLI check traversed past .github link: {lstat_seen}")
        finally:
            _rmtree_safe(root, links)

    def test_inner_cwd_parent_symlink_below_repo_root_is_refused_all_spellings(self) -> None:
        # 3-N-4: on Windows, Path.cwd() preserves symlink/junction segments inside a repo.
        # Checking from cwd = clone/.github/workflows or clone/.github must still refuse clone/.github -> outside
        # across rooted, relative, drive-relative, subpath, and --config spellings.
        if os.name == "nt":
            self.skipTest("native Windows NTFS junction test covers this directly")
        valid_bytes = _valid_workflow_bytes()
        root = Path(tempfile.mkdtemp(prefix="fdev99-3n4-"))
        links: list[Path] = []
        try:
            outside = root / "outside"
            (outside / "workflows").mkdir(parents=True)
            (outside / "workflows" / "claude-review.yml").write_bytes(valid_bytes)
            (outside / "claude-review-config.json").write_bytes(CONFIG_OK)

            clone = root / "clone"
            (clone / ".git").mkdir(parents=True)
            self._symlink_or_skip(clone / ".github", outside, links, is_dir=True)

            logical_wf_dir = clone / ".github" / "workflows"
            real_wf_dir = outside / "workflows"
            rooted_wf = str(logical_wf_dir / "claude-review.yml")

            with _WindowsSimContext(logical_wf_dir, real_wf_dir):
                for raw in (rooted_wf, "claude-review.yml", "C:claude-review.yml"):
                    with self.subTest(cwd=".github/workflows", raw=raw):
                        code, msgs = check_boundary._check_cli_target(raw, False)
                        self.assertEqual(code, 1, f"{raw!r}: {msgs}")
                        self.assertTrue(any("link" in m for m in msgs), f"{raw!r}: {msgs}")

            logical_gh_dir = clone / ".github"
            with _WindowsSimContext(logical_gh_dir, outside):
                with self.subTest(cwd=".github", raw="workflows/claude-review.yml"):
                    code, msgs = check_boundary._check_cli_target("workflows/claude-review.yml", False)
                    self.assertEqual(code, 1, msgs)
                    self.assertTrue(any("link" in m for m in msgs), msgs)
                with self.subTest(cwd=".github", raw="--config claude-review-config.json"):
                    code, msgs = check_boundary._check_cli_target("claude-review-config.json", True)
                    self.assertEqual(code, 1, msgs)
                    self.assertTrue(any("link" in m for m in msgs), msgs)

            # Adversarial variant: outside/.git (or outside/workflows/.git) is also a .git directory;
            # inner-CWD must still re-anchor at clone and refuse the clone/.github symlink.
            (outside / ".git").mkdir()
            (outside / "workflows" / ".git").mkdir()
            with _WindowsSimContext(logical_wf_dir, real_wf_dir):
                for raw in (rooted_wf, "claude-review.yml", "C:claude-review.yml"):
                    with self.subTest(variant="nested_git_dir_behind_link", raw=raw):
                        code, msgs = check_boundary._check_cli_target(raw, False)
                        self.assertEqual(code, 1, f"{raw!r}: {msgs}")
                        self.assertTrue(any("link" in m for m in msgs), f"{raw!r}: {msgs}")
        finally:
            _rmtree_safe(root, links)

    def test_symlink_strictly_above_repo_root_still_passes_from_inner_cwd(self) -> None:
        # Positive companion to 3-N-4: a symlink strictly ABOVE the repo root must keep passing
        # when checking from inner CWDs (.github and .github/workflows), including valid drive-relative paths.
        if os.name == "nt":
            self.skipTest("native Windows NTFS junction test covers this directly")
        valid_bytes = _valid_workflow_bytes()
        root = Path(tempfile.mkdtemp(prefix="fdev99-above-"))
        links: list[Path] = []
        try:
            real_box = root / "real_box"
            repo = real_box / "repo"
            (repo / ".git").mkdir(parents=True)
            (repo / ".github" / "workflows").mkdir(parents=True)
            (repo / ".github" / "workflows" / "claude-review.yml").write_bytes(valid_bytes)
            (repo / ".github" / "claude-review-config.json").write_bytes(CONFIG_OK)

            link_above = root / "link_above"
            self._symlink_or_skip(link_above, real_box, links, is_dir=True)

            logical_wf_dir = link_above / "repo" / ".github" / "workflows"
            real_wf_dir = repo / ".github" / "workflows"
            with _WindowsSimContext(logical_wf_dir, real_wf_dir):
                for raw in (str(logical_wf_dir / "claude-review.yml"), "claude-review.yml", "C:claude-review.yml"):
                    with self.subTest(cwd=".github/workflows", raw=raw):
                        code, msgs = check_boundary._check_cli_target(raw, False)
                        self.assertEqual(code, 0, f"{raw!r}: {msgs}")
                code_cfg, msgs_cfg = check_boundary._check_cli_target("../claude-review-config.json", True)
                self.assertEqual(code_cfg, 0, msgs_cfg)

            logical_gh_dir = link_above / "repo" / ".github"
            with _WindowsSimContext(logical_gh_dir, repo / ".github"):
                code_wf, msgs_wf = check_boundary._check_cli_target("workflows/claude-review.yml", False)
                self.assertEqual(code_wf, 0, msgs_wf)
                code_cfg, msgs_cfg = check_boundary._check_cli_target("claude-review-config.json", True)
                self.assertEqual(code_cfg, 0, msgs_cfg)
        finally:
            _rmtree_safe(root, links)

    def test_inner_cwd_symlink_with_symlinked_git_and_nested_submodule_refused(self) -> None:
        # Edge cases: (a) a1d repo whose .git is a symlink + .github symlink, (b) submodule .git file inside outer repo.
        if os.name == "nt":
            self.skipTest("POSIX symlink simulation test")
        valid_bytes = _valid_workflow_bytes()
        root = Path(tempfile.mkdtemp(prefix="fdev99-edge-"))
        links: list[Path] = []
        try:
            outside = root / "outside"
            (outside / "workflows").mkdir(parents=True)
            (outside / "workflows" / "claude-review.yml").write_bytes(valid_bytes)

            a1d = root / "a1d"
            a1d.mkdir()
            real_git = root / "a1d_real_git"
            real_git.mkdir()
            self._symlink_or_skip(a1d / ".git", real_git, links, is_dir=True)
            self._symlink_or_skip(a1d / ".github", outside, links, is_dir=True)
            with _WindowsSimContext(a1d / ".github" / "workflows", outside / "workflows"):
                code, msgs = check_boundary._check_cli_target("claude-review.yml", False)
                self.assertEqual(code, 1, msgs)
                self.assertTrue(any("link" in m for m in msgs), msgs)

            sub_repo = root / "sub_repo"
            (sub_repo / ".git").mkdir(parents=True)
            (sub_repo / ".github" / "workflows").mkdir(parents=True)
            (sub_repo / ".github" / "workflows" / ".git").write_text("gitdir: /nowhere\n", encoding="utf-8")
            (sub_repo / ".github" / "workflows" / "claude-review.yml").write_bytes(valid_bytes)
            wf_dir = sub_repo / ".github" / "workflows"
            with _WindowsSimContext(wf_dir, wf_dir):
                code_s, msgs_s = check_boundary._check_cli_target("claude-review.yml", False)
                self.assertEqual(code_s, 1, msgs_s)
                self.assertTrue(any("submodule" in m for m in msgs_s), msgs_s)
        finally:
            _rmtree_safe(root, links)

    def test_posix_symlinks_above_repo_support_chained_and_symlinked_tmpdir(self) -> None:
        # X-1 / N-1: valid POSIX paths through chained symlinks strictly above repo root (indirect -> direct -> real_box)
        # and through macOS-style outer symlinked $TMPDIR (/var -> private/var) must remain allowed for workflow & config,
        # while still refusing symlinks strictly below repo root.
        if os.name == "nt":
            self.skipTest("POSIX symlink test")
        valid_bytes = _valid_workflow_bytes()
        root = Path(tempfile.mkdtemp(prefix="fdev99-posix-above-")).resolve()
        links: list[Path] = []
        try:
            real_tmp = root / "real_tmp"
            real_box = real_tmp / "box" / "real_box"
            repo = real_box / "repo"
            (repo / ".git").mkdir(parents=True)
            (repo / ".github" / "workflows").mkdir(parents=True)
            (repo / ".github" / "workflows" / "claude-review.yml").write_bytes(valid_bytes)
            (repo / ".github" / "claude-review-config.json").write_bytes(CONFIG_OK)

            # Chained symlinks strictly above repo root (X-1).
            direct = real_tmp / "box" / "direct"
            indirect = real_tmp / "box" / "indirect"
            self._symlink_or_skip(direct, Path("real_box"), links, is_dir=True)
            self._symlink_or_skip(indirect, Path("direct"), links, is_dir=True)

            # Sibling-directory chained symlinks strictly above repo root.
            sib = real_tmp / "links"
            sib.mkdir()
            sib_direct = sib / "direct"
            sib_indirect = sib / "indirect"
            self._symlink_or_skip(sib_direct, Path("../box/real_box"), links, is_dir=True)
            self._symlink_or_skip(sib_indirect, Path("direct"), links, is_dir=True)

            # macOS-style symlinked TMPDIR / outer alias prefix (N-1).
            sym_tmp = root / "sym_tmp"
            self._symlink_or_skip(sym_tmp, real_tmp, links, is_dir=True)
            sys_link = real_tmp / "box" / "sys_link"
            # Absolute target containing the outer symlink prefix (mirrors tempfile.mkdtemp under symlinked TMPDIR).
            self._symlink_or_skip(sys_link, sym_tmp / "box" / "real_box", links, is_dir=True)

            # Bad repo with an internal .github symlink must still fail even when reached through outer symlinks.
            outside = root / "outside"
            (outside / "workflows").mkdir(parents=True)
            (outside / "workflows" / "claude-review.yml").write_bytes(valid_bytes)
            bad_repo = real_box / "bad_repo"
            (bad_repo / ".git").mkdir(parents=True)
            self._symlink_or_skip(bad_repo / ".github", outside, links, is_dir=True)

            other_tmp = root / "other_tmp"
            other_tmp.mkdir()
            cases = [
                ("chained-same-dir", indirect / "repo"),
                ("chained-sibling-dir", sib_indirect / "repo"),
                ("symlinked-tmpdir-via-sym", sym_tmp / "box" / "sys_link" / "repo"),
                ("symlinked-tmpdir-via-real", real_tmp / "box" / "sys_link" / "repo"),
            ]
            with (
                unittest.mock.patch.object(Path, "cwd", return_value=repo),
                unittest.mock.patch.object(tempfile, "gettempdir", return_value=str(other_tmp)),
            ):
                for label, repo_view in cases:
                    with self.subTest(case=label, target="workflow"):
                        code_wf, msgs_wf = check_boundary._check_cli_target(
                            str(repo_view / ".github" / "workflows" / "claude-review.yml"),
                            False,
                        )
                        self.assertEqual(code_wf, 0, msgs_wf)
                    with self.subTest(case=label, target="config"):
                        code_cfg, msgs_cfg = check_boundary._check_cli_target(
                            str(repo_view / ".github" / "claude-review-config.json"),
                            True,
                        )
                        self.assertEqual(code_cfg, 0, msgs_cfg)

            with (
                unittest.mock.patch.object(Path, "cwd", return_value=bad_repo),
                unittest.mock.patch.object(tempfile, "gettempdir", return_value=str(other_tmp)),
            ):
                for label, bad_view in (
                    ("chained-bad-repo", indirect / "bad_repo"),
                    ("sym-tmpdir-bad-repo", sym_tmp / "box" / "sys_link" / "bad_repo"),
                ):
                    with self.subTest(case=label):
                        code_b, msgs_b = check_boundary._check_cli_target(
                            str(bad_view / ".github" / "workflows" / "claude-review.yml"),
                            False,
                        )
                        self.assertEqual(code_b, 1, msgs_b)
                        self.assertTrue(any("link" in m for m in msgs_b), msgs_b)
        finally:
            _rmtree_safe(root, links)

    def test_posix_find_cwd_ancestor_blocks_double_slash_normpath_and_unaligned_prefix(self) -> None:
        # SN-2 / N-4: (1) POSIX leading '//' root must not bypass symlink refusal; (2) normpath lexical '..' collapse
        # across pivot symlinks must not traverse past .github; (3) unaligned broad-prefix symlinks (e.g. .github -> cwd_box)
        # must break at .github with zero os.lstat calls on child directories.
        if os.name == "nt":
            self.skipTest("POSIX symlink test")
        valid_bytes = _valid_workflow_bytes()
        root = Path(tempfile.mkdtemp(prefix="fdev99-posix-sec-")).resolve()
        links: list[Path] = []
        try:
            # 1. POSIX leading '//' root bypass (SN-2 Instance 1).
            r3 = root / "r3"
            (r3 / ".github" / "workflows").mkdir(parents=True)
            (r3 / ".github" / "workflows" / "claude-review.yml").write_bytes(valid_bytes)
            self._symlink_or_skip(r3 / "higher", r3, links, is_dir=True)
            (r3 / "sub").mkdir()
            self._symlink_or_skip(r3 / "sub" / "higher", r3, links, is_dir=True)

            other_tmp = root / "other_tmp"
            other_tmp.mkdir()
            for cwd_dir in (r3 / ".github" / "workflows", r3 / ".github"):
                for target_path in (
                    r3 / "higher" / ".github" / "workflows" / "claude-review.yml",
                    r3 / "sub" / "higher" / ".github" / "workflows" / "claude-review.yml",
                ):
                    dbl_raw = "/" + str(target_path)
                    with self.subTest(case="double-slash", cwd=cwd_dir.name, raw=dbl_raw):
                        with (
                            unittest.mock.patch.object(Path, "cwd", return_value=cwd_dir),
                            unittest.mock.patch.object(tempfile, "gettempdir", return_value=str(other_tmp)),
                        ):
                            code, msgs = check_boundary._check_cli_target(dbl_raw, False)
                        self.assertEqual(code, 1, msgs)
                        self.assertTrue(any("link" in m for m in msgs), msgs)

            # 2 & 3. normpath '..' pivot collapse (SN-2 Inst 2 / N-4a) and unaligned prefix (SN-2 Inst 3 / N-4b).
            cwd_box = root / "cwd_box"
            cwd_repo = cwd_box / "repo"
            (cwd_repo / ".git").mkdir(parents=True)
            (cwd_repo / ".github" / "workflows").mkdir(parents=True)
            (cwd_box / "workflows").mkdir()

            outside = root / "outside"
            (outside / "d1" / "d2").mkdir(parents=True)
            (outside / "cwd_box" / "workflows").mkdir(parents=True)
            (outside / "cwd_box" / "workflows" / "claude-review.yml").write_bytes(valid_bytes)

            def _assert_no_traversal(archive: Path, cwd_val: Path, label: str) -> None:
                target = archive / ".github" / "workflows" / "claude-review.yml"
                forbidden_wf = archive / ".github" / "workflows"
                lstat_seen: list[Path] = []
                orig_lstat = os.lstat

                def _spy(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
                    if "dir_fd" not in kwargs or kwargs["dir_fd"] is None:
                        lstat_seen.append(Path(os.fspath(path)))
                    return orig_lstat(path, *args, **kwargs)

                with self.subTest(case=label):
                    with unittest.mock.patch.object(os, "lstat", side_effect=_spy):
                        matched = check_boundary._find_cwd_ancestor(target.parts, cwd_val, os.stat(cwd_val))
                    self.assertEqual(matched, 0)
                    bad = [
                        p
                        for p in lstat_seen
                        if p == forbidden_wf or forbidden_wf in p.parents or p == outside or outside in p.parents
                    ]
                    self.assertEqual(bad, [], f"{label} traversed past .github or into outside: {lstat_seen}")

                    lstat_seen.clear()
                    with (
                        unittest.mock.patch.object(Path, "cwd", return_value=cwd_val),
                        unittest.mock.patch.object(tempfile, "gettempdir", return_value=str(other_tmp)),
                        unittest.mock.patch.object(os, "lstat", side_effect=_spy),
                    ):
                        code_c, msgs_c = check_boundary._check_cli_target(str(target), False)
                    self.assertEqual(code_c, 1, msgs_c)
                    bad_cli = [
                        p
                        for p in lstat_seen
                        if p == forbidden_wf or forbidden_wf in p.parents or p == outside or outside in p.parents
                    ]
                    self.assertEqual(bad_cli, [], f"{label} CLI traversed past .github or into outside: {lstat_seen}")

            # 2a. Relative pivot/../../cwd_box
            arch_rel = root / "arch_rel_pivot"
            arch_rel.mkdir()
            self._symlink_or_skip(arch_rel / "pivot", outside / "d1" / "d2", links, is_dir=True)
            self._symlink_or_skip(arch_rel / ".github", Path("pivot/../../cwd_box"), links, is_dir=True)
            _assert_no_traversal(arch_rel, cwd_repo, "rel-pivot-dotdot")

            # 2b. Absolute <arch>/abs_pivot/../../cwd_box
            arch_abs = root / "arch_abs_pivot"
            arch_abs.mkdir()
            self._symlink_or_skip(arch_abs / "abs_pivot", outside / "d1" / "d2", links, is_dir=True)
            self._symlink_or_skip(
                arch_abs / ".github",
                Path(f"{arch_abs}/abs_pivot/../../cwd_box"),
                links,
                is_dir=True,
            )
            _assert_no_traversal(arch_abs, cwd_repo, "abs-pivot-dotdot")

            # 2c. Broken symlink nonexistent_hop/../../cwd_box
            arch_brk = root / "arch_broken_dotdot"
            arch_brk.mkdir()
            self._symlink_or_skip(arch_brk / ".github", Path("nonexistent_hop/../../cwd_box"), links, is_dir=True)
            _assert_no_traversal(arch_brk, cwd_repo, "broken-dotdot")

            # 3a. Direct broad-prefix symlink .github -> cwd_box (cwd = cwd_box/repo)
            arch_dir = root / "arch_direct_prefix"
            arch_dir.mkdir()
            self._symlink_or_skip(arch_dir / ".github", cwd_box, links, is_dir=True)
            _assert_no_traversal(arch_dir, cwd_repo, "direct-prefix-repo")

            # 3b. Direct broad-prefix symlink .github -> cwd_box (cwd = cwd_box/repo/.github/workflows, same leaf name!)
            _assert_no_traversal(arch_dir, cwd_repo / ".github" / "workflows", "direct-prefix-same-leaf")
        finally:
            _rmtree_safe(root, links)

    def test_round4_adjacent_symlinks_multi_segment_alignment_and_git_root_teleport(self) -> None:
        # N-1 (adjacent symlinks strictly above repo root), N-4/SN-2 Inst. 3 (multi-component unaligned post-link paths),
        # and N-5/SN-3 (symlinks/junctions targeting at or strictly below a .git repo root on POSIX & Windows).
        if os.name == "nt":
            self.skipTest("POSIX symlink test")
        valid_bytes = _valid_workflow_bytes()
        root = Path(tempfile.mkdtemp(prefix="fdev99-r4-")).resolve()
        links: list[Path] = []
        try:
            other_tmp = root / "other_tmp"
            other_tmp.mkdir()

            # 1. N-1: adjacent symlinks strictly above repo root (2-deep, macOS sym_tmp/link_above, and 3-deep).
            outer = root / "outer"
            inner = outer / "inner"
            deep = inner / "deep"
            repo = deep / "repo"
            (repo / ".git").mkdir(parents=True)
            (repo / ".github" / "workflows").mkdir(parents=True)
            (repo / ".github" / "workflows" / "claude-review.yml").write_bytes(valid_bytes)
            (repo / ".github" / "claude-review-config.json").write_bytes(CONFIG_OK)

            outside = root / "outside"
            (outside / "workflows").mkdir(parents=True)
            (outside / "workflows" / "claude-review.yml").write_bytes(valid_bytes)
            bad_repo = deep / "bad_repo"
            (bad_repo / ".git").mkdir(parents=True)
            self._symlink_or_skip(bad_repo / ".github", outside, links, is_dir=True)

            self._symlink_or_skip(root / "outer-alias", outer, links, is_dir=True)
            self._symlink_or_skip(outer / "inner-alias", inner, links, is_dir=True)
            self._symlink_or_skip(inner / "deep-alias", deep, links, is_dir=True)

            # 2-deep without extra plain subdir (mirrors outer-alias/inner-alias/repo2).
            repo2 = inner / "repo2"
            (repo2 / ".git").mkdir(parents=True)
            (repo2 / ".github" / "workflows").mkdir(parents=True)
            (repo2 / ".github" / "workflows" / "claude-review.yml").write_bytes(valid_bytes)
            (repo2 / ".github" / "claude-review-config.json").write_bytes(CONFIG_OK)

            with (
                unittest.mock.patch.object(Path, "cwd", return_value=repo2),
                unittest.mock.patch.object(tempfile, "gettempdir", return_value=str(other_tmp)),
            ):
                for target_rel, is_cfg in (
                    (".github/workflows/claude-review.yml", False),
                    (".github/claude-review-config.json", True),
                ):
                    with self.subTest(case="adjacent-2-deep", is_cfg=is_cfg):
                        p = root / "outer-alias" / "inner-alias" / "repo2" / target_rel
                        code, msgs = check_boundary._check_cli_target(str(p), is_cfg)
                        self.assertEqual(code, 0, msgs)

            with (
                unittest.mock.patch.object(Path, "cwd", return_value=repo),
                unittest.mock.patch.object(tempfile, "gettempdir", return_value=str(other_tmp)),
            ):
                for target_rel, is_cfg in (
                    (".github/workflows/claude-review.yml", False),
                    (".github/claude-review-config.json", True),
                ):
                    with self.subTest(case="adjacent-3-deep", is_cfg=is_cfg):
                        p = root / "outer-alias" / "inner-alias" / "deep-alias" / "repo" / target_rel
                        code, msgs = check_boundary._check_cli_target(str(p), is_cfg)
                        self.assertEqual(code, 0, msgs)

            with (
                unittest.mock.patch.object(Path, "cwd", return_value=bad_repo),
                unittest.mock.patch.object(tempfile, "gettempdir", return_value=str(other_tmp)),
            ):
                with self.subTest(case="adjacent-bad-repo-still-refused"):
                    p = root / "outer-alias" / "inner-alias" / "deep-alias" / "bad_repo" / ".github" / "workflows" / "claude-review.yml"
                    code, msgs = check_boundary._check_cli_target(str(p), False)
                    self.assertEqual(code, 1, msgs)
                    self.assertTrue(any("link" in m for m in msgs), msgs)

            # 2. N-4 / SN-2 Inst. 3: multi-component unaligned post-link paths must never lstat past .github or touch evil_sym/outside/unrelated.
            b_top = root / "b_top"
            b_mid = b_top / "b_mid"
            b_repo = b_mid / "repo"
            (b_repo / ".git").mkdir(parents=True)
            (b_repo / ".github" / "workflows").mkdir(parents=True)
            (b_mid / "unrelated").mkdir()
            self._symlink_or_skip(b_mid / "evil_sym", outside, links, is_dir=True)

            arch_b = root / "arch_b"
            arch_b.mkdir()
            self._symlink_or_skip(arch_b / ".github", b_top, links, is_dir=True)

            proj_box = root / "proj_box"
            (proj_box / "proj" / ".github" / "workflows").mkdir(parents=True)
            arch_proj = root / "arch_proj"
            arch_proj.mkdir()
            self._symlink_or_skip(arch_proj / ".github", proj_box, links, is_dir=True)

            unaligned_cases = [
                (
                    "multi-comp-evil-sym",
                    arch_b / ".github",
                    arch_b / ".github" / "b_mid" / "evil_sym" / "repo" / "claude-review.yml",
                    b_repo,
                    (b_mid / "evil_sym", outside),
                ),
                (
                    "multi-comp-unrelated-dir",
                    arch_b / ".github",
                    arch_b / ".github" / "b_mid" / "unrelated" / "repo" / "claude-review.yml",
                    b_repo,
                    (b_mid / "unrelated",),
                ),
                (
                    "short-suffix-non-git-proj",
                    arch_proj / ".github",
                    arch_proj / ".github" / "proj" / "workflows" / "claude-review.yml",
                    proj_box / "proj" / ".github" / "workflows",
                    (proj_box / "proj" / "workflows",),
                ),
            ]
            for label, gh_link, target_path, cwd_val, extra_forbidden in unaligned_cases:
                with self.subTest(case=label):
                    lstat_seen: list[Path] = []
                    orig_lstat = os.lstat

                    def _spy(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
                        if "dir_fd" not in kwargs or kwargs["dir_fd"] is None:
                            lstat_seen.append(Path(os.fspath(path)))
                        return orig_lstat(path, *args, **kwargs)

                    with unittest.mock.patch.object(os, "lstat", side_effect=_spy):
                        matched = check_boundary._find_cwd_ancestor(target_path.parts, cwd_val, os.stat(cwd_val))
                    self.assertEqual(matched, 0)
                    bad = [
                        p
                        for p in lstat_seen
                        if gh_link in p.parents
                        or any(p == f or f in p.parents for f in extra_forbidden)
                    ]
                    self.assertEqual(bad, [], f"{label} traversed past .github or into forbidden target: {lstat_seen}")

            # 3. N-5 / SN-3: symlinks/junctions pointing AT or strictly BELOW a .git repo root must fail closed on POSIX & Windows.
            myrepo = root / "myrepo"
            (myrepo / ".git").mkdir(parents=True)
            (myrepo / ".github" / "workflows").mkdir(parents=True)
            (myrepo / ".github" / "workflows" / "claude-review.yml").write_bytes(valid_bytes)
            (myrepo / ".github" / "claude-review-config.json").write_bytes(CONFIG_OK)

            arch_in = root / "arch_in"
            arch_in.mkdir()
            self._symlink_or_skip(arch_in / ".github", myrepo / ".github", links, is_dir=True)
            self._symlink_or_skip(arch_in / "repo_link", myrepo, links, is_dir=True)

            # 3a. POSIX CLI checks from inner CWD inside myrepo.
            posix_teleport_cases = [
                ("posix-below-git-wf", myrepo / ".github" / "workflows", arch_in / ".github" / "workflows" / "claude-review.yml", False),
                ("posix-at-git-wf", myrepo / ".github" / "workflows", arch_in / "repo_link" / ".github" / "workflows" / "claude-review.yml", False),
                ("posix-at-git-cfg", myrepo / ".github", arch_in / "repo_link" / ".github" / "claude-review-config.json", True),
            ]
            for label, cwd_val, target_path, is_cfg in posix_teleport_cases:
                with self.subTest(case=label):
                    with (
                        unittest.mock.patch.object(Path, "cwd", return_value=cwd_val),
                        unittest.mock.patch.object(tempfile, "gettempdir", return_value=str(other_tmp)),
                    ):
                        code, msgs = check_boundary._check_cli_target(str(target_path), is_cfg)
                    self.assertEqual(code, 1, msgs)
                    self.assertTrue(any("link" in m for m in msgs), msgs)

            # 3b. Simulated Windows inner-CWD checks (arch_in/.github -> myrepo/.github and arch_in/repo_link -> myrepo).
            win_teleport_cases = [
                ("win-below-git-rel-wf", arch_in / ".github" / "workflows", myrepo / ".github" / "workflows", "claude-review.yml", False),
                ("win-below-git-abs-wf", arch_in / ".github" / "workflows", myrepo / ".github" / "workflows", str(arch_in / ".github" / "workflows" / "claude-review.yml"), False),
                ("win-below-git-sub-wf", arch_in / ".github", myrepo / ".github", "workflows/claude-review.yml", False),
                ("win-below-git-cfg", arch_in / ".github", myrepo / ".github", "claude-review-config.json", True),
                ("win-at-git-wf", arch_in / "repo_link" / ".github", myrepo / ".github", "workflows/claude-review.yml", False),
                ("win-at-git-cfg", arch_in / "repo_link" / ".github", myrepo / ".github", "claude-review-config.json", True),
            ]
            for label, logical_cwd, real_cwd, raw_target, is_cfg in win_teleport_cases:
                with self.subTest(case=label):
                    with _WindowsSimContext(logical_cwd, real_cwd):
                        code, msgs = check_boundary._check_cli_target(raw_target, is_cfg)
                    self.assertEqual(code, 1, msgs)
                    self.assertTrue(any("link" in m for m in msgs), msgs)
        finally:
            _rmtree_safe(root, links)


@unittest.skipUnless(os.name == "nt", "Native Windows tests run only on Windows")
class WindowsCliHardeningNativeTest(unittest.TestCase):
    """Native Windows verification using real NTFS junctions and Win32 named pipes."""

    @contextlib.contextmanager
    def _chdir(self, target: Path) -> Iterator[None]:
        prev = os.getcwd()
        os.chdir(target)
        try:
            yield
        finally:
            os.chdir(prev)

    def _run_main(self, argv: list[str]) -> tuple[int, str]:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            code = check_boundary.main(["check_boundary.py", *argv])
        return code, buf.getvalue()

    def test_windows_inner_cwd_ntfs_junction_refused_all_five_spellings(self) -> None:
        # 3-N-4 native Windows repro: real NTFS junction at clone\.github -> outside.
        valid_bytes = _valid_workflow_bytes()
        root = Path(tempfile.mkdtemp(prefix="fdev99-win-3n4-"))
        links: list[Path] = []
        try:
            outside = root / "outside"
            (outside / "workflows").mkdir(parents=True)
            (outside / "workflows" / "claude-review.yml").write_bytes(valid_bytes)
            (outside / "claude-review-config.json").write_bytes(CONFIG_OK)

            clone = root / "clone"
            (clone / ".git").mkdir(parents=True)
            _create_windows_junction(clone / ".github", outside)
            links.append(clone / ".github")

            wf_dir = clone / ".github" / "workflows"
            wf_abs = str(wf_dir / "claude-review.yml")
            drive = wf_dir.drive

            with self._chdir(wf_dir):
                for argv in ([wf_abs], ["claude-review.yml"], [f"{drive}claude-review.yml"]):
                    with self.subTest(cwd=".github\\workflows", argv=argv):
                        code, out = self._run_main(argv)
                        self.assertEqual(code, 1, f"{argv}: {out}")
                        self.assertIn("link", out.lower(), f"{argv}: {out}")

            gh_dir = clone / ".github"
            with self._chdir(gh_dir):
                for argv in ([r"workflows\claude-review.yml"], ["--config", "claude-review-config.json"]):
                    with self.subTest(cwd=".github", argv=argv):
                        code, out = self._run_main(argv)
                        self.assertEqual(code, 1, f"{argv}: {out}")
                        self.assertIn("link", out.lower(), f"{argv}: {out}")

            # Positive check: junction strictly ABOVE repo root still passes from inner CWD.
            real_box = root / "real_box"
            plain_repo = real_box / "repo"
            (plain_repo / ".git").mkdir(parents=True)
            (plain_repo / ".github" / "workflows").mkdir(parents=True)
            (plain_repo / ".github" / "workflows" / "claude-review.yml").write_bytes(valid_bytes)
            (plain_repo / ".github" / "claude-review-config.json").write_bytes(CONFIG_OK)
            junc_above = root / "junc_above"
            _create_windows_junction(junc_above, real_box)
            links.append(junc_above)

            via_wf = junc_above / "repo" / ".github" / "workflows"
            with self._chdir(via_wf):
                for argv in ([str(via_wf / "claude-review.yml")], ["claude-review.yml"], [f"{via_wf.drive}claude-review.yml"]):
                    with self.subTest(positive="junc_above", argv=argv):
                        code, out = self._run_main(argv)
                        self.assertEqual(code, 0, f"{argv}: {out}")
        finally:
            _rmtree_safe(root, links)

    def test_windows_named_pipe_cli_paths_never_connect_to_pipe_server(self) -> None:
        # SX-2 / SN-1 native Windows repro: CreateNamedPipeW(PIPE_ACCESS_DUPLEX | FILE_FLAG_OVERLAPPED)
        # + ConnectNamedPipe proves zero client connections occur for \\.\pipe\... and \\?\pipe\....
        win_dll_cls = getattr(ctypes, "WinDLL", None)
        if win_dll_cls is None:
            self.skipTest("Win32 ctypes.WinDLL unavailable")
        kernel32 = win_dll_cls("kernel32", use_last_error=True)

        class _Overlapped(ctypes.Structure):
            _fields_ = [
                ("Internal", ctypes.c_void_p),
                ("InternalHigh", ctypes.c_void_p),
                ("Offset", ctypes.c_uint32),
                ("OffsetHigh", ctypes.c_uint32),
                ("hEvent", ctypes.c_void_p),
            ]

        pipe_access_duplex = 0x00000003
        file_flag_overlapped = 0x40000000
        pipe_type_byte = 0x00000000
        error_io_pending = 997
        wait_timeout = 0x00000102
        invalid_handle = ctypes.c_void_p(-1).value

        pipe_name = f"mas_sn_fdev99_{os.getpid()}"
        pipe_full = f"\\\\.\\pipe\\{pipe_name}"

        create_pipe = kernel32.CreateNamedPipeW
        create_pipe.argtypes = [
            ctypes.c_wchar_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
        ]
        create_pipe.restype = ctypes.c_void_p

        create_event = kernel32.CreateEventW
        create_event.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_wchar_p]
        create_event.restype = ctypes.c_void_p

        connect_pipe = kernel32.ConnectNamedPipe
        connect_pipe.argtypes = [ctypes.c_void_p, ctypes.POINTER(_Overlapped)]
        connect_pipe.restype = ctypes.c_int

        wait_single = kernel32.WaitForSingleObject
        wait_single.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        wait_single.restype = ctypes.c_uint32

        cancel_io_ex = kernel32.CancelIoEx
        cancel_io_ex.argtypes = [ctypes.c_void_p, ctypes.POINTER(_Overlapped)]
        cancel_io_ex.restype = ctypes.c_int

        close_handle = kernel32.CloseHandle
        close_handle.argtypes = [ctypes.c_void_p]
        close_handle.restype = ctypes.c_int

        hpipe = create_pipe(pipe_full, pipe_access_duplex | file_flag_overlapped, pipe_type_byte, 4, 4096, 4096, 0, None)
        self.assertNotEqual(hpipe, invalid_handle, "CreateNamedPipeW failed")
        event = None
        ov = _Overlapped()
        try:
            event = create_event(None, 1, 0, None)
            self.assertTrue(bool(event), "CreateEventW failed")
            ov.hEvent = event
            connected_immediately = connect_pipe(hpipe, ctypes.byref(ov))
            if not connected_immediately:
                self.assertEqual(ctypes.get_last_error(), error_io_pending)

            spellings = [
                f"\\\\.\\pipe\\{pipe_name}",
                f"\\\\?\\pipe\\{pipe_name}",
                f"//./pipe/{pipe_name}",
                f"//?/pipe/{pipe_name}",
                f"\\??\\pipe\\{pipe_name}",
            ]
            for raw in spellings:
                for is_config in (False, True):
                    with self.subTest(raw=raw, is_config=is_config):
                        code, msgs = check_boundary._check_cli_target(raw, is_config)
                        self.assertEqual(code, 2, f"{raw!r}: {msgs}")
                        self.assertEqual(wait_single(event, 0), wait_timeout, f"{raw!r} connected to named pipe")
                code_wf, msgs_wf = check(Path(raw))
                self.assertEqual(code_wf, 2, f"check({raw!r}): {msgs_wf}")
                self.assertEqual(wait_single(event, 0), wait_timeout, f"check({raw!r}) connected to named pipe")
                code_cfg, msgs_cfg = check_config(Path(raw))
                self.assertEqual(code_cfg, 2, f"check_config({raw!r}): {msgs_cfg}")
                self.assertEqual(wait_single(event, 0), wait_timeout, f"check_config({raw!r}) connected to named pipe")
        finally:
            if event:
                cancel_io_ex(hpipe, ctypes.byref(ov))
                close_handle(event)
            close_handle(hpipe)

    def test_windows_find_cwd_ancestor_stops_at_non_git_junction(self) -> None:
        # SC-4 native Windows repro: non-.git tree with NTFS junction .github -> outside.
        valid_bytes = _valid_workflow_bytes()
        root = Path(tempfile.mkdtemp(prefix="fdev99-win-sc4-"))
        links: list[Path] = []
        try:
            outside = root / "outside"
            (outside / "workflows").mkdir(parents=True)
            (outside / "workflows" / "claude-review.yml").write_bytes(valid_bytes)

            archive = root / "archive"
            archive.mkdir()
            _create_windows_junction(archive / ".github", outside)
            links.append(archive / ".github")

            other_cwd = root / "other_cwd"
            other_cwd.mkdir()
            target = archive / ".github" / "workflows" / "claude-review.yml"
            forbidden = archive / ".github" / "workflows"

            seen: list[Path] = []
            orig_lstat = os.lstat

            def _spy_lstat(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
                seen.append(Path(os.fspath(path)))
                return orig_lstat(path, *args, **kwargs)

            with unittest.mock.patch.object(os, "lstat", side_effect=_spy_lstat):
                matched = check_boundary._find_cwd_ancestor(target.parts, other_cwd, os.stat(other_cwd))
            self.assertEqual(matched, 0)
            traversed = [p for p in seen if os.fspath(p).casefold() == os.fspath(forbidden).casefold()]
            self.assertEqual(traversed, [], f"_find_cwd_ancestor traversed past junction .github: {seen}")
            self.assertTrue(stat.S_ISDIR(os.lstat(archive / ".github").st_mode))
        finally:
            _rmtree_safe(root, links)


if __name__ == "__main__":
    unittest.main()
