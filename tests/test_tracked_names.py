"""Exercise the PR filename check on path lists; tracked-names-test.sh adds real Git indexes."""

import contextlib
import importlib.util
import io
import unittest
from dataclasses import dataclass
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
CHECK = ".github/check_tracked_names.py"


@dataclass
class Result:
    returncode: int
    stderr: str


def run_check(data: bytes) -> Result:
    """Run the check with `data` on its standard input."""
    spec = importlib.util.spec_from_file_location("check_tracked_names", ROOT / CHECK)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    stderr = io.StringIO()
    with (
        mock.patch("sys.argv", [CHECK]),
        mock.patch("sys.stdin", io.TextIOWrapper(io.BytesIO(data))),
        contextlib.redirect_stderr(stderr),
    ):
        return Result(module.main(), stderr.getvalue())


def check_index(*paths: bytes) -> Result:
    return run_check(b"".join(path + b"\0" for path in paths))


class TrackedNames(unittest.TestCase):
    def test_pr_job_checks_tracked_names(self) -> None:
        workflow = (ROOT / ".github/workflows/linux-fixtures.yml").read_text("utf-8")
        command = "runuser -u fixture -- bash .github/check-tracked-names.sh"
        self.assertTrue(
            any(line.strip() == command for line in workflow.splitlines()),
            "PR workflow has no tracked-name check to reject .GITLEAKSIGNORE",
        )

    def test_rejects_case_variants(self) -> None:
        for path, expected in (
            (".GITLEAKSIGNORE", ".gitleaksignore"),
            (".Gitleaks.toml", ".gitleaks.toml"),
            ("sub/.GitleaksIgnore", ".gitleaksignore"),
            ("sub\nfolder/.GITATTRIBUTES", ".gitattributes"),
            (".gitlea\u212as.json", ".gitleaks.json"),
            (".gitleak\u017f.toml", ".gitleaks.toml"),
            (".g\u0131tattributes", ".gitattributes"),
        ):
            self.assert_rejected(path, expected)

    def assert_rejected(self, path: str, expected: str) -> None:
        with self.subTest(path=path):
            result = check_index(b"README.md", path.encode())
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertIn(ascii(path), result.stderr)
            self.assertIn(expected, result.stderr)

    def test_rejects_format_characters_and_win32_suffixes(self) -> None:
        for prefix in ("", "sub/"):
            for name, expected in (
                ("\u200c.GITLEAKSIGNORE", ".gitleaksignore"),
                (".gitattri\u200cbutes", ".gitattributes"),
                (".git\u200dleaks.toml", ".gitleaks.toml"),
                ("\ufeff.gitleaks.json", ".gitleaks.json"),
                (".git\u202eattributes", ".gitattributes"),
                (".gitattri\u200ebutes", ".gitattributes"),
                (".git\u206aleaksignore", ".gitleaksignore"),
                (".git\u200fleaks.json", ".gitleaks.json"),
            ):
                self.assert_rejected(prefix + name, expected)
            for expected in (
                ".gitleaksignore",
                ".gitleaks.toml",
                ".gitleaks.json",
                ".gitattributes",
            ):
                for suffix in (".", " "):
                    self.assert_rejected(prefix + expected.upper() + suffix, expected)

    def test_rejects_windows_short_names(self) -> None:
        for path in (
            "GITLEA~1.TOM",
            "gitlea~1.tom",
            "GITLEA~2.TOM",
            "GI7F3A~1.TOM",
            "GITATT~1",
            "sub/GITLEA~1",
            "GITHUB~1/CODEOWNERS",
            "GITLEA~1.TOM. ",
            "GITLEA\u200c~1.TOM",
        ):
            self.assert_rejected(path, "Windows short name")

    def test_exact_and_distinct_names_pass(self) -> None:
        result = check_index(
            b".gitleaks.toml",
            b".gitleaks.json",
            b".gitleaksignore",
            b".gitattributes",
            b"sub/.gitleaksignore",
            b".Gitleaks.toml.example",
            b".GITLEAKSIGNORE/file",
            ".G\u0130TATTRIBUTES".encode(),
            ".GI\u0307TATTRIBUTES".encode(),
            ".gitleak\u03c2.toml".encode(),
            b"notes~.md",
            b"v1~2-beta.txt",
            b"backup~1.json",
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_invalid_lists_fail_cleanly(self) -> None:
        for data, reason in (
            (b"", "empty"),
            (b"README.md", "final NUL"),
            (b"README.md\0\0", "empty path"),
            (b"bad-\xff\0", "UTF-8"),
        ):
            with self.subTest(reason=reason):
                result = run_check(data)
                self.assertEqual(result.returncode, 2)
                self.assertIn(reason, result.stderr)
                self.assertEqual(len(result.stderr.splitlines()), 1, result.stderr)


if __name__ == "__main__":
    unittest.main()
