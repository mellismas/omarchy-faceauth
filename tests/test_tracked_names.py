"""Exercise the PR filename check against real Git indexes."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECK = ".github/check_tracked_names.py"
CLEAN_ENV = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}


def run_check(directory: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-I", "-B", ROOT / CHECK],
        cwd=directory,
        env={**CLEAN_ENV, "GIT_CEILING_DIRECTORIES": str(directory.resolve().parent)},
        capture_output=True,
        text=True,
        check=False,
    )


def check_index(*paths: bytes) -> subprocess.CompletedProcess[str]:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)

        def git(*args: str, data: bytes = b"") -> bytes:
            return subprocess.run(
                ["git", *args],
                cwd=root,
                env=CLEAN_ENV,
                input=data,
                stdout=subprocess.PIPE,
                check=True,
            ).stdout

        git("init", "-q")
        # Populate the index directly so the host filesystem can't recase the names.
        blob = git("hash-object", "-w", "--stdin").strip()
        entries = b"".join(b"100644 " + blob + b"\t" + path + b"\0" for path in paths)
        git("update-index", "-z", "--index-info", data=entries)
        return run_check(root)


class TrackedNames(unittest.TestCase):
    def test_pr_job_checks_tracked_names(self) -> None:
        workflow = (ROOT / ".github/workflows/linux-fixtures.yml").read_text("utf-8")
        command = f"runuser -u fixture -- /usr/bin/python3 -I -B {CHECK}"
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
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_invalid_lists_fail_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            unavailable = run_check(Path(tmp))
        self.assertEqual(len(unavailable.stderr.splitlines()), 1, unavailable.stderr)
        for result, reason in (
            (unavailable, "git ls-files"),
            (check_index(), "empty"),
            (check_index(b"bad-\xff"), "UTF-8"),
        ):
            with self.subTest(reason=reason):
                self.assertEqual(result.returncode, 2)
                self.assertIn(reason, result.stderr)
                self.assertNotIn("Traceback", result.stderr)

    def test_repository_passes(self) -> None:
        result = run_check(ROOT)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
