"""Require the lowercase CODEOWNERS spelling of tracked scanner inputs."""

import subprocess
import sys
import unicodedata

PROTECTED = {".gitleaks.toml", ".gitleaks.json", ".gitleaksignore", ".gitattributes"}


def folded_name(name: str) -> str:
    """Return the caseless form of a file name, for comparison with PROTECTED.

    Drop Unicode format characters to cover those ignored by HFS+, then
    trim trailing ASCII dots and spaces for Win32 filename lookup.
    Canonical caseless comparison covers Kelvin K and long s. Keep combining
    marks (both forms of dotted I stay distinct) and Greek sigma distinct
    from ASCII s. Also guard dotless i, which uppercases to ASCII I, as a
    precaution for filesystems that compare uppercase names.
    """
    name = "".join(c for c in name if unicodedata.category(c) != "Cf").rstrip(". ")
    folded = unicodedata.normalize("NFD", name).casefold()
    return unicodedata.normalize("NFD", folded).replace("\u0131", "i")


def main() -> int:
    """Check every tracked path; return 0 if clean, 1 on a variant spelling, 2 on bad input."""
    if len(sys.argv) != 1:
        print("Usage: check_tracked_names.py (no arguments)", file=sys.stderr)
        return 2
    try:
        raw = subprocess.check_output(
            ["git", "ls-files", "-z", "--full-name", "--", ":/"], stderr=subprocess.PIPE
        )
    except (OSError, subprocess.CalledProcessError) as error:
        print(f"Cannot read tracked paths with git ls-files: {error}", file=sys.stderr)
        return 2

    if not raw or not raw.endswith(b"\0"):
        print("git ls-files list is empty or missing its final NUL", file=sys.stderr)
        return 2
    try:
        paths = raw[:-1].decode("utf-8").split("\0")
    except UnicodeDecodeError:
        print("git ls-files returned a path that is not valid UTF-8", file=sys.stderr)
        return 2
    if "" in paths:
        print("git ls-files returned an empty path", file=sys.stderr)
        return 2

    status = 0
    for path in paths:
        name = path.rsplit("/", 1)[-1]
        expected = folded_name(name)
        if expected in PROTECTED and name != expected:
            print(
                f"{path!a}: use the exact CODEOWNERS spelling {expected}",
                file=sys.stderr,
            )
            status = 1
    return status


if __name__ == "__main__":
    sys.exit(main())
