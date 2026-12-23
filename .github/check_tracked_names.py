"""Require the lowercase CODEOWNERS spelling of tracked scanner inputs.

Also refuse names shaped like Windows short names, such as GITLEA~1.TOM.
Reads the tracked paths from standard input, as Git prints them with -z.
Run it through check-tracked-names.sh, which also fails when Git does.
"""

import re
import sys
import unicodedata

PROTECTED = {".gitleaks.toml", ".gitleaks.json", ".gitleaksignore", ".gitattributes"}
# Windows can give a long name a second, short one, such as GITLEA~1.TOM for
# .gitleaks.toml, so a file tracked under it can replace the real one. The
# number depends on the folder, so refuse the shape and not one name.
SHORT_NAME = re.compile(r"[^.]{1,8}~[0-9]{1,6}(\.[^.]{0,3})?")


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


def refusals(path: str) -> list[str]:
    """Return one line for each reason to refuse this path; empty if there is none."""
    reasons = []
    name = path.rsplit("/", 1)[-1]
    expected = folded_name(name)
    if expected in PROTECTED and name != expected:
        reasons.append(f"{path!a}: use the exact CODEOWNERS spelling {expected}")
    if any(SHORT_NAME.fullmatch(folded_name(part)) for part in path.split("/")):
        reasons.append(f"{path!a}: rename it, it looks like a Windows short name")
    return reasons


def main() -> int:
    """Check every path on stdin; return 0 if clean, 1 on a refused name, 2 on bad input."""
    if len(sys.argv) != 1:
        print("Usage: check-tracked-names.sh (no arguments)", file=sys.stderr)
        return 2
    raw = sys.stdin.buffer.read()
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
        for reason in refusals(path):
            print(reason, file=sys.stderr)
            status = 1
    return status


if __name__ == "__main__":
    sys.exit(main())
