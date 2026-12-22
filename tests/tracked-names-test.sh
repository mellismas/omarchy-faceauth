#!/bin/bash
# The tracked-name check against real Git indexes: this repository passes, a
# variant spelling fails, and a Git that can't list its files fails.
#
#   tests/tracked-names-test.sh
set -uo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
check=$here/../.github/check-tracked-names.sh
tmp=$(mktemp -d) || exit 1
trap 'rm -rf -- "$tmp"' EXIT
while IFS= read -r var; do unset "$var"; done < <(compgen -v GIT_)
export GIT_CEILING_DIRECTORIES=$tmp
fails=0

# run WANT_CODE WANT_STDERR DESCRIPTION [ARG...]: run the check in the current
# folder, with these arguments.
run() {
  local err code
  err=$(bash "$check" "${@:4}" 2>&1 >/dev/null)
  code=$?
  if [[ $code == "$1" && $err == *"$2"* ]]; then
    echo "ok - $3"
  else
    echo "not ok - $3 (exit $code, want $1: $err)"
    fails=$((fails + 1))
  fi
}

# repo NAME PATH...: a new repository whose index holds the paths. The index
# is filled directly, so the host's file system can't recase the names.
repo() {
  local blob path
  mkdir "$tmp/$1" && cd -- "$tmp/$1" && git init -q || exit 1
  shift
  blob=$(git hash-object -w --stdin </dev/null) || exit 1
  for path in "$@"; do printf '100644 %s\t%s\0' "$blob" "$path"; done |
    git update-index -z --index-info || exit 1
}

cd -- "$here/.." || exit 1
run 0 "" "this repository passes"
run 2 "Usage" "an unexpected argument is refused" --bad-flag

repo exact .gitleaks.toml sub/.gitattributes
run 0 "" "the exact spellings pass"

repo variant README.md $'sub\nfolder/.GITLEAKSIGNORE'
run 1 "'sub\\nfolder/.GITLEAKSIGNORE': use the exact CODEOWNERS spelling .gitleaksignore" "a variant spelling fails"
mkdir deeper && cd deeper || exit 1
run 1 ".gitleaksignore" "a variant above the current folder fails"

repo invisible $'.gitattri\xe2\x80\x8cbutes'
run 1 ".gitattributes" "a variant with an invisible character fails"

repo nothing
run 2 "empty" "an empty index is refused"

mkdir "$tmp/none" && cd -- "$tmp/none" || exit 1
run 2 "not a git repository" "a folder outside any repository is refused"

# A Git that prints a clean list and then fails: the list may be short.
mkdir "$tmp/bin" "$tmp/partial" && cd -- "$tmp/partial" || exit 1
printf '#!/bin/sh\nprintf "README.md\\0"\nexit 3\n' >"$tmp/bin/git" && chmod +x "$tmp/bin/git" || exit 1
PATH=$tmp/bin:$PATH run 3 "" "a Git that fails partway fails the check"

[[ $fails -eq 0 ]]
