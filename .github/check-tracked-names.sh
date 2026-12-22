#!/bin/bash
# Give check_tracked_names.py every tracked path of the repository around the
# current folder. pipefail, so a Git that fails partway through its list
# fails the check too.
set -o pipefail
here=$(CDPATH='' cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd) || exit 2
git ls-files -z --full-name -- :/ | /usr/bin/python3 -I -B "$here/check_tracked_names.py" "$@"
