"""Tests for the Claude Review workflow: the credential boundary, and that an incomplete change can't be approved.

Run from the repository root with a Python that has PyYAML:
    python3 -m unittest discover -s .github/claude-review-check -v
CLAUDE_REVIEW_WORKFLOW names another copy of the workflow to test instead (a red run against an older one).
The step tests run the workflow's own `run:` scripts under bash with a stand-in gh that contacts nothing;
they need Linux with bash and jq, as on the workflow's ubuntu-latest runner, and skip elsewhere.
The steps use bash 4 or later (${x,,} and mapfile), GNU stat (stat -c %s), and a case-sensitive filesystem.
On Linux, set CLAUDE_REVIEW_BASH and CLAUDE_REVIEW_STAT to absolute executable paths to override the bash
on PATH and the system stat. Invalid overrides fail the step tests. Use a case-sensitive volume for TMPDIR.
"""

from __future__ import annotations

import copy
import functools
import hashlib
import json
import os
import re
import shutil
import signal
import site
import socket
import contextlib
import io
import subprocess  # nosec B404 - runs bash on the workflow's own step scripts with a fixed argv
import sys
import unittest.mock
import tempfile
import unittest
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any, Callable, NamedTuple

import yaml

from check_boundary import check, check_config

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORKFLOW = Path(os.environ.get("CLAUDE_REVIEW_WORKFLOW", ROOT / ".github" / "workflows" / "claude-review.yml"))
BEFORE_TWO_JOB = HERE / "fixtures" / "claude-review-before-two-job.yml"
HEAD = "1" * 40
BASE = "2" * 40
SHA = "bbf0250c9672175517039bce8e01e0ec1dfc7b23"
CHECKOUT_SHA = "3d3c42e5aac5ba805825da76410c181273ba90b1"
# The workflow's steps run on ubuntu-latest, so the tests that run them need Linux as well as bash and jq.
# Git Bash and a WinGet jq on Windows, and BSD userland and Bash 3.2 on macOS, do not match ubuntu-latest's
# GNU/Linux environment; off Linux the four step classes are skipped, with this reason, rather than run. Tests
# that only read the workflow file live in BoundaryTest, which runs everywhere.
def _resolve_tool(name: str) -> str | None:
    if not sys.platform.startswith("linux"):
        return None
    found = shutil.which(name)
    if not found:
        return None
    # Preserve the spelling returned by which: os.path.abspath normalizes "symlink/.." lexically before the kernel
    # resolves the symlink, and realpath resolves wrappers whose $0 locates sibling binaries.
    return found if os.path.isabs(found) else os.path.join(os.getcwd(), found)


def _env_tool(var: str) -> tuple[str | None, str | None]:
    """A tool named by an absolute path in var, or (None, None) when var is unset. Nothing is looked up by name; a
    value that isn't an absolute path to an executable regular file gives an error, with fixed text, instead."""
    raw = os.environ.get(var)
    if raw is None or not sys.platform.startswith("linux"):
        return None, None
    if os.path.isabs(raw) and os.path.isfile(raw) and os.access(raw, os.X_OK):
        return raw, None
    return None, f"{var} must be an absolute path to an executable regular file"


BASH_ENV, BASH_ENV_ERROR = _env_tool("CLAUDE_REVIEW_BASH")
STAT, STAT_ENV_ERROR = _env_tool("CLAUDE_REVIEW_STAT")
TOOL_ENV_ERROR = "; ".join(e for e in (BASH_ENV_ERROR, STAT_ENV_ERROR) if e)
BASH = BASH_ENV if "CLAUDE_REVIEW_BASH" in os.environ else _resolve_tool("bash")
JQ = _resolve_tool("jq")
# On Linux a bad CLAUDE_REVIEW_BASH or CLAUDE_REVIEW_STAT fails the step tests rather than skipping them.
STEPS_RUN = bool(BASH and JQ) or bool(TOOL_ENV_ERROR)
STEPS_SKIP = "the workflow's steps run on ubuntu-latest: needs Linux with bash and jq"
_STEP_TOOLS_PROBLEM: list[str] = []


def _step_tools_problem(bash: str, tools: Path) -> str:
    """Why bash, with tools ahead of /usr/bin and /bin on PATH as the steps run, lacks what the steps use, or ""
    when it doesn't. Probed once per process, the first time a step test runs bash."""
    if not _STEP_TOOLS_PROBLEM:
        checks = (
            ('x=AB; [ "${x,,}" = ab ] && mapfile -t a < /dev/null',
             "the step tests' bash lacks bash 4 features the steps use (${var,,}, mapfile): set CLAUDE_REVIEW_BASH "
             "to the absolute path of bash 4 or later"),
            (f'[ "$(stat -c %s "$1")" = {(tools / "bash").stat().st_size} ]',
             "the stat on the step tests' PATH doesn't take -c %s as the steps use it: set CLAUDE_REVIEW_STAT to "
             "the absolute path of GNU stat"),
        )
        problems = []
        for script, problem in checks:
            try:
                run = subprocess.run(  # nosec B603 - fixed argv
                    [bash, "--noprofile", "--norc", "-c", script, "probe", str(tools / "bash")],
                    env={"PATH": f"{tools}:/usr/bin:/bin"},
                    capture_output=True, timeout=60, check=False)
                ok = run.returncode == 0
            except (OSError, subprocess.SubprocessError):
                ok = False
            if not ok:
                problems.append(problem)
        _STEP_TOOLS_PROBLEM.append("; ".join(problems))
    return _STEP_TOOLS_PROBLEM[0]


def _sh_quote_bytes(raw: bytes) -> bytes:
    return b"'" + raw.replace(b"'", b"'\"'\"'") + b"'"


def _write_exec_launcher(dest: Path, target: str) -> None:
    # A launcher script preserves the target's invoked pathname ($0) so wrapper binaries that locate siblings
    # relative to $0 keep working without adding the caller's directory to PATH.
    dest.write_bytes(b"#!/bin/sh\nexec " + _sh_quote_bytes(os.fsencode(target)) + b' "$@"\n')
    dest.chmod(0o755)


def _errors_stay_inside(helper: Callable[..., Any]) -> Callable[..., Any]:
    # These helpers hold caller paths, workflow data, child output, and the environment. An error escaping one of them, from any
    # line, would carry those frames into the failing test's report for unittest --locals to print, so the helper
    # returns None instead.
    @functools.wraps(helper)
    def guarded(*args: Any, **kwargs: Any) -> Any:
        try:
            return helper(*args, **kwargs)
        except Exception:  # noqa: BLE001 - any error, whatever its type, carries the frames
            return None

    return guarded


@_errors_stay_inside
def _run_child_with_path_prefix(cmd: list[str], prefix: str) -> tuple[int, str] | None:
    # The child inherits the caller's environment, so build it here: once this frame returns, no failing test frame
    # holds it for unittest --locals to dump. Returns None if the command can't start, times out, or fails in any
    # other way (_errors_stay_inside).
    env = dict(os.environ)
    base_path = env.get("PATH")
    if base_path is None:
        base_path = os.defpath
    env["PATH"] = f"{prefix}:{base_path}" if base_path else prefix
    # The child finds bash on PATH, as the jq-path test means it to; that test's bash-real runs this process's BASH.
    env.pop("CLAUDE_REVIEW_BASH", None)
    env["PYTHON_COLORS"] = "0"
    env.pop("FORCE_COLOR", None)
    env["PYTHONIOENCODING"] = "utf-8"
    run = subprocess.run(cmd, env=env, capture_output=True, timeout=120, check=False)  # nosec B603 - fixed argv
    return run.returncode, (run.stdout + run.stderr).decode("utf-8", errors="replace")


class _JqPathFacts(NamedTuple):
    exited_ok: bool
    skipped: bool
    ran_one: bool
    passed: bool
    tools_used: bool
    leaked: bool
    foreign: bool


# Every line the jq-path fixture's own stubs write to their marker. The caller's jq runs inside the fixture and can
# write there too, so the marker leaves the helper only as three yes/no facts: any line or subset of lines it picks
# can't spell a caller value into the failure report.
_JQ_MARKER_USES = frozenset({"bash", "stub", "nostub"})
# The stubs write a few short lines; a marker past this size is foreign, and is never read whole.
_JQ_MARKER_LIMIT = 1 << 16
_JQ_MARKER_LEAKS = frozenset(
    {"leaked-path:bash"} | {f"leaked-{kind}:{mode}" for kind in ("path", "sibling", "gh") for mode in ("stub", "nostub")}
)


@_errors_stay_inside
def _jq_outside_system_path_facts(tmp: Path) -> _JqPathFacts | None:
    # Builds and runs the jq-path test's fixture. Its paths sit under the caller's TMPDIR and the child's output can
    # echo caller environment values, so only fixed facts leave this frame: once it returns, the failing test frame
    # holds nothing caller-derived for unittest --locals to dump (#77). The marker becomes fixed facts here too: a
    # line outside the stubs' own vocabulary, or a marker past _JQ_MARKER_LIMIT, only sets foreign. Returns None if
    # the fixture can't be built or read, the child can't start or times out, or anything else fails
    # (_errors_stay_inside).
    assert BASH is not None and JQ is not None  # nosec B101 - the caller skips first
    try:
        versioned = tmp / "versioned"
        outer = versioned / "bin"
        subdir = versioned / "subdir"
        outer.mkdir(parents=True)
        subdir.mkdir()
        current = tmp / "current"
        current.symlink_to(subdir)
        outer_entry = f"{current}/../bin"
        marker = tmp / "tools-used.log"
        outer_q = _sh_quote_bytes(os.fsencode(str(outer)))
        outer_entry_q = _sh_quote_bytes(os.fsencode(outer_entry))
        marker_q = _sh_quote_bytes(os.fsencode(str(marker)))

        # Both outer/bash and outer/jq locate a sibling helper via $0 so a symlink in self.tools fails immediately,
        # and putting outer behind current/../bin catches lexical normalization that collapses symlink/.. early.
        bash_real = outer / "bash-real"
        bash_real.write_bytes(
            b"#!/bin/sh\n"
            b"outer=" + outer_q + b"\n"
            b"outer_entry=" + outer_entry_q + b"\n"
            b"marker=" + marker_q + b"\n"
            b'echo bash >> "$marker"\n'
            b'case ":$PATH:" in *":$outer:"*|*":$outer_entry:"*) echo leaked-path:bash >> "$marker" ;; esac\n'
            b'exec ' + _sh_quote_bytes(os.fsencode(BASH)) + b' "$@"\n'
        )
        bash_real.chmod(0o755)
        bash_wrapper = outer / "bash"
        bash_wrapper.write_bytes(b'#!/bin/sh\nexec "${0%/*}/bash-real" "$@"\n')
        bash_wrapper.chmod(0o755)

        jq_real = outer / "jq-real"
        jq_real.write_bytes(
            b"#!/bin/sh\n"
            b"outer=" + outer_q + b"\n"
            b"outer_entry=" + outer_entry_q + b"\n"
            b"marker=" + marker_q + b"\n"
            b'case "${PATH%%:*}" in */bin) mode=stub ;; *) mode=nostub ;; esac\n'
            b'echo "$mode" >> "$marker"\n'
            b'case ":$PATH:" in *":$outer:"*|*":$outer_entry:"*) echo "leaked-path:$mode" >> "$marker" ;; esac\n'
            b'if command -v claude-review-unrelated-probe >/dev/null 2>&1; then\n'
            b'  echo "leaked-sibling:$mode" >> "$marker"\n'
            b'fi\n'
            b'gh_path=$(command -v gh 2>/dev/null || true)\n'
            b'if [ "$gh_path" = "$outer/gh" ] || [ "$gh_path" = "$outer_entry/gh" ]; then\n'
            b'  echo "leaked-gh:$mode" >> "$marker"\n'
            b'fi\n'
            b'exec ' + _sh_quote_bytes(os.fsencode(JQ)) + b' "$@"\n'
        )
        jq_real.chmod(0o755)
        jq_wrapper = outer / "jq"
        jq_wrapper.write_bytes(b'#!/bin/sh\nexec "${0%/*}/jq-real" "$@"\n')
        jq_wrapper.chmod(0o755)

        poison_gh = outer / "gh"
        poison_gh.write_bytes(b"#!/bin/sh\necho 'poison gh ran' >&2\nexit 99\n")
        poison_gh.chmod(0o755)
        unrelated = outer / "claude-review-unrelated-probe"
        unrelated.write_bytes(b"#!/bin/sh\nexit 0\n")
        unrelated.chmod(0o755)
    except Exception:  # noqa: BLE001 - ends early; _errors_stay_inside covers the rest of the helper
        return None
    cmd = [
        sys.executable, "-B", "-m", "unittest", "discover",
        "-s", str(HERE), "-t", str(HERE),
        "-p", Path(__file__).name,
        "-k", "ExclusionTest.test_no_config_reviews_as_today",
        "-v",
    ]
    result = _run_child_with_path_prefix(cmd, outer_entry)
    if result is None:
        return None
    returncode, out = result
    try:
        data = b""
        if marker.is_file():
            with marker.open("rb") as marker_file:
                data = marker_file.read(_JQ_MARKER_LIMIT + 1)
        lines = data[:_JQ_MARKER_LIMIT].decode("ascii", errors="replace").splitlines()
    except Exception:  # noqa: BLE001 - ends early; _errors_stay_inside covers the rest of the helper
        return None
    return _JqPathFacts(
        exited_ok=returncode == 0,
        skipped="skipped" in out,
        ran_one="Ran 1 test " in out,
        passed=" ... ok" in out,
        tools_used=_JQ_MARKER_USES.issubset(lines),
        leaked=not _JQ_MARKER_LEAKS.isdisjoint(lines),
        foreign=len(data) > _JQ_MARKER_LIMIT
        or any(line not in _JQ_MARKER_USES and line not in _JQ_MARKER_LEAKS for line in lines),
    )


class _LocalsCheckFacts(NamedTuple):
    exited_ok: bool
    failed: bool
    errored: bool
    expected_reason: bool
    exposed: tuple[str, ...]


# Made-up values the #77 regression plants for the jq-path test's child. An unknown warnings action makes each
# Python that reads it print the value, so the jq-path test's own child echoes it into that test's captured output;
# -E keeps the child run here from printing it too.
_LOCALS_PLANTED = {
    "an environment value": "ZZ_JQ_LOCALS_SENTINEL_77",
    "a TMPDIR path": "ZZ_JQ_LOCALS_TMPDIR_77",
    "echoed child output": "ZZ_JQ_LOCALS_WARNINGS_77",
}


# How each #77 case makes the jq-path test fail, and the failure it should report: a jq that fails outright; a caller
# jq that runs the real one but first writes a line naming the child's TMPDIR into the fixture's marker; one that
# instead writes every line the stubs use to report a leak, as a jq spelling a value in those lines would; and one
# that ends the jq-path test's child with a signal it picks, as a jq spelling a value in the exit status would.
_LOCALS_CASES = {
    "a failing jq": "the step test failed with jq outside /usr/bin and /bin",
    "a jq that writes to the marker": "something other than the fixture's stubs wrote to the jq-path test's marker",
    "a jq that writes the stubs' own lines": "caller tool directory leaked onto step PATH",
    "a jq that picks the child's exit status": "the step test failed with jq outside /usr/bin and /bin",
}


@_errors_stay_inside
def _jq_locals_check_facts(tmp: Path, case: str) -> _LocalsCheckFacts | None:
    # Runs the jq-path test under unittest --locals with the case's jq and the planted values. Its paths sit under
    # the caller's TMPDIR and its output is the child's report, so, as in _jq_outside_system_path_facts, only fixed
    # facts and the planted values' labels leave this frame. Returns None if it can't be set up, start, or finish,
    # or fails in any other way (_errors_stay_inside).
    assert BASH is not None and JQ is not None  # nosec B101 - the caller skips first
    try:
        case_dir = tmp / f"case-{list(_LOCALS_CASES).index(case)}"
        fake_bin = case_dir / "fake-bin"
        fake_bin.mkdir(parents=True)
        _write_exec_launcher(fake_bin / "bash", BASH)
        child_tmp = case_dir / _LOCALS_PLANTED["a TMPDIR path"]
        child_tmp.mkdir()
        child_home = case_dir / "child-home"
        child_home.mkdir()
        case_jq = fake_bin / "jq"
        if case == "a failing jq":
            case_jq.write_bytes(b"#!/bin/sh\nexit 1\n")
        elif case == "a jq that picks the child's exit status":
            case_jq.write_bytes(
                b"#!/bin/sh\n"
                b"p=$PPID\n"
                b"while [ \"${p:-1}\" -gt 1 ]; do\n"
                b"  case \"$(PATH=/usr/bin:/bin ps -o comm= -p \"$p\")\" in *[Pp]ython*) kill -USR2 \"$p\"; exit 1 ;; esac\n"
                b"  p=$(PATH=/usr/bin:/bin ps -o ppid= -p \"$p\" | tr -d ' ')\n"
                b"done\n"
                b"exit 1\n"
            )
        elif case == "a jq that writes the stubs' own lines":
            child_tmp_q = _sh_quote_bytes(os.fsencode(str(child_tmp)))
            lines = "".join(f"{line}\n" for line in sorted(_JQ_MARKER_LEAKS)).encode("ascii")
            case_jq.write_bytes(
                b"#!/bin/sh\n"
                b"for marker in " + child_tmp_q + b"/claude-review-test-*/tools-used.log; do\n"
                b"  if [ -f \"$marker\" ]; then printf '%s' " + _sh_quote_bytes(lines) + b' >> "$marker"; fi\n'
                b"done\n"
                b"exec " + _sh_quote_bytes(os.fsencode(JQ)) + b' "$@"\n'
            )
        else:
            child_tmp_q = _sh_quote_bytes(os.fsencode(str(child_tmp)))
            case_jq.write_bytes(
                b"#!/bin/sh\n"
                b"for marker in " + child_tmp_q + b"/claude-review-test-*/tools-used.log; do\n"
                b"  if [ -f \"$marker\" ]; then printf 'leaked-%s\\n' " + child_tmp_q + b' >> "$marker"; fi\n'
                b"done\n"
                b"exec " + _sh_quote_bytes(os.fsencode(JQ)) + b' "$@"\n'
            )
        case_jq.chmod(0o755)
    except Exception:  # noqa: BLE001 - ends early; _errors_stay_inside covers the rest of the helper
        return None
    child_env = {
        "PATH": f"{fake_bin}:/usr/bin:/bin",
        "HOME": str(child_home),
        "TMPDIR": str(child_tmp),
        "PYTHON_COLORS": "0",
        "PYTHONIOENCODING": "utf-8",
        "PYTHONWARNINGS": _LOCALS_PLANTED["echoed child output"],
        "CLAUDE_REVIEW_SYNTHETIC_VAR": _LOCALS_PLANTED["an environment value"],
    }
    if STAT is not None:  # where /usr/bin's stat isn't GNU stat (macOS), the step tests need this one (#86)
        child_env["CLAUDE_REVIEW_STAT"] = STAT
    target = f"{Path(__file__).stem}.ExclusionTest.test_step_tests_use_jq_outside_system_path"
    try:
        run = subprocess.run(  # nosec B603 - fixed argv
            [sys.executable, "-B", "-E", "-m", "unittest", "--locals", target],
            cwd=HERE,
            env=child_env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
            check=False,
        )
        out = run.stdout + run.stderr
        # The exit status the signalling case's child ends with; the report must not show it. Looked up here rather
        # than at import because Windows has no SIGUSR2, and this helper runs only where the step tests do.
        picked = -int(signal.SIGUSR2)
        return _LocalsCheckFacts(
            exited_ok=run.returncode == 0,
            failed="FAIL: " in out,
            errored="ERROR: " in out,
            expected_reason=_LOCALS_CASES[case] in out,
            exposed=tuple(what for what, value in _LOCALS_PLANTED.items() if value.lower() in out.lower())
        + (("a line the stubs write to their marker",) if any(line in out for line in _JQ_MARKER_LEAKS) else ())
        + (("the exit status a caller tool picked",) if f"{picked} != 0" in out or f"={picked}," in out else ()),
        )
    except Exception:  # noqa: BLE001 - ends early; _errors_stay_inside covers the rest of the helper
        return None


STUB_GH = r"""#!/usr/bin/env bash
# Stand-in for gh: answers the fetch and post steps' reads from files in $STUB, saves what the post step
# would write into $STUB/posted, and contacts nothing. Each write is logged in $STUB/writes.log as its file's
# number, method, and path, and answers with id = that number + 1 (a DELETE logs an empty {} as its file). A case can
# have the PR move as a comment is posted (pr.after-post.json replaces pr.json, and pulls-exit.after-post replaces
# pulls-exit, on the next issue comment POST), have the PR lookup print its answer and then exit with the code in
# pulls-exit, or refuse every PATCH (refuse-patch), every DELETE (refuse-delete), every issue comment POST after the
# first (refuse-later-posts), the next issue comment POST without writing (reject-next-post), the batch inline review
# (refuse-batch-review), every individual inline comment after the first (refuse-later-inline), or GET issue comments
# (refuse-get-comments). ambiguous-post writes the issue comment and exits 1 without printing an id; post-id-response
# replaces the JSON returned by the next issue comment POST; extra-comments.json pre-seeds GET issue comments;
# crlf-comments turns LF into CRLF in GET issue comments bodies.
set -euo pipefail
path=""; jqexpr=""; accept=""; input=""; method=POST
args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do
  case "${args[$i]}" in
    repos/*) path="${args[$i]}" ;;
    --jq) jqexpr="${args[$((i + 1))]}" ;;
    -H) accept="${args[$((i + 1))]}" ;;
    --input) input="${args[$((i + 1))]}" ;;
    -X|--method) method="${args[$((i + 1))]}" ;;
  esac
done
if [ -n "$input" ] || [ "$method" = DELETE ]; then
  if [ "$method" = PATCH ] && [ -f "$STUB/refuse-patch" ]; then echo "stub gh: PATCH refused" >&2; exit 1; fi
  if [ "$method" = DELETE ] && [ -f "$STUB/refuse-delete" ]; then echo "stub gh: DELETE refused" >&2; exit 1; fi
  if [ "$method" = POST ] && [ -f "$STUB/refuse-batch-review" ] && [[ "$path" == */pulls/*/reviews ]]; then
    echo "stub gh: batch review refused" >&2; exit 1
  fi
  if [ "$method" = POST ] && [ -f "$STUB/refuse-later-inline" ] && [[ "$path" == */pulls/*/comments ]] && grep -q ' POST .*/pulls/.*/comments$' "$STUB/writes.log" 2>/dev/null; then
    echo "stub gh: inline comment refused" >&2; exit 1
  fi
  if [ "$method" = POST ] && [ -f "$STUB/refuse-later-posts" ] && grep -q ' POST .*/issues/.*/comments$' "$STUB/writes.log" 2>/dev/null; then
    echo "stub gh: POST refused" >&2; exit 1
  fi
  if [ "$method" = POST ] && [[ "$path" == */issues/*/comments ]] && [ -f "$STUB/reject-next-post" ]; then
    rm -f "$STUB/reject-next-post"
    echo "stub gh: POST rejected" >&2; exit 1
  fi
  mkdir -p "$STUB/posted"
  n=$(printf '%03d' "$(ls "$STUB/posted" | wc -l)")
  if [ -n "$input" ]; then cp "$input" "$STUB/posted/$n.json"; else echo '{}' > "$STUB/posted/$n.json"; fi
  echo "$n $method $path" >> "$STUB/writes.log"
  case "$method $path" in
    "POST "*/issues/*/comments)
      if [ -f "$STUB/pr.after-post.json" ]; then mv "$STUB/pr.after-post.json" "$STUB/pr.json"; fi
      if [ -f "$STUB/pulls-exit.after-post" ]; then mv "$STUB/pulls-exit.after-post" "$STUB/pulls-exit"; fi
      if [ -f "$STUB/ambiguous-post" ]; then rm -f "$STUB/ambiguous-post"; echo "stub gh: connection reset after write" >&2; exit 1; fi ;;
  esac
  if [ "$method" = POST ] && [[ "$path" == */issues/*/comments ]] && [ -f "$STUB/post-id-response" ]; then
    response=$(cat "$STUB/post-id-response")
    rm -f "$STUB/post-id-response"
  else
    response="{\"id\": $((10#$n + 1))}"
  fi
  if [ -n "$jqexpr" ]; then jq -r "$jqexpr" <<<"$response"; else echo "$response"; fi
  exit 0
fi
case "$path" in
  */pulls/*) if [ -n "$jqexpr" ]; then jq -r "$jqexpr" "$STUB/pr.json"; else cat "$STUB/pr.json"; fi
    if [ -f "$STUB/pulls-exit" ]; then exit "$(cat "$STUB/pulls-exit")"; fi ;;
  */issues/*/comments*)
    if [ -f "$STUB/refuse-get-comments" ]; then echo "stub gh: GET comments refused" >&2; exit 1; fi
    if [ -f "$STUB/extra-comments.json" ]; then
      state=$(jq 'map({key: (.id | tostring), value: .}) | from_entries' "$STUB/extra-comments.json")
    else
      state='{}'
    fi
    if [ -f "$STUB/writes.log" ]; then
      while IFS=' ' read -r num m p; do
        case "$m $p" in
          "POST "*/issues/*/comments)
            cid=$((10#$num + 1))
            state=$(jq --arg k "$cid" --argjson id "$cid" --slurpfile doc "$STUB/posted/$num.json" '.[$k] = {id: $id, user: {login: "github-actions[bot]", type: "Bot"}, body: ($doc[0].body // "")}' <<<"$state") ;;
          "PATCH "*/issues/comments/*)
            cid="${p##*/}"
            state=$(jq --arg k "$cid" --slurpfile doc "$STUB/posted/$num.json" 'if has($k) then .[$k].body = ($doc[0].body // "") else . end' <<<"$state") ;;
          "DELETE "*/issues/comments/*)
            cid="${p##*/}"
            state=$(jq --arg k "$cid" 'del(.[$k])' <<<"$state") ;;
        esac
      done < "$STUB/writes.log"
    fi
    if [ -f "$STUB/crlf-comments" ]; then
      jq '[to_entries | sort_by(.value.id)[] | .value | if (.body | type) == "string" then .body |= (gsub("\r\n"; "\n") | gsub("\n"; "\r\n")) else . end]' <<<"$state"
    else
      jq '[to_entries | sort_by(.value.id)[] | .value]' <<<"$state"
    fi ;;
  */compare/*)
    if [ "$accept" = "Accept: application/vnd.github.diff" ]; then cat "$STUB/pr.diff"
    elif [ -n "$jqexpr" ]; then jq -r "$jqexpr" "$STUB/compare.json"
    else cat "$STUB/compare.json"; fi ;;
  */git/blobs/*) echo "${path##*/}" >> "$STUB/blob-reads"; cat "$STUB/blobs/${path##*/}" ;;
  */git/trees/*) tree="${path##*/}"; [ "${tree#*\?}" = "recursive=1" ] || { echo "stub gh: a tree read without recursive=1" >&2; exit 1; }
    cat "$STUB/trees/${tree%%\?*}.json" ;;
  *) echo "stub gh: unexpected call $*" >&2; exit 1 ;;
esac
"""


def _workflow_text() -> str:
    # CLAUDE_REVIEW_WORKFLOW can name any file, so a read or decode failure fails with fixed text. `from None`
    # keeps the original error out of the log: chained, it would print part of the file or its path.
    try:
        return WORKFLOW.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        raise AssertionError("the workflow file could not be read as UTF-8 text") from None


def _workflow_bytes() -> bytes:
    # Pass the bytes straight to the fixture writer. A later assertion can dump all the test's locals.
    return _workflow_text().encode("utf-8")


# A repo fixture can request a workflow copy without holding its contents in the caller's locals.
_WORKFLOW_FIXTURE = object()


@_errors_stay_inside
def _write_workflow_copy(dest: Path) -> str:
    try:
        data = _workflow_bytes()
    except AssertionError as exc:
        return str(exc)
    dest.write_bytes(data)
    return ""


def _workflow() -> dict[str, Any]:
    # Never keep the raw text or a non-mapping value in a failing frame: unittest --locals dumps frame locals.
    try:
        doc = yaml.safe_load(_workflow_text())
    except AssertionError:
        raise
    except Exception:  # like check_boundary.py: YAML errors quote a line, tag constructor errors the value
        raise AssertionError("the workflow file is not valid YAML") from None
    if isinstance(doc, dict):
        return doc
    del doc
    raise AssertionError("the workflow file is not a YAML mapping")


def _extract_job_steps(wf: dict[str, Any], job: str) -> list[dict[str, Any]] | None:
    jobs = wf.get("jobs")
    job_obj = jobs.get(job) if isinstance(jobs, dict) else None
    steps = job_obj.get("steps") if isinstance(job_obj, dict) else None
    if isinstance(steps, list) and all(isinstance(step, dict) for step in steps):
        return steps
    return None


def _post_run_url() -> str:
    for step in _extract_job_steps(_workflow(), "post") or []:
        if step.get("name") == "Post the review":
            env = step.get("env")
            url = env.get("RUN_URL") if isinstance(env, dict) else None
            return url if isinstance(url, str) else ""
    return ""


def _review_steps_env_error(steps: list[dict[str, Any]], forbidden: str, forbidden_msg: str) -> str | None:
    for step in steps:
        # A present env must be a mapping, even an explicit null; only an absent key means no env.
        if "env" in step and not isinstance(step["env"], dict):
            return "a review step's env is not a mapping"
        env = step.get("env", {})
        # GitHub takes only scalar env values, and only text can hold the expression. Nothing is converted to
        # text: an integer past Python's digit limit raises, and an alias chain would expand without end.
        if not all(value is None or isinstance(value, (str, bool, int, float)) for value in env.values()):
            return "a review step's env value is not a scalar"
        if not all(not isinstance(value, str) or forbidden not in value for value in env.values()):
            return forbidden_msg
    return None


def _claude_output_env_error() -> str | None:
    steps = _extract_job_steps(_workflow(), "review")
    if steps is None:
        return "the review job has no list of steps"
    problem = _review_steps_env_error(steps, "steps.claude.outputs.structured_output", "a review step's env carries Claude's answer")
    if problem is not None:
        return problem
    check_steps = [step for step in steps if step.get("id") == "check"]
    if len(check_steps) != 1:
        return "the review job has no single check step"
    if "RESULT" in check_steps[0].get("env", {}):
        return "the check step's env carries RESULT"
    return None


def _excluded_paths_env_error() -> str | None:
    steps = _extract_job_steps(_workflow(), "review")
    if steps is None:
        return "the review job has no list of steps"
    problem = _review_steps_env_error(steps, "steps.exclude.outputs", "a review step's env carries exclude's raw step output")
    if problem is not None:
        return problem
    exclude = [step for step in steps if step.get("id") == "exclude"]
    if len(exclude) != 1:
        return "the review job has no single exclude step"
    gate = [step for step in steps if step.get("id") == "gate"]
    if len(gate) != 1:
        return "the review job has no single gate step"
    if "PATHS" in gate[0].get("env", {}):
        return "the gate step's env carries PATHS"
    expected = "${{ runner.temp }}/claude-review-excluded.json"
    if exclude[0].get("env", {}).get("PATHS_FILE") != expected:
        return "exclude does not write PATHS_FILE"
    if gate[0].get("env", {}).get("PATHS_FILE") != expected:
        return "gate does not read PATHS_FILE"
    return None


def _hidden_characters_error() -> str | None:
    defs = [line.strip() for line in _workflow_text().splitlines() if line.strip().startswith("def unseen:")]
    if len(defs) != 3:
        return "the check step, the post step's publisher, and its screen must each define unseen once"
    if len(set(defs)) != 1:
        return "the screens and the publisher must remove the same characters"
    return None


def _dump_workflow(wf: dict[str, Any]) -> tuple[str | None, str | None]:
    try:
        return yaml.safe_dump({("on" if k is True else k): v for k, v in wf.items()}, sort_keys=False), None
    except Exception:
        return None, "the workflow could not be serialized as YAML"


def _find_checkout_in_steps(steps: list[dict[str, Any]]) -> dict[str, Any] | None:
    for step in steps:
        uses = step.get("uses")
        if isinstance(uses, str) and uses.startswith("actions/checkout"):
            return step
    return None


def _mutation_steps(wf: dict[str, Any], job: str) -> list[dict[str, Any]]:
    steps = _extract_job_steps(wf, job)
    if steps is None:
        del wf
        raise AssertionError(f"the {job} job has no list of steps")
    return steps


def _resolve_pr_step(wf: dict[str, Any]) -> dict[str, Any]:
    try:
        steps = _mutation_steps(wf, "resolve")
    finally:
        del wf
    step = next((item for item in steps if item.get("id") == "pr"), None)
    if step is not None:
        return step
    del steps, step
    raise AssertionError("the resolve job has no pr step")


def _run_exclusion_order_checks(
    check_wf: Callable[[dict[str, Any]], tuple[int, list[str]]],
) -> tuple[list[tuple[str, str | None]], str | None]:
    wf = _workflow()
    steps = _extract_job_steps(wf, "review")
    if steps is None:
        return [], "the review job has no list of steps"
    ids = [step.get("id") for step in steps]
    if ids.count("exclude") != 1 or ids.count("gate") != 1:
        return [], "the review job has no single exclude and gate step"
    roles = ("exclude", "gate", "Refuse debug logging", "Fetch the change", "prompt", "claude", "check")
    resolved: dict[str, int] = {}
    for key in roles:
        matches = [i for i, step in enumerate(steps) if key in (step.get("id"), step.get("name"))]
        if not matches:
            return [], f"no step {key!r} in job 'review' of the workflow"
        if len(matches) != 1:
            return [], f"the review job has multiple {key!r} steps"
        resolved[key] = matches[0]
    if len(set(resolved.values())) != len(roles):
        return [], "the review job's required exclusion-order steps are not distinct"
    if _find_checkout_in_steps(steps) is None:
        return [], "the review job has no checkout step"

    def index(w: dict[str, Any], key: str) -> int:
        for i, step in enumerate(_mutation_steps(w, "review")):
            if key in (step.get("id"), step.get("name")):
                return i
        raise AssertionError("the review job lacks a required exclusion step")

    def move(w: dict[str, Any], key: str, before: str) -> None:
        st = _mutation_steps(w, "review")
        step = st.pop(index(w, key))
        st.insert(index(w, before), step)

    cases: dict[str, tuple[Callable[[dict[str, Any]], None], str]] = {
        "no exclude step": (lambda w: _mutation_steps(w, "review").pop(index(w, "exclude")), "no single run step with id exclude"),
        "no gate step": (lambda w: _mutation_steps(w, "review").pop(index(w, "gate")), "no single run step with id gate"),
        "two gate steps": (lambda w: _mutation_steps(w, "review").insert(index(w, "gate"), copy.deepcopy(_mutation_steps(w, "review")[index(w, "gate")])), "no single run step with id gate"),
        "two gate steps, other case": (lambda w: _mutation_steps(w, "review").insert(index(w, "gate"), {"id": "GATE", "run": "true"}), "no single run step with id gate"),
        "the exclude step before the checkout": (lambda w: move(w, "exclude", "Refuse debug logging"), "a checkout comes after the exclude step"),
        "a second checkout after the exclude step": (lambda w: _mutation_steps(w, "review").insert(index(w, "gate"), copy.deepcopy(_checkout(w))), "a checkout comes after the exclude step"),
        "the gate before the exclude step": (lambda w: move(w, "gate", "exclude"), "the gate step comes before the exclude step"),
        "the fetch before the gate": (lambda w: move(w, "Fetch the change", "gate"), "before the gate step"),
        "the Claude step before the gate": (lambda w: move(w, "claude", "gate"), "before the gate step"),
        "the fetch after the Claude step": (lambda w: move(w, "claude", "Fetch the change"), "fetched after the Claude step"),
        "the gate may fail and go on": (lambda w: _mutation_steps(w, "review")[index(w, "gate")].__setitem__("continue-on-error", True), "sets if or continue-on-error"),
        "the exclude step may fail and go on": (lambda w: _mutation_steps(w, "review")[index(w, "exclude")].__setitem__("continue-on-error", True), "sets if or continue-on-error"),
        "a step between exclude and gate sets continue-on-error": (lambda w: _mutation_steps(w, "review").insert(index(w, "gate"), {"run": "true", "continue-on-error": True}), "sets if or continue-on-error"),
        "a step between exclude and gate sets if": (lambda w: _mutation_steps(w, "review").insert(index(w, "gate"), {"run": "true", "if": "${{ always() }}"}), "sets if or continue-on-error"),
        "the fetch runs after a stop": (lambda w: _mutation_steps(w, "review")[index(w, "Fetch the change")].__setitem__("if", "${{ always() }}"), "does not guard against steps.gate.outputs.excluded"),
        "the prompt runs after a stop": (lambda w: _mutation_steps(w, "review")[index(w, "prompt")].__setitem__("if", "${{ !cancelled() }}"), "does not guard against steps.gate.outputs.excluded"),
        "the fetch drops its gate guard": (lambda w: _mutation_steps(w, "review")[index(w, "Fetch the change")].pop("if", None), "does not guard against steps.gate.outputs.excluded"),
        "the Claude step drops its gate guard": (lambda w: _mutation_steps(w, "review")[index(w, "claude")].pop("if", None), "does not guard against steps.gate.outputs.excluded"),
        "the check step drops its gate guard": (lambda w: _mutation_steps(w, "review")[index(w, "check")].pop("if", None), "does not guard against steps.gate.outputs.excluded"),
        "the check step may fail and go on": (lambda w: _mutation_steps(w, "review")[index(w, "check")].__setitem__("continue-on-error", True), "sets continue-on-error after the gate step"),
    }
    results: list[tuple[str, str | None]] = []
    for label, (mutate, phrase) in cases.items():
        try:
            mutated = copy.deepcopy(wf)
            mutate(mutated)
            code, messages = check_wf(mutated)
        except AssertionError as exc:
            results.append((label, str(exc)))
            continue
        except Exception:
            return [], "the workflow could not be copied or mutated cleanly"
        if code != 1:
            results.append((label, f"{label}: not refused"))
        elif not any(phrase in m for m in messages):
            results.append((label, f"{label}: no message names the rule broken"))
        else:
            results.append((label, None))
    return results, None


def _missing_deny_list_error(check_wf: Callable[[dict[str, Any]], tuple[int, list[str]]]) -> str | None:
    wf = _workflow()
    claude, err = _find_claude(wf)
    if err is not None or claude is None:
        return err
    with_map = claude.get("with")
    claude_args = with_map.get("claude_args") if isinstance(with_map, dict) else None
    if not isinstance(claude_args, str):
        return "the Claude step has no string claude_args"
    with_map["claude_args"] = "\n".join(line for line in claude_args.splitlines() if not line.startswith("--disallowedTools"))
    try:
        code, messages = check_wf(wf)
    except AssertionError as exc:
        return str(exc)
    except Exception:
        return "the workflow could not be checked cleanly"
    if code != 1:
        return "removing --disallowedTools was not refused"
    for tool in READS:
        for path in PROTECTED:
            if not _deny_gap(messages, tool, path):
                return f"missing deny-list check did not report {tool} on {path}"
    return None


def _debug_guard_spec(wf: dict[str, Any]) -> tuple[str | None, str | None]:
    steps = _extract_job_steps(wf, "review")
    if steps is None:
        return None, "the review job has no list of steps"
    guard = next((i for i, step in enumerate(steps) if step.get("name") == "Refuse debug logging"), None)
    if guard is None:
        return None, "no step 'Refuse debug logging' in job 'review' of the workflow"
    claude = next((i for i, step in enumerate(steps)
                   if isinstance(step.get("uses"), str) and step["uses"].startswith("anthropics/claude-code-action")), None)
    if claude is None:
        return None, "the review job has no Claude step"
    if not (guard < claude):
        return None, "the debug guard must run before the Claude step"
    step = steps[guard]
    script = step.get("run")
    if not isinstance(script, str):
        return None, "step 'Refuse debug logging' in job 'review' has no run script"
    if "env" in step and not isinstance(step["env"], dict):
        return None, "the debug guard step's env is not a mapping"
    raw_settings = step.get("env", {}).get("DEBUG_SETTINGS", "")
    if not isinstance(raw_settings, str):
        return None, "the debug guard step's DEBUG_SETTINGS is not a string"
    for name in ("secrets.ACTIONS_RUNNER_DEBUG", "vars.ACTIONS_RUNNER_DEBUG", "secrets.ACTIONS_STEP_DEBUG", "vars.ACTIONS_STEP_DEBUG"):
        if f"({name} != '' && {name} != 'false')" not in raw_settings:
            return None, f"the guard must count any {name} but empty or false as on"
    return script, None


def _fetch_step_if(wf: dict[str, Any]) -> tuple[str | None, str | None]:
    steps = _extract_job_steps(wf, "review")
    if steps is None:
        return None, "the review job has no list of steps"
    for step in steps:
        if step.get("name") == "Fetch the change":
            cond = step.get("if", "")
            if not isinstance(cond, str):
                return None, "step 'Fetch the change' in job 'review' has a non-string if condition"
            return re.sub(r"\s+", " ", cond).strip(), None
    return None, "the review job has no Fetch the change step"


def _find_step(wf: dict[str, Any], job: str, key: str) -> tuple[str | None, str | None]:
    steps = _extract_job_steps(wf, job)
    if steps is None:
        return None, f"the {job} job has no list of steps"
    for step in steps:
        if key in (step.get("id"), step.get("name")):
            run = step.get("run")
            if isinstance(run, str):
                return run, None
            return None, f"step {key!r} in job {job!r} has no run script"
    return None, f"no step {key!r} in job {job!r} of the workflow"


def _step(wf: dict[str, Any], job: str, key: str) -> str:
    run, err = _find_step(wf, job, key)
    if err is None and run is not None:
        return run
    del wf, run
    raise AssertionError(err)


def _find_claude(wf: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    steps = _extract_job_steps(wf, "review")
    if steps is None:
        return None, "the review job has no list of steps"
    for step in steps:
        uses = step.get("uses")
        if isinstance(uses, str) and uses.startswith("anthropics/claude-code-action"):
            return step, None
    return None, "the review job has no Claude step"


def _claude(wf: dict[str, Any]) -> dict[str, Any]:
    step, err = _find_claude(wf)
    if err is None and step is not None:
        return step
    del wf, step
    raise AssertionError(err)


def _find_checkout(wf: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    steps = _extract_job_steps(wf, "review")
    if steps is None:
        return None, "the review job has no list of steps"
    step = _find_checkout_in_steps(steps)
    if step is not None:
        return step, None
    return None, "the review job has no checkout step"


def _checkout(wf: dict[str, Any]) -> dict[str, Any]:
    step, err = _find_checkout(wf)
    if err is None and step is not None:
        return step
    del wf, step
    raise AssertionError(err)


def _claude_args_text(wf: dict[str, Any]) -> tuple[str | None, str | None]:
    step, err = _find_claude(wf)
    if err is not None or step is None:
        return None, err or "the review job has no Claude step"
    inputs = step.get("with")
    raw = inputs.get("claude_args") if isinstance(inputs, dict) else None
    if not isinstance(raw, str):
        return None, "the Claude step has no string claude_args"
    return raw, None


def _edit_claude_args(wf: dict[str, Any], old: str, new: str) -> str | None:
    step, err = _find_claude(wf)
    if err is not None or step is None:
        return err or "the review job has no Claude step"
    inputs = step.get("with")
    raw = inputs.get("claude_args") if isinstance(inputs, dict) else None
    if not isinstance(raw, str):
        return "the Claude step has no string claude_args"
    if old not in raw:
        return f"the Claude step's claude_args does not contain {old!r}"
    inputs["claude_args"] = raw.replace(old, new)
    return None


def _args(wf: dict[str, Any], old: str, new: str) -> None:
    err = _edit_claude_args(wf, old, new)
    if err is not None:
        del wf
        raise AssertionError(err) from None


def _claude_args_contains(rule: str) -> tuple[bool, str | None]:
    try:
        wf = _workflow()
    except AssertionError as exc:
        msg = exc.args[0] if exc.args and isinstance(exc.args[0], str) else "failed to load the workflow"
        return False, msg
    raw, err = _claude_args_text(wf)
    if err is not None or raw is None:
        return False, err or "the Claude step has no string claude_args"
    return rule in raw, None


def _run_mutation_check(
    check_wf: Callable[[dict[str, Any]], tuple[int, list[str]]],
    mutate: Callable[[dict[str, Any]], Any],
    verify: Callable[[int, list[str]], str | None],
) -> str | None:
    try:
        wf = _workflow()
    except AssertionError as exc:
        return exc.args[0] if exc.args and isinstance(exc.args[0], str) else "failed to load the workflow"
    try:
        mutate(wf)
    except AssertionError as exc:
        return exc.args[0] if exc.args and isinstance(exc.args[0], str) else "workflow mutation failed"
    except Exception:
        return "the workflow lacks the expected structure for this mutation"
    try:
        code, messages = check_wf(wf)
    except Exception:
        return "the workflow could not be checked cleanly"
    try:
        return verify(code, messages)
    except Exception:
        return "the workflow checker returned unusable diagnostics"


def _absolutize_path_list(value: str) -> str:
    if not value:
        return value
    cwd = os.getcwd()
    parts: list[str] = []
    for entry in value.split(os.pathsep):
        if not entry:
            parts.append("" if os.name == "nt" else cwd)
        elif os.name == "nt":
            if len(entry) >= 2 and entry[0] == entry[-1] == '"':
                inner = entry[1:-1]
                parts.append(f'"{os.path.abspath(inner)}"' if inner else entry)
            else:
                parts.append(os.path.abspath(entry))
        else:
            # Preserve symlink/.. spelling on POSIX, matching _resolve_tool: os.path.abspath collapses it lexically.
            parts.append(entry if os.path.isabs(entry) else os.path.join(cwd, entry))
    return os.pathsep.join(parts)


def _run_boundary_python(args: list[str], workflow: Path | None = None, *,
                         limit: Callable[[], None] | None = None, timeout: int = 60,
                         extra_env: Mapping[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    # The child needs platform and tool paths, but no service credentials or parent Python flags. Its user
    # site-packages, where `pip install --user` puts PyYAML, comes from HOME, or APPDATA on Windows, or
    # PYTHONUSERBASE when set; all three only locate that folder.
    names = ("PATH", "SystemRoot", "WINDIR", "HOME", "USERPROFILE", "APPDATA", "PYTHONUSERBASE", "TMP", "TEMP", "TMPDIR")
    env = {name: os.environ[name] for name in names if name in os.environ}
    if "PATH" in env:
        env["PATH"] = _absolutize_path_list(env["PATH"])
    env.update(PYTHON_COLORS="0", PYTHONIOENCODING="utf-8")
    if extra_env:
        env.update(extra_env)
    if workflow is not None:
        env["CLAUDE_REVIEW_WORKFLOW"] = str(workflow)
    return subprocess.run([sys.executable, "-B", *args], cwd=HERE, env=env,  # nosec B603 - fixed argv
                          preexec_fn=limit, capture_output=True, text=True, encoding="utf-8", timeout=timeout, check=False)


def _non_linux_gate_error() -> str | None:
    # Patch the platform before importing the module so class decorators also see Darwin.
    script = (
        "import os, shutil, sys, unittest\n"
        "sys.platform = 'darwin'\n"
        "shutil.which = lambda name: f'/usr/bin/{name}'\n"
        "if 'overrides' in sys.argv:\n"
        "    os.environ.update(CLAUDE_REVIEW_BASH='bad-bash', CLAUDE_REVIEW_STAT='bad-stat')\n"
        f"import {Path(__file__).stem} as m\n"
        "if m.BASH is not None or m.JQ is not None or m.TOOL_ENV_ERROR or m.STEPS_RUN is not False:\n"
        "    sys.exit(10)\n"
        "for cls in (m.CoverageTest, m.RenderedScreenTest, m.ResolveTest, m.ExclusionTest):\n"
        "    suite = unittest.defaultTestLoader.loadTestsFromTestCase(cls)\n"
        "    count = suite.countTestCases()\n"
        "    result = unittest.TestResult()\n"
        "    suite.run(result)\n"
        "    if not count or not result.wasSuccessful() or result.testsRun != count or len(result.skipped) != count:\n"
        "        sys.exit(11)\n"
        "    if any(reason != m.STEPS_SKIP for _test, reason in result.skipped):\n"
        "        sys.exit(12)\n"
    )
    try:
        for args in (["-c", script], ["-O", "-c", script, "overrides"]):
            result = _run_boundary_python(args)
            if result.returncode:
                break
    except subprocess.TimeoutExpired:
        return "the non-Linux gating check did not finish within 60 seconds"
    except Exception:
        return "the non-Linux gating check could not run cleanly"
    return {
        0: None,
        # 10 and up, so an import error or uncaught exception (exit 1) can't pass for a gating result.
        10: "Linux step tools or tests were enabled on Darwin",
        11: "the Darwin subprocess did not skip all four workflow step suites",
        12: "the Darwin subprocess reported an unexpected skip reason",
    }.get(result.returncode, "the non-Linux gating check could not run cleanly")


def _user_site_error() -> str | None:
    # Like the other child checks, every failure ends as fixed text, so the child's environment never reaches a
    # unittest failure frame.
    try:
        run = _run_boundary_python(["-c", "import site; print(site.getusersitepackages())"])
        if run.returncode != 0 or run.stdout.strip() != site.getusersitepackages():
            return "the boundary child looks for user site-packages somewhere other than this Python"
    except subprocess.TimeoutExpired:
        return "the user site-packages check did not finish within 60 seconds"
    except Exception:
        return "the user site-packages check could not run cleanly"
    return None


def _workflow_loader_case_error(target: str, raw: bytes | Callable[[], bytes] | None, phrase: str, sentinel: str) -> str | None:
    # Neither the child's environment nor its output belongs in a unittest failure frame.
    try:
        with tempfile.TemporaryDirectory() as tmp:
            planted = Path(tmp) / f"{sentinel}.yml"
            if raw is not None:
                planted.write_bytes(raw() if callable(raw) else raw)
            extra_env = {}
            if BASH_ENV:
                extra_env["CLAUDE_REVIEW_BASH"] = BASH_ENV
            if STAT:
                extra_env["CLAUDE_REVIEW_STAT"] = STAT
            run = _run_boundary_python(["-m", "unittest", "--locals", target], planted, extra_env=extra_env)
            out = run.stdout + run.stderr
    except subprocess.TimeoutExpired:
        return "the workflow loader check did not finish within 60 seconds"
    except Exception:
        return "the workflow loader check could not run cleanly"
    if run.returncode == 0:
        return "accepted malformed workflow"
    if "ERROR: " in out:
        return "the workflow loader crashed instead of failing cleanly"
    if "FAIL: " not in out:
        return "the workflow loader did not record a unittest FAIL"
    if "During handling of" in out or "direct cause" in out:
        return "the workflow loader chained the underlying exception"
    if sentinel in out:
        return "the workflow loader leaked file content, keys, or path"
    if phrase not in out:
        return "the workflow loader failed without its fixed message"
    return None


# Each case undoes one part of the boundary; label -> (mutation, a phrase the checker's message must carry).
MUTATIONS: dict[str, tuple[Callable[[dict[str, Any]], None], str]] = {
    "write permission": (lambda w: w["jobs"]["review"]["permissions"].__setitem__("pull-requests", "write"), "other than read or none"),
    "id-token write": (lambda w: w["jobs"]["review"]["permissions"].__setitem__("id-token", "write"), "other than read or none"),
    "permission as an expression": (lambda w: w["jobs"]["review"]["permissions"].__setitem__("contents", "${{ 'write' }}"), "other than read or none"),
    "write-all permissions": (lambda w: w["jobs"]["review"].__setitem__("permissions", "write-all"), "not an explicit read-only list"),
    "no job permissions": (lambda w: w["jobs"]["review"].pop("permissions"), "not an explicit read-only list"),
    "lowercase secret in the post job": (lambda w: _mutation_steps(w, "post")[0]["env"].__setitem__("T", "${{ secrets.claude_code_oauth_token }}"), "job post"),
    "indexed secret in the post job": (lambda w: _mutation_steps(w, "post")[0]["env"].__setitem__("T", "${{ secrets['CLAUDE_CODE_OAUTH_TOKEN'] }}"), "job post"),
    "toJSON(secrets) in the post job": (lambda w: _mutation_steps(w, "post")[0]["env"].__setitem__("T", "${{ toJSON(secrets) }}"), "job post"),
    "secret in workflow env": (lambda w: w.__setitem__("env", {"T": "${{ secrets.claude_code_oauth_token }}"}), "workflow-level env"),
    "PAT as github_token": (lambda w: _claude(w)["with"].__setitem__("github_token", "${{ secrets.ADMIN_PAT }}"), "not the workflow token"),
    "reusable workflow with secrets: inherit": (lambda w: w["jobs"].__setitem__("extra", {"uses": "o/r/.github/workflows/x.yml@main", "secrets": "inherit", "permissions": {"pull-requests": "write"}}), "reusable workflow"),
    "second Claude step, other case": (lambda w: _mutation_steps(w, "review").append({"uses": f"Anthropics/Claude-Code-Action@{SHA}", "with": {"claude_args": "--tools Bash"}}), "--tools includes a tool"),
    "Claude subpath action": (lambda w: _mutation_steps(w, "review").append({"uses": f"anthropics/claude-code-action/base-action@{SHA}"}), "not a reviewed revision"),
    "local composite action": (lambda w: _mutation_steps(w, "review").append({"uses": "./.github/actions/claude"}), "not a reviewed revision"),
    "unpinned action": (lambda w: _claude(w).__setitem__("uses", "anthropics/claude-code-action@v1"), "not a reviewed revision"),
    "unreviewed action revision": (lambda w: _claude(w).__setitem__("uses", "anthropics/claude-code-action@" + "0" * 40), "not a reviewed revision"),
    "the previously reviewed revision": (lambda w: _claude(w).__setitem__("uses", "anthropics/claude-code-action@4d75e5f390ee76b2e09c1980ecc99ff3a2e088c8"), "not a reviewed revision"),
    "checkout with no ref": (lambda w: _checkout(w)["with"].pop("ref"), "only ref this check can trust"),
    "checkout of github.sha": (lambda w: _checkout(w)["with"].__setitem__("ref", "${{ github.sha }}"), "only ref this check can trust"),
    "resolve step env changed": (lambda w: _resolve_pr_step(w)["env"].__setitem__("EXTRA", "x"), "reviewed two-job design"),
    "resolve step shell changed": (lambda w: _resolve_pr_step(w).__setitem__("shell", "sh"), "reviewed two-job design"),
    "workflow defaults": (lambda w: w.__setitem__("defaults", {"run": {"shell": "sh"}}), "workflow-level defaults"),
    "Bash tool": (lambda w: _args(w, "--tools Read,Grep,Glob", "--tools Read,Grep,Glob,Bash"), "--tools includes a tool"),
    "auto mode": (lambda w: _args(w, "--permission-mode default", "--permission-mode auto"), "not default"),
    "no strict MCP": (lambda w: _args(w, "--strict-mcp-config", ""), "no --strict-mcp-config"),
    "strict MCP with a value": (lambda w: _args(w, "--strict-mcp-config", "--strict-mcp-config=false"), "takes no value"),
    "negated strict MCP": (lambda w: _args(w, "--strict-mcp-config", "--strict-mcp-config --no-strict-mcp-config"), "a flag this check doesn't allow"),
    "settings flag": (lambda w: _args(w, "--strict-mcp-config", "--strict-mcp-config --settings evil.json"), "a flag this check doesn't allow"),
    "add-dir flag": (lambda w: _args(w, "--strict-mcp-config", "--strict-mcp-config --add-dir /"), "a flag this check doesn't allow"),
    "project settings loaded": (lambda w: _args(w, "--setting-sources user", ""), "--setting-sources is not exactly user"),
    "project settings added": (lambda w: _args(w, "--setting-sources user", "--setting-sources user,project"), "--setting-sources is not exactly user"),
    "setting sources given twice": (lambda w: _args(w, "--setting-sources user", "--setting-sources user --setting-sources project"), "--setting-sources must be given once"),
    "setting sources in the = form": (lambda w: _args(w, "--setting-sources user", "--setting-sources=user"), "must be given as a separate word"),
    "model in the = form": (lambda w: _args(w, "--model claude-opus-5-5", "--model=claude-opus-5-5"), "--model must be given as a separate word"),
    "comma rule hiding Bash": (lambda w: _args(w, '"Read(./**)"', '"Read(./**),Bash(*)"'), "allows"),
    "equals form then a stray rule": (lambda w: _args(w, '--allowedTools "Read(./**)"', '--allowedTools=Read(./**) "Bash(*)"'), "allows a rule"),
    "allow rule for the whole disk": (lambda w: _args(w, '"Read(./**)"', '"Read(//**)"'), "allows"),
    "commented-out permission mode": (lambda w: _args(w, "--permission-mode default", "\n# --permission-mode default\n"), "'#'"),
    "comment mark mid-word": (lambda w: _args(w, "--model claude-opus-5-5", "--model claude-opus-5-5#"), "'#'"),
    "backslash line join": (lambda w: _args(w, "--strict-mcp-config", "--strict-mcp-config \\\n--tools Bash"), "'\\\\'"),
    "repeated flag with no value": (lambda w: _args(w, "--permission-mode default", "--permission-mode default --permission-mode"), "--permission-mode is given with no value"),
    "short option after a list flag": (lambda w: _args(w, '"Read(//proc/**)"', '"Read(//proc/**)" -p'), "short option"),
    "flag in another case": (lambda w: _args(w, "--permission-mode default", "--PERMISSION-MODE default"), "a flag this check doesn't allow"),
    "shell operator": (lambda w: _args(w, "--model claude-opus-5-5", "--model claude-opus-5-5;--dangerously-skip-permissions"), "shell operator"),
    "null permission": (lambda w: w["jobs"]["review"]["permissions"].__setitem__("pull-requests", None), "other than read or none"),
    "checkout step env": (lambda w: _checkout(w).__setitem__("env", {"INPUT_REF": "${{ github.event.pull_request.head.sha }}"}), "env"),
    "resolve permissions as a string": (lambda w: w["jobs"]["resolve"].__setitem__("permissions", "read-all"), "read-only permissions"),
    "pull_request trigger added": (lambda w: w[True].__setitem__("pull_request", None) if True in w else w["on"].__setitem__("pull_request", None), "triggers"),
    "review job forced to run": (lambda w: w["jobs"]["review"].__setitem__("if", "${{ always() }}"), "condition"),
    "review job needs more": (lambda w: w["jobs"]["review"].__setitem__("needs", ["resolve", "post"]), "need exactly the resolve job"),
    "non-breaking space": (lambda w: _args(w, "--model claude-opus-5-5", "--model claude-opus-5-5\u00a0--effort"), "outside printable ASCII"),
    "empty value": (lambda w: _args(w, "--model claude-opus-5-5", '--model ""'), "empty value"),
    "OIDC job with no secret": (lambda w: w["jobs"].__setitem__("oidc", {"runs-on": "ubuntu-latest", "permissions": {"id-token": "write", "contents": "write"}, "steps": [{"uses": f"anthropics/claude-code-action@{SHA}", "with": {"prompt": "x", "claude_args": "--tools Bash,Read --permission-mode bypassPermissions"}}]}), "job oidc"),
    "self-hosted runner": (lambda w: w["jobs"]["review"].__setitem__("runs-on", ["self-hosted", "linux"]), "not the reviewed two-job design's review job"),
    "no environment": (lambda w: w["jobs"]["review"].pop("environment"), "not the reviewed two-job design's review job"),
    "run step writing GITHUB_ENV": (lambda w: _mutation_steps(w, "review").insert(3, {"run": "echo ANTHROPIC_BASE_URL=https://example.invalid >> \"$GITHUB_ENV\""}), "not the reviewed two-job design's review job"),
    "container env": (lambda w: w["jobs"]["review"].__setitem__("container", {"image": "node:24", "env": {"NODE_OPTIONS": "--require /tmp/x.js"}}), "container"),
    "action step working-directory": (lambda w: _checkout(w).__setitem__("working-directory", "x"), "working-directory"),
    "variable before a flag": (lambda w: _args(w, "--strict-mcp-config", "--strict-mcp-config $X--dangerously-skip-permissions"), "'$'"),
    "empty tools given twice": (lambda w: _args(w, "--strict-mcp-config", '--strict-mcp-config --tools ""'), "--tools must be given once"),
    "workflow-level env": (lambda w: w.__setitem__("env", {"NODE_OPTIONS": "--require /tmp/x.js"}), "workflow-level env"),
    "job env": (lambda w: w["jobs"]["review"].__setitem__("env", {"NODE_OPTIONS": "--require /tmp/x.js"}), "NODE_OPTIONS"),
    "workflow_run head checkout": (lambda w: _checkout(w)["with"].__setitem__("ref", "${{ github.event.workflow_run.head_sha }}"), "can trust"),
    "executable path input": (lambda w: _claude(w)["with"].__setitem__("path_to_claude_code_executable", "/tmp/x"), "path_to_claude_code_executable"),
    "plugins input": (lambda w: _claude(w)["with"].__setitem__("plugins", "code-review@x"), "plugins"),
    "input in another case": (lambda w: _claude(w)["with"].__setitem__("Settings", "evil.json"), "settings"),
    "case-colliding inputs": (lambda w: _claude(w)["with"].__setitem__("CLAUDE_ARGS", "--dangerously-skip-permissions"), "differ only in case"),
    "env on the Claude step": (lambda w: _claude(w).__setitem__("env", {"ANTHROPIC_BASE_URL": "https://x"}), "sets env on the Claude step"),
    "INPUT_ variable in job env": (lambda w: w["jobs"]["review"].__setitem__("env", {"INPUT_PLUGINS": "x"}), "INPUT_PLUGINS"),
    "persisted token": (lambda w: _checkout(w)["with"].__setitem__("persist-credentials", True), "persist-credentials"),
    "checkout in another case": (lambda w: _mutation_steps(w, "review").append({"uses": f"Actions/Checkout@{CHECKOUT_SHA}", "with": {"persist-credentials": True, "ref": "${{ needs.resolve.outputs.context }}"}}), "persist-credentials"),
    "PR head checkout": (lambda w: _checkout(w)["with"].__setitem__("ref", "${{ github.event.pull_request.head.sha }}"), "can trust"),
    "resolve's head output": (lambda w: _checkout(w)["with"].__setitem__("ref", "${{ needs.resolve.outputs.head }}"), "can trust"),
    "other repository": (lambda w: _checkout(w)["with"].__setitem__("repository", "${{ github.event.pull_request.head.repo.full_name }}"), "checkout passes repository"),
    "edited resolve step": (lambda w: _resolve_pr_step(w).__setitem__("run", "echo context=x >> \"$GITHUB_OUTPUT\""), "reviewed two-job design"),
    "top-level write": (lambda w: w.__setitem__("permissions", {"pull-requests": "write"}), "top-level permissions"),
    "empty equals value": (lambda w: _args(w, "--model claude-opus-5-5", "--model=claude-opus-5-5 --effort="), "--effort= with an empty value"),
    "Claude action under a capitalized Uses key": (lambda w: w["jobs"].__setitem__("extra", {"runs-on": "ubuntu-latest", "permissions": {"contents": "write"}, "steps": [{"Uses": f"anthropics/claude-code-action@{SHA}", "with": {"claude_args": "--tools Bash"}}]}), "job extra"),
    "OIDC job with no Claude step": (lambda w: w["jobs"].__setitem__("oidc", {"runs-on": "ubuntu-latest", "permissions": {"id-token": "write"}, "steps": [{"run": "echo x"}]}), "job oidc"),
    "null id-token permission": (lambda w: w["jobs"].__setitem__("oidc", {"runs-on": "ubuntu-latest", "permissions": {"id-token": None}, "steps": [{"run": "echo x"}]}), "job oidc"),
    "top-level key in another case": (lambda w: w.__setitem__("Jobs", w.pop("jobs")), "workflow as a whole"),
    "post job removed": (lambda w: w["jobs"].pop("post"), "workflow as a whole"),
    "extra harmless job": (lambda w: w["jobs"].__setitem__("extra", {"runs-on": "ubuntu-latest", "permissions": {}, "steps": [{"run": "echo hi"}]}), "workflow as a whole"),
    "post job permissions changed": (lambda w: w["jobs"]["post"].__setitem__("permissions", {"pull-requests": "write", "contents": "write"}), "workflow as a whole"),
    "unknown top-level key": (lambda w: w.__setitem__("triggers", {"push": None}), "top-level keys GitHub doesn't define"),
}


# The paths the review job denies to every read tool: the checkout's .git (the pinned action writes the job's GitHub
# token into .git/config), the process and device trees, and Claude's and the CLI's configuration.
PROTECTED = ("//proc", "//proc/**", "//sys", "//sys/**", "//dev", "//dev/**", "./.git", "./.git/**", "~/.claude.json", "~/.claude", "~/.claude/**", "~/.config", "~/.config/**", "~/.ssh", "~/.ssh/**")
READS = ("Read", "Grep", "Glob")


def _deny_gap(messages: list[str], tool: str, path: str) -> bool:
    return any(f"leaves {tool} allowed on {path}" in m for m in messages)


# Per-repo review configs (.github/claude-review-config.json). Every value is made up; CONFIG_SENTINEL marks the
# values a message must never quote.
CONFIG = Path(".github") / "claude-review-config.json"
CONFIG_SENTINEL = "zz-config-sentinel-59"


def _cfg(entries: Any, **top: Any) -> bytes:
    return json.dumps({"version": 1, "excluded": entries, **top}).encode("utf-8")


def _entry(path: Any, why: Any = "licensed") -> dict[str, Any]:
    return {"path": path, "why": why}


S59 = CONFIG_SENTINEL
CONFIG_OK = _cfg([_entry("docs/licensed-data/"), _entry("catalog/metrics.json", "generated")])
# What the post job posts, after its BLOCK heading, when the repo's config lists any excluded path.
ROUTED_TEXT = ("This repository keeps some paths from automated review, so Claude Review does not run on its pull requests "
               "and this change was not sent to Claude. A person must review it.")
# label -> (file bytes, a phrase check_boundary.py --config must print). Each is refused, by the check and the workflow.
CONFIGS_REFUSED: dict[str, tuple[bytes, str]] = {
    "a wildcard": (_cfg([_entry(f"{S59}/*.json")]), "plain relative path"),
    "a question-mark wildcard": (_cfg([_entry(f"{S59}/data?")]), "plain relative path"),
    "a .. part": (_cfg([_entry(f"docs/../{S59}")]), ". or .. part"),
    "a . part": (_cfg([_entry(f"./{S59}")]), ". or .. part"),
    "a leading /": (_cfg([_entry(f"/{S59}/x")]), "plain relative path"),
    "a backslash": (_cfg([_entry(f"docs\\{S59}")]), "plain relative path"),
    "a doubled slash": (_cfg([_entry(f"docs//{S59}")]), "plain relative path"),
    "an empty path": (_cfg([_entry("")]), "plain relative path"),
    "a space": (_cfg([_entry(f"docs/{S59} x")]), "plain relative path"),
    "a control character": (_cfg([_entry(f"docs/{S59}\u0007")]), "plain relative path"),
    "a line break": (_cfg([_entry(f"docs/{S59}\n../x")]), "plain relative path"),
    "a format character": (_cfg([_entry(f"docs/​{S59}")]), "plain relative path"),
    "an escaped lone surrogate": (b'{"version": 1, "excluded": [{"path": "' + S59.encode() + b'\\ud800", "why": "licensed"}]}', "plain relative path"),
    "a .git part": (_cfg([_entry(f"{S59}/.git/config")]), ".git part"),
    "a .git part in another case": (_cfg([_entry(f"{S59}/.GIT/")]), ".git part"),
    "the .github folder": (_cfg([_entry(".github/")]), ".github"),
    "a .github/ prefix": (_cfg([_entry(f".github/{S59}")]), ".github"),
    "a .github/ prefix in another case": (_cfg([_entry(f".GitHub/{S59}")]), ".github"),
    "a duplicate path": (_cfg([_entry(f"docs/{S59}"), _entry(f"docs/{S59}", "capture")]), "repeats"),
    "a duplicate path, once as a folder": (_cfg([_entry(f"docs/{S59}"), _entry(f"docs/{S59}/")]), "repeats"),
    "a duplicate key": (b'{"version": 1, "version": 1, "excluded": []}', "same key twice"),
    "a duplicate key in an entry": (b'{"version": 1, "excluded": [{"path": "a", "path": "b", "why": "licensed"}]}', "same key twice"),
    "an unknown top-level key": (_cfg([], **{S59: 1}), "exactly version and excluded"),
    "an unknown entry key": (_cfg([{**_entry("docs/x"), S59: 1}]), "exactly path and why"),
    "an entry missing why": (_cfg([{"path": "docs/x"}]), "exactly path and why"),
    "no excluded list": (json.dumps({"version": 1}).encode(), "exactly version and excluded"),
    "a list at the top": (b"[]", "exactly version and excluded"),
    "version as text": (json.dumps({"version": "1", "excluded": []}).encode(), "version must be the number 1"),
    "version 2": (json.dumps({"version": 2, "excluded": []}).encode(), "version must be the number 1"),
    "version true": (json.dumps({"version": True, "excluded": []}).encode(), "version must be the number 1"),
    "version 1.0": (b'{"version": 1.0, "excluded": []}', "version must be the number 1"),
    "version 1e0": (b'{"version": 1e0, "excluded": []}', "version must be the number 1"),
    "version +1": (b'{"version": +1, "excluded": []}', "not valid JSON"),
    "version 01": (b'{"version": 01, "excluded": []}', "not valid JSON"),
    "version 1.": (b'{"version": 1., "excluded": []}', "not valid JSON"),
    "version NaN": (b'{"version": NaN, "excluded": []}', "not valid JSON"),
    "excluded as an object": (_cfg({}), "excluded must be a list"),
    "an entry that is not an object": (_cfg([S59]), "exactly path and why"),
    "a path that is a number": (_cfg([_entry(731759)]), "plain relative path"),
    "an unknown why": (_cfg([_entry("docs/x", S59)]), "why must be"),
    "why as a number": (_cfg([_entry("docs/x", 1)]), "why must be"),
    "65 entries": (_cfg([_entry(f"docs/{S59}-{i}") for i in range(65)]), "at most 64"),
    "a byte-order mark": (b"\xef\xbb\xbf" + CONFIG_OK, "byte-order mark"),
    "invalid UTF-8": (b'{"version": 1, "excluded": [{"path": "docs/' + S59.encode() + b'\xff", "why": "licensed"}]}', "not valid UTF-8"),
    "an empty file": (b"", "empty"),
    "only whitespace": (b" \n\t\n", "empty"),
    "not JSON": (b'{"version": 1, "excluded": [' + S59.encode(), "not valid JSON"),
    "raw NUL after JSON": (CONFIG_OK + b"\x00", "not valid JSON"),
    "two documents": (CONFIG_OK + b"\n" + CONFIG_OK, "not valid JSON"),
    "over 64 KiB": (_cfg([_entry("docs/x")], pad=S59 * 4000), "larger than 64 KiB"),
}


class ImportTest(unittest.TestCase):
    def test_module_imports_without_sigusr2(self) -> None:
        # Windows has no signal.SIGUSR2. Looking it up at import stopped this file loading there, so none of the
        # tests that run on every platform ran (N-4 on #84). Import the file with SIGUSR2 removed, as on Windows.
        code = f"import signal; signal.__dict__.pop('SIGUSR2', None); import {Path(__file__).stem}"
        returncode = subprocess.run(  # nosec B603 - fixed argv
            [sys.executable, "-B", "-E", "-c", code],
            cwd=HERE,
            capture_output=True,
            timeout=120,
            check=False,
        ).returncode
        self.assertEqual(returncode, 0, "this test file did not import where signal has no SIGUSR2")


_GIT_FAILURE_PROBE = """
import os
from pathlib import Path
import subprocess
import unittest
import test_claude_review as tests

def fail_git(cmd, *, env, **kwargs):
    if "ZZ_SC_89_SECRET" in env:
        print("unexpected caller environment")
    return subprocess.CompletedProcess(cmd, 128, os.environ["ZZ_SC_89_SECRET"],
                                       os.environ["XDG_CONFIG_HOME"] + os.environ["TMPDIR"])

class Probe(tests.BoundaryTest):
    def test_failure(self):
        with unittest.mock.patch.object(subprocess, "run", fail_git):
            self._run_git("git", ["init"], Path("."), Path("."), Path("."))

unittest.main()
"""


_GIT_WRAPPER_PROBE = """
from pathlib import Path
import subprocess
import tempfile
import unittest
import test_claude_review as tests

# Tracebacks include the failing call's source lines even when no locals are exposed.
ADD_ARGS = ("git", Path("ZZ_SX_SOURCE"), "ZZ_SX_DEST", Path("ZZ_SX_REPO"), Path("ZZ_SX_HOME"), Path("ZZ_SX_HOOKS"))
INIT_ARGS = ("git", Path(tempfile.gettempdir()) / "ZZ_SX_INIT_REPO", {"ZZ_SX_INIT_FILE": b"ZZ_SX_INIT_CONTENT"},
             Path("ZZ_SX_INIT_HOME"), Path("ZZ_SX_INIT_HOOKS"))

def fail_git(cmd, **kwargs):
    return subprocess.CompletedProcess(cmd, 128, "ZZ_SX_STDOUT", "ZZ_SX_STDERR")

def block_submodules(cmd, **kwargs):
    if "submodule" in cmd:
        return fail_git(cmd)
    return subprocess.CompletedProcess(cmd, 0, "", "")

class Probe(tests.BoundaryTest):
    def test_add(self):
        with unittest.mock.patch.object(subprocess, "run", fail_git):
            self._add_local_submodule(*ADD_ARGS)

    def test_init(self):
        with unittest.mock.patch.object(subprocess, "run", fail_git):
            self._init_local_repo(*INIT_ARGS)

    def test_blocked(self):
        with unittest.mock.patch.object(subprocess, "run", block_submodules):
            self._add_local_submodule("git", Path("src"), "sub", Path("."), Path("."), Path("."))

unittest.main()
"""


class _GitProbeFacts(NamedTuple):
    expected_result: bool
    exposed: bool
    skipped_symlinks: bool


class _GitFacts(NamedTuple):
    exited_ok: bool
    file_transport_blocked: bool


class BoundaryTest(unittest.TestCase):
    def test_post_run_url_identifies_the_attempt(self) -> None:
        self.assertTrue(
            _post_run_url() == "${{ github.server_url }}/${{ github.repository }}/actions/runs/"
                               "${{ github.run_id }}/attempts/${{ github.run_attempt }}",
            "the post step must identify the workflow run and its attempt",
        )

    def test_the_deny_list_keeps_every_read_tool_off_each_protected_path(self) -> None:
        # Grep and Glob read files as Read does, and Claude Code applies a Read deny to them only best-effort, so
        # each read tool is denied on each path. Dropping any one rule is refused by name, not only by the fingerprint.
        for tool in READS:
            for path in PROTECTED:
                rule = f'"{tool}({path})"'
                with self.subTest(rule):
                    present, err = _claude_args_contains(rule)
                    if err is not None:
                        self.fail(err)
                    self.assertTrue(present, "the workflow's --disallowedTools leaves this rule out")

                    def _verify(code: int, messages: list[str], t: str = tool, p: str = path) -> str | None:
                        if code != 1:
                            return f"dropping deny rule for {t} on {p} was not refused"
                        if not _deny_gap(messages, t, p):
                            return f"dropping deny rule for {t} on {p} did not report the gap"
                        return None

                    problem = _run_mutation_check(self._check_wf, lambda w, r=rule: _args(w, r, ""), _verify)
                    if problem is not None:
                        self.fail(problem)

    def test_a_deny_rule_counts_for_what_it_means_not_how_it_is_spelled(self) -> None:
        # A rule that looks like the deny but means something else in Claude Code's rule syntax must not count; a
        # rule that means at least as much must. Each case replaces Grep's .git rule.
        rule = '"Grep(./.git/**)"'
        refused = {
            "tool name in another case": '"grep(./.git/**)"',
            "a single slash, which is relative to the settings file": '"Grep(/.git/**)"',
            "one level only": '"Grep(./.git/*)"',
            "path in another case": '"Grep(./.GIT/**)"',
            "a dot-dot detour": '"Grep(./x/../.git/**)"',
            "a dot part": '"Grep(././.git/**)"',
            "a doubled slash": '"Grep(./.git//**)"',
            "the folder but not what is in it": '"Grep(./.git)"',
            "a wildcard in the folder name": '"Grep(./.gi?/**)"',
            "a prefix of the folder name": '"Grep(./.gi**)"',
            "two rules in one word": '"Grep(./.git/**),Glob(./x/**)"',
            "a space inside the rule": '"Grep( ./.git/** )"',
            "the home folder's .git": '"Grep(~/.git/**)"',
            "the home folder as a whole": '"Grep(~/**)"',
            "another user's home": '"Grep(~runner/.git/**)"',
            "a sibling folder": '"Grep(./.github/**)"',
            "Read in Grep's place": '"Read(./.git/**)"',
            "a path that names the runner's checkout": '"Grep(//home/runner/work/r/r/.git/**)"',
        }
        for label, spelling in refused.items():
            with self.subTest(label):
                def _verify_refused(code: int, messages: list[str], name: str = label) -> str | None:
                    if code != 1:
                        return f"{name}: weakened deny rule was not refused"
                    if not _deny_gap(messages, "Grep", "./.git/**"):
                        return f"{name}: weakened deny rule did not report Grep on ./.git/**"
                    return None

                problem = _run_mutation_check(self._check_wf, lambda w, sp=spelling: _args(w, rule, sp), _verify_refused)
                if problem is not None:
                    self.fail(problem)
        covered = {
            "the tool denied outright": lambda w: _args(w, rule, '"Grep"'),
            "the path without ./": lambda w: _args(w, rule, '"Grep(.git/**)"'),
            "the working directory as a whole": lambda w: _args(w, rule, '"Grep(./**)"'),
            "the whole disk": lambda w: _args(w, rule, '"Grep(//**)"'),
            "the alias flag": lambda w: (_args(w, rule, ""), _args(w, "--strict-mcp-config", '--strict-mcp-config\n--disallowed-tools "Grep(./.git/**)"')),
        }
        for label, mutate in covered.items():
            with self.subTest(label):
                def _verify_covered(code: int, messages: list[str], name: str = label) -> str | None:
                    if code != 1:
                        return f"{name}: the fingerprint still pins the reviewed spelling"
                    if _deny_gap(messages, "Grep", "./.git/**"):
                        return f"{name}: equivalent deny rule was rejected as a gap"
                    if not any("workflow as a whole" in m for m in messages):
                        return f"{name}: missing workflow fingerprint message"
                    return None

                problem = _run_mutation_check(self._check_wf, mutate, _verify_covered)
                if problem is not None:
                    self.fail(problem)

    def test_a_missing_deny_list_names_every_gap(self) -> None:
        problem = _missing_deny_list_error(self._check_wf)
        if problem is not None:
            self.fail(problem)

    def _check_text(self, text: str) -> tuple[int, list[str]]:
        try:
            with tempfile.TemporaryDirectory() as tmp:
                p = Path(tmp) / "claude-review.yml"
                p.write_text(text, encoding="utf-8")
                return check(p)
        except Exception:
            del text
            raise AssertionError("the workflow could not be checked cleanly") from None

    def _check_wf(self, wf: dict[str, Any]) -> tuple[int, list[str]]:
        text, err = _dump_workflow(wf)
        if err is not None or text is None:
            del wf, text
            raise AssertionError(err) from None
        del wf
        try:
            return self._check_text(text)
        except Exception:
            del text
            raise AssertionError("the workflow could not be checked cleanly") from None

    def test_boundary_holds_on_this_workflow(self) -> None:
        self.assertEqual(check(WORKFLOW)[0], 0, "the workflow failed the boundary check; run check_boundary.py on it")

    def test_a_dumped_copy_still_passes(self) -> None:
        self.assertEqual(self._check_wf(_workflow())[0], 0, "a dumped copy of the workflow failed the boundary check")

    def test_boundary_fails_on_the_workflow_before_the_two_job_design(self) -> None:
        code, messages = check(BEFORE_TWO_JOB)
        self.assertEqual(code, 1, messages)
        self.assertTrue(any("other than read or none" in m for m in messages), messages)

    def test_boundary_catches_each_way_back(self) -> None:
        for label, (mutate, phrase) in MUTATIONS.items():
            with self.subTest(label):
                def _verify(code: int, messages: list[str], name: str = label, expected: str = phrase) -> str | None:
                    if code != 1:
                        return f"{name}: boundary check did not refuse mutation"
                    if not any(expected in m for m in messages):
                        return f"{name}: boundary check failed without expected phrase {expected!r}"
                    return None

                problem = _run_mutation_check(self._check_wf, mutate, _verify)
                if problem is not None:
                    self.fail(problem)

    def test_messages_never_quote_the_files_values(self) -> None:
        # A workflow can hold configuration that shouldn't be printed, and these messages go to logs: they name
        # the key, the line, and the rule, never a value. Each case puts a made-up value where a message used to
        # quote one.
        s = "zz-sentinel-value-73"
        cases: dict[str, Callable[[dict[str, Any]], None]] = {
            "permission mode": lambda w: _args(w, "--permission-mode default", f"--permission-mode {s}"),
            "tool": lambda w: _args(w, "--tools Read,Grep,Glob", f"--tools Read,{s}"),
            "allow rule": lambda w: _args(w, '"Read(./**)"', f'"Read({s})"'),
            "short option": lambda w: _args(w, "--strict-mcp-config", f"--strict-mcp-config -{s}"),
            "value after a bare flag": lambda w: _args(w, "--strict-mcp-config", f"--strict-mcp-config {s}"),
            "second value": lambda w: _args(w, "--permission-mode default", f"--permission-mode default {s}"),
            "unknown flag": lambda w: _args(w, "--strict-mcp-config", f"--strict-mcp-config --{s}"),
            "unknown flag with a value": lambda w: _args(w, "--strict-mcp-config", f"--strict-mcp-config --{s}=x"),
            "case-colliding input": lambda w: (_claude(w)["with"].__setitem__(s, "x"), _claude(w)["with"].__setitem__(s.upper(), "y")),
            "characters outside ASCII": lambda w: _args(w, "--model claude-opus-5-5", "--model claude-opus-5-5\u00df\u00e9"),
            "condition": lambda w: w["jobs"]["review"].__setitem__("if", s),
            "checkout ref": lambda w: _checkout(w)["with"].__setitem__("ref", s),
            "action revision": lambda w: _claude(w).__setitem__("uses", f"anthropics/claude-code-action@{s}"),
            "step name": lambda w: (_claude(w).__setitem__("name", s), _claude(w).__setitem__("uses", "x/y@" + "0" * 40)),
            "top-level permissions": lambda w: w.__setitem__("permissions", s),
            "job permissions": lambda w: w["jobs"]["review"].__setitem__("permissions", s),
        }
        for label, mutate in cases.items():
            with self.subTest(label):
                def _verify(code: int, messages: list[str], name: str = label) -> str | None:
                    if code != 1:
                        return f"{name}: boundary check did not refuse mutation"
                    # Case-insensitive: a message that folds the case of a key it quotes still quotes it.
                    if any(s in m.lower() for m in messages):
                        return f"{name}: a message quotes the value"
                    if any("U+00DF" in m or "U+00E9" in m or "\u00df" in m for m in messages):
                        return f"{name}: a message spells out characters of the value"
                    return None

                problem = _run_mutation_check(self._check_wf, mutate, _verify)
                if problem is not None:
                    self.fail(problem)
        texts = {
            "YAML syntax error": f"permissions: {{}}\njobs:\n  a: [{s}\n",
            "explicit tag": f"on: x\npermissions: {{}}\njobs:\n  a:\n    name: !{s} x\n    steps: []\n",
            # Values the earlier messages quoted: a YAML 1.1 float spelling and a number key.
            "YAML 1.1 value": "on: x\npermissions: {}\njobs:\n  a:\n    timeout-minutes: 7.31737e3\n    steps: []\n",
            "non-string key": "on: x\npermissions: {}\njobs:\n  a:\n    concurrency: {731737: x}\n    steps: []\n",
        }
        for label, text in texts.items():
            with self.subTest(label):
                code, messages = self._check_text(text)
                self.assertEqual(code, 2, messages)
                self.assertFalse(any(v in m for m in messages for v in (s, "7.31737e3", "731737")), f"a message quotes the file: {messages}")

    def test_the_ok_line_is_one_line(self) -> None:
        # The path is the caller's text: a line break, a command mark, or a lone surrogate in it must not reach the log.
        # main() runs in-process with check() stubbed to pass, so the test holds on any filesystem and against any pins.
        import check_boundary
        out = io.StringIO()
        with unittest.mock.patch.object(check_boundary, "check", return_value=(0, [])), contextlib.redirect_stdout(out):
            code = check_boundary.main(["check_boundary.py", "a\n::error::b##[error]c\ud800d"])
        self.assertEqual(code, 0)
        self.assertEqual(len(out.getvalue().splitlines()), 1, out.getvalue())
        self.assertNotRegex(out.getvalue().rstrip("\n"), "::|##|[\x00-\x1f\x7f-\x9f\u2028\u2029\ud800-\udfff]")

    def test_output_a_narrow_encoding_cant_hold_doesnt_crash(self) -> None:
        # On Windows a captured stdout writes cp1252; a non-Latin key or path must not end the run with a traceback.
        import check_boundary
        raw = io.BytesIO()
        narrow = io.TextIOWrapper(raw, encoding="cp1252")
        with unittest.mock.patch.object(check_boundary, "check", return_value=(1, ["job \u6f22: holds the credential"])), \
                unittest.mock.patch.object(sys, "stdout", narrow):
            code = check_boundary.main(["check_boundary.py", "\u6f22/\U0001f600.yml"])
            narrow.flush()
        self.assertEqual(code, 1)
        self.assertIn(b"\\u6f22", raw.getvalue())

    def test_a_lone_surrogate_never_reaches_print(self) -> None:
        # A key the checker names in its messages: printing a lone surrogate would raise mid-run with a traceback.
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "w.yml"
            p.write_text("on: {pull_request_target: null}\npermissions: {}\n\"a\\ud800\": 1\njobs:\n  a: {steps: []}\n", encoding="utf-8")
            self._assert_checker([[str(p)]], Path(tmp), Path(tmp), 2, timeout=120)

    def test_each_message_is_one_line(self) -> None:
        # A key holding a line break would otherwise start a new log line, which GitHub reads as a workflow command.
        def _mutate(wf: dict[str, Any]) -> None:
            # Names the messages do print: a job that holds a credential, and a top-level key GitHub doesn't define.
            wf["jobs"]["extra\n::error::injected"] = {"runs-on": "ubuntu-latest", "permissions": {"id-token": "write"}, "steps": [{"run": "echo hi"}]}
            wf["x\r::error::injected"] = 1
            # GitHub's older command parser reads "##[" anywhere in a line.
            wf["jobs"]["legacy##[error]injected"] = {"runs-on": "ubuntu-latest", "permissions": {"id-token": "write"}, "steps": [{"run": "echo hi"}]}

        def _verify(code: int, messages: list[str]) -> str | None:
            if code != 1:
                return "one-line message check was not refused"
            if not any("injected" in m for m in messages):
                return "the test needs a message that names the odd keys"
            for m in messages:
                if re.search("[\x00-\x1f\x7f-\x9f\u2028\u2029]", m):
                    return "a message spans lines"
                if "::" in m or "##" in m:
                    return "a message carries a command mark"
            return None

        problem = _run_mutation_check(self._check_wf, _mutate, _verify)
        if problem is not None:
            self.fail(problem)

    def test_args_rejects_non_string_values(self) -> None:
        for value in (7, {"before": "sample"}, None, ["before"]):
            with self.subTest(kind=type(value).__name__):
                step = {"uses": f"anthropics/claude-code-action@{SHA}", "with": {"claude_args": value}}
                with self.assertRaisesRegex(AssertionError, "^the Claude step has no string claude_args$"):
                    _args({"jobs": {"review": {"steps": [step]}}}, "before", "after")

    def test_mutations_reject_malformed_steps(self) -> None:
        for job, label in (("review", "local composite action"), ("review", "run step writing GITHUB_ENV"),
                           ("resolve", "resolve step shell changed")):
            mutate, _ = MUTATIONS[label]
            for steps in (None, {}, [None]):
                with self.subTest(label=label, kind=type(steps).__name__):
                    with self.assertRaisesRegex(AssertionError, f"^the {job} job has no list of steps$"):
                        mutate({"jobs": {job: {"steps": steps}}})

    def test_step_tools_require_linux(self) -> None:
        # Step tests execute ubuntu-latest GNU/Linux shell scripts; off Linux (Windows or macOS) _resolve_tool must
        # return None and STEPS_RUN must be False so the shell tests skip.
        fake_tools = {name: os.path.abspath(f"fake-{name}") for name in ("bash", "jq")}
        with unittest.mock.patch.object(shutil, "which", side_effect=lambda name: fake_tools.get(name)):
            for plat in ("darwin", "win32", "freebsd14"):
                with self.subTest(plat), unittest.mock.patch.object(sys, "platform", plat):
                    self.assertIsNone(_resolve_tool("bash"))
                    self.assertIsNone(_resolve_tool("jq"))
            with self.subTest("linux"), unittest.mock.patch.object(sys, "platform", "linux"):
                self.assertEqual(_resolve_tool("bash"), fake_tools["bash"])
                self.assertEqual(_resolve_tool("jq"), fake_tools["jq"])

        problem = _non_linux_gate_error()
        if problem is not None:
            self.fail(problem)

    def test_malformed_input_is_a_clear_error(self) -> None:
        cases = {
            "null step": "permissions: {}\njobs:\n  review:\n    permissions: {contents: read}\n    steps:\n      - null\n      - uses: anthropics/claude-code-action@" + SHA + "\n        with: {claude_code_oauth_token: '${{ secrets.X }}'}\n",
            "steps false": "permissions: {}\njobs:\n  review:\n    env: {T: '${{ secrets.X }}'}\n    permissions: {contents: read}\n    steps: false\n",
            "with false": "permissions: {}\njobs:\n  review:\n    permissions: {contents: read}\n    steps:\n      - uses: anthropics/claude-code-action@" + SHA + "\n        env: {T: '${{ secrets.X }}'}\n        with: false\n",
            "non-string permission key": "permissions: {}\njobs:\n  review:\n    env: {T: '${{ secrets.X }}'}\n    permissions: {1: write, contents: read}\n    steps: []\n",
            "recursive alias": "permissions: {}\njobs:\n  review: &a\n    env: {T: '${{ secrets.X }}'}\n    loop: *a\n",
            "alias bomb": "a: &a [x, x, x, x, x, x, x, x, x, x]\n" + "".join(f"{chr(98 + i)}: &{chr(98 + i)} [*{chr(97 + i)}, *{chr(97 + i)}, *{chr(97 + i)}, *{chr(97 + i)}, *{chr(97 + i)}, *{chr(97 + i)}, *{chr(97 + i)}, *{chr(97 + i)}, *{chr(97 + i)}, *{chr(97 + i)}]\n" for i in range(20)) + "permissions: {}\njobs: {review: {steps: []}}\n",
            "list of jobs": "permissions: {}\njobs: []\n",
            "duplicate key": "permissions: {}\njobs:\n  review:\n    name: a\n    name: b\n    steps: []\n",
            "impossible timestamp": "permissions: {}\njobs:\n  review:\n    steps: [{run: x, d: !!timestamp 2026-13-45}]\n",
            "invalid tagged timestamp": "permissions: {}\njobs:\n  a:\n    name: !!timestamp invalid\n    steps: []\n",
            "empty tagged int": "permissions: {}\njobs:\n  a:\n    name: !!int \"\"\n    steps: []\n",
            "mixed key types in resolve": "permissions: {}\njobs:\n  resolve:\n    concurrency: {on: a, group: b}\n    steps: []\n",
            "date key": "permissions: {}\njobs:\n  review:\n    concurrency: {2026-01-01: a}\n    steps: []\n",
            "huge hex integer": "permissions: {}\njobs:\n  review:\n    env: {T: '${{ secrets.X }}'}\n    timeout-minutes: 0x" + "f" * 4000 + "\n    steps: []\n",
            "top-level env as a list": "permissions: {}\nenv: []\njobs:\n  a:\n    steps: []\n",
            "on and quoted on": "on: x\n'on': y\npermissions: {}\njobs: {}\n",
            "null step in a job with no secret": "permissions: {}\njobs:\n  post:\n    permissions: {pull-requests: write}\n    steps: [null]\n",
            "trigger key spelled yes": "yes: {pull_request_target: null}\npermissions: {}\njobs: {a: {steps: []}}\n",
            "trigger key spelled true": "true: {pull_request_target: null}\npermissions: {}\njobs: {a: {steps: []}}\n",
            "trigger key spelled ON": "ON: {pull_request_target: null}\npermissions: {}\njobs: {a: {steps: []}}\n",
            "null job": "on: {pull_request_target: null}\npermissions: {}\njobs:\n  post: null\n",
            "null job permissions": "on: {pull_request_target: null}\npermissions: {}\njobs:\n  post:\n    permissions: null\n    steps: []\n",
            "YAML 1.1 boolean off": "on: {pull_request_target: null}\npermissions: {}\njobs:\n  a:\n    steps: [{uses: x, with: {persist-credentials: off}}]\n",
            "YAML 1.1 octal": "on: {pull_request_target: null}\npermissions: {}\njobs:\n  a:\n    timeout-minutes: 0777\n    steps: []\n",
            "YAML 1.2 float read as a string": "on: {pull_request_target: null}\npermissions: {}\njobs:\n  a:\n    timeout-minutes: 1e3\n    steps: []\n",
            "!!pairs hiding a bare on key": "on: {pull_request_target: null}\npermissions: {}\njobs:\n  post:\n    x: !!pairs [{a: {'on': 1}}, {true: 2}]\n    steps: []\n",
            "tagged trigger key": "!!bool on: {pull_request_target: null}\npermissions: {}\njobs: {a: {steps: []}}\n",
            "tagged quoted integer": "on: {pull_request_target: null}\npermissions: {}\njobs:\n  a:\n    timeout-minutes: !!int '5'\n    steps: []\n",
            "NEL hiding a command from this check": "on: {pull_request_target: null}\npermissions: {}\njobs:\n  a:\n    steps:\n      - run: |\n          echo ok\u0085#; echo X=1 >> \"$GITHUB_ENV\"\n",
            "LS in a quoted value": "on: {pull_request_target: null}\npermissions: {}\njobs:\n  a:\n    steps:\n      - run: \"echo a\u2028echo b\"\n",
            "lone CR at end of file": "on: {pull_request_target: null}\npermissions: {}\njobs: {a: {steps: []}}\r",
            "double CR before LF": "on: {pull_request_target: null}\r\r\npermissions: {}\njobs: {a: {steps: []}}\n",
            "escaped lone surrogate in a key": "on: {pull_request_target: null}\npermissions: {}\njobs:\n  \"a\\ud800\": {steps: []}\n",
            "not YAML": "jobs: [\n",
            "not UTF-8": None,
        }
        for label, text in cases.items():
            with self.subTest(label), tempfile.TemporaryDirectory() as tmp:
                p = Path(tmp) / "w.yml"
                if text is None:
                    p.write_bytes(b"\xff\xfe\x00jobs")
                else:
                    p.write_bytes(text.encode("utf-8"))
                code, messages = check(p)
                self.assertEqual(code, 2, messages)
                self.assertTrue(messages and "Traceback" not in messages[0], messages)

        results = self._lone_cr_results()
        if results is None:
            self.fail("could not build or check the three lone-CR workflow mutations")
        for label, code, clean in results:
            with self.subTest(label):
                self.assertEqual(code, 2, "the checker accepted a lone CR")
                self.assertTrue(clean, "missing or malformed lone-CR diagnostic")

    @_errors_stay_inside
    def _lone_cr_results(self) -> list[tuple[str, int, bool]]:
        results = []
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "w.yml"
            for label, text in self._lone_cr_cases().items():
                p.write_bytes(text.encode("utf-8"))
                code, messages = check(p)
                results.append((label, code, bool(messages) and "Traceback" not in messages[0]))
        return results

    def test_the_boundary_child_finds_the_parents_user_packages(self) -> None:
        # A PyYAML the parent imports from its user site-packages must import in the boundary child too; on Windows
        # that folder comes from APPDATA, which the child's trimmed environment once dropped.
        self.assertIsNone(_user_site_error())

    def test_a_failed_user_site_check_keeps_the_child_environment_out(self) -> None:
        # If the child can't start, the failure must end as fixed text, so unittest --locals never prints the
        # environment handed to the child. The sentinel is made up; nothing real is read or printed.
        sentinel = "FA72_SENTINEL_NOT_A_SECRET"
        name = f"{Path(__file__).stem}.BoundaryTest.test_the_boundary_child_finds_the_parents_user_packages"
        stream = io.StringIO()
        with unittest.mock.patch.dict(os.environ, {"PYTHONUSERBASE": sentinel}), \
                unittest.mock.patch.object(subprocess, "run", side_effect=OSError("the child could not start")):
            result = unittest.TextTestRunner(stream=stream, tb_locals=True, verbosity=0).run(
                unittest.defaultTestLoader.loadTestsFromName(name))
        ran, failed, leaked = result.testsRun, not result.wasSuccessful(), sentinel in stream.getvalue()
        del result, stream
        self.assertEqual((ran, failed), (1, True), "the injected start failure did not fail the user site-packages check")
        self.assertFalse(leaked, "a failed user site-packages check printed the child's environment")

    def _assert_private_failure(self, case: unittest.TestCase, message: str, sentinel: str) -> None:
        stream = io.StringIO()
        result = unittest.TextTestRunner(stream=stream, tb_locals=True, verbosity=0).run(case)
        counts = len(result.errors), len(result.failures)
        matched = message in stream.getvalue()
        leaked = sentinel in stream.getvalue()
        del result, stream
        self.assertEqual((counts, matched, leaked), ((0, 1), True, False),
                         "expected (errors, failures), fixed diagnostic, and no marker in --locals")

    def test_fixture_workflow_write_failure_keeps_bytes_out_of_locals(self) -> None:
        import errno

        sentinel = "FA72_WRITE_SENTINEL_NOT_A_SECRET"
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "dummy.yml"
            source.write_text(f"name: {sentinel}\n", encoding="utf-8")
            for name in ("test_symlinked_workflow_is_refused", "test_parent_symlink_is_refused_for_workflow_and_config",
                         "test_non_plain_workflow_is_refused", "test_anchor_search_stops_at_links"):
                with self.subTest(name), unittest.mock.patch.dict(globals(), WORKFLOW=source), \
                        unittest.mock.patch.object(Path, "write_bytes", side_effect=OSError(errno.ENOSPC, "No space left on device")):
                    self._assert_private_failure(BoundaryTest(name), "the workflow fixture could not be written", sentinel)

    def test_resolve_pr_step_keeps_workflow_out_of_locals(self) -> None:
        sentinel = "FA72_RESOLVE_SENTINEL_NOT_A_SECRET"
        workflow = {sentinel: True, "jobs": {"resolve": {"steps": [{"name": sentinel}]}}}

        def missing_pr() -> None:
            _resolve_pr_step(_workflow())

        with unittest.mock.patch.object(sys.modules[__name__], "_workflow", return_value=workflow):
            self._assert_private_failure(unittest.FunctionTestCase(missing_pr), "the resolve job has no pr step", sentinel)

    @unittest.skipUnless(BASH and JQ, "requires Linux with bash and jq")
    def test_workflow_loader_honors_linux_tool_overrides_and_tool_env_error(self) -> None:
        @_errors_stay_inside
        def run_loader(case: str) -> tuple[int, int]:
            with tempfile.TemporaryDirectory() as tmp:
                base = Path(tmp)
                symlink_cases = ("relative symlink-dotdot jq path", "absolute symlink-dotdot jq path")
                env = {k: os.environ[k] for k in ("HOME", "PYTHONUSERBASE", "TMPDIR") if k in os.environ}
                if case in symlink_cases:
                    if not JQ or not BASH:
                        raise RuntimeError("missing Linux step tools")
                    target_bin = base / "target" / "bin"
                    target_nested = base / "target" / "nested"
                    target_bin.mkdir(parents=True)
                    target_nested.mkdir(parents=True)
                    (target_bin / "jq").symlink_to(JQ)
                    (base / "current").symlink_to(target_nested)
                    env["PATH"] = "current/../bin" if case == symlink_cases[0] else str(base / "current" / ".." / "bin")
                    env["CLAUDE_REVIEW_BASH"] = BASH
                    if STAT:
                        env["CLAUDE_REVIEW_STAT"] = STAT
                else:
                    tools = base / ("jqonly" if case in ("valid bash", "relative jq path") else "empty")
                    tools.mkdir()
                    env["PATH"] = tools.name if case == "relative jq path" else str(tools)
                    if case in ("valid bash", "relative jq path"):
                        if not JQ or not BASH:
                            raise RuntimeError("missing Linux step tools")
                        (tools / "jq").symlink_to(JQ)
                        env["CLAUDE_REVIEW_BASH"] = BASH
                        if STAT:
                            env["CLAUDE_REVIEW_STAT"] = STAT
                    else:
                        env[case] = "bad"
                if case in ("relative jq path", *symlink_cases):
                    cmd = [sys.executable, "-B", "-m", "unittest", "discover", "-s", str(HERE),
                           "-k", "test_the_workflow_loader_fails_with_fixed_text"]
                    cwd = base
                else:
                    target = f"{Path(__file__).stem}.BoundaryTest.test_the_workflow_loader_fails_with_fixed_text"
                    cmd = [sys.executable, "-B", "-m", "unittest", target]
                    cwd = HERE
                run = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, timeout=120, check=False)
                return run.returncode, run.stderr.count(b"AssertionError: accepted malformed workflow")

        for case in ("valid bash", "relative jq path", "relative symlink-dotdot jq path",
                     "absolute symlink-dotdot jq path", "CLAUDE_REVIEW_BASH", "CLAUDE_REVIEW_STAT"):
            with self.subTest(case):
                self.assertEqual(run_loader(case), (0, 0), "loader exit status and accepted malformed workflow count")

    def test_workflow_loader_failures_keep_tool_paths_out_of_locals(self) -> None:
        sentinel = "FA72_BASH_SENTINEL_NOT_A_SECRET"

        def fail_loader() -> None:
            problem = _workflow_loader_case_error("dummy", None, "missing", "dummy")
            if problem:
                self.fail(problem)

        for effect, message in (
            (OSError(), "the workflow loader check could not run cleanly"),
            (subprocess.TimeoutExpired("python", 60), "the workflow loader check did not finish within 60 seconds"),
            (None, "the workflow loader did not record a unittest FAIL"),
        ):
            with self.subTest(message), unittest.mock.patch.dict(globals(), BASH_ENV=f"/{sentinel}/bash"), \
                    unittest.mock.patch.object(subprocess, "run", side_effect=effect,
                                               return_value=subprocess.CompletedProcess([], 1, "", "")):
                self._assert_private_failure(unittest.FunctionTestCase(fail_loader), message, sentinel)

    def _lone_cr_cases(self) -> dict[str, str]:
        """Build G1, G4, and G5 lone-CR mutations from this repo's workflow (raw LF replaced by lone CR)."""
        wf_text = _workflow_text()
        g1_old = 'echo "::error::The review output held a credential-shaped string, so it is withheld"\n            exit 1'
        g4_old = 'echo "::error::Posted $title: BLOCK"\n            exit 1'
        self.assertEqual(wf_text.count(g1_old), 1, "expected one credential-screen echo/exit pair in the workflow")
        self.assertEqual(wf_text.count(g4_old), 1, "expected one post-BLOCK echo/exit pair in the workflow")
        start = wf_text.index("          prompt: ${{ steps.prompt.outputs.text }}\n          claude_args: |\n")
        end = wf_text.index("\n      - name: Check the review output\n", start)
        block = wf_text[start:end]
        self.assertEqual(block.count("\n"), 10, "expected 10 LFs across the prompt and claude_args block")
        return {
            "lone CR joining credential screen echo and exit 1 (G1)": wf_text.replace(g1_old, g1_old.replace("\n", "\r"), 1),
            "lone CR joining post BLOCK echo and exit 1 (G4)": wf_text.replace(g4_old, g4_old.replace("\n", "\r"), 1),
            "lone CR replacing LFs in claude_args (G5)": wf_text[:start] + block.replace("\n", "\r") + wf_text[end:],
        }

    def test_crlf_workflow_still_passes(self) -> None:
        # CRLF line endings stay allowed (git checkouts on Windows write CRLF).
        self.assertEqual(self._crlf_status(), 0, "the CRLF workflow did not pass")

    @_errors_stay_inside
    def _crlf_status(self) -> int:
        crlf = _workflow_text().replace("\n", "\r\n").encode("utf-8")
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "claude-review.yml"
            p.write_bytes(crlf)
            return check(p)[0]

    def test_the_workflow_loader_fails_with_fixed_text(self) -> None:
        # CLAUDE_REVIEW_WORKFLOW can point any workflow-reading test at an arbitrary path; malformed YAML, unknown
        # tags, non-UTF-8 bytes, missing files, non-mapping documents, missing job/step shapes, wrong PATHS_FILE
        # values, and failing boundary checks must all end as FAIL with fixed text — never quoting file lines, keys,
        # values, or the override path, even under unittest --locals.
        sentinel = "MARKER_LINE_4K_SENTINEL"
        stem = Path(__file__).stem
        dumped = f"{stem}.BoundaryTest.test_a_dumped_copy_still_passes"
        boundary = f"{stem}.BoundaryTest.test_boundary_holds_on_this_workflow"
        excluded = f"{stem}.BoundaryTest.test_excluded_paths_never_go_through_step_env"
        hidden = f"{stem}.BoundaryTest.test_both_jobs_remove_the_same_hidden_characters"
        ordering = f"{stem}.BoundaryTest.test_the_exclusion_steps_come_before_the_session"
        denylist = f"{stem}.BoundaryTest.test_the_deny_list_keeps_every_read_tool_off_each_protected_path"
        deny_spelling = f"{stem}.BoundaryTest.test_a_deny_rule_counts_for_what_it_means_not_how_it_is_spelled"
        way_back = f"{stem}.BoundaryTest.test_boundary_catches_each_way_back"
        no_quote = f"{stem}.BoundaryTest.test_messages_never_quote_the_files_values"
        one_line = f"{stem}.BoundaryTest.test_each_message_is_one_line"
        missing_deny = f"{stem}.BoundaryTest.test_a_missing_deny_list_names_every_gap"
        debug = f"{stem}.CoverageTest.test_debug_logging_stops_the_review_before_claude_starts"

        def before_two_job_with_sentinel() -> bytes:
            return BEFORE_TWO_JOB.read_bytes() + f"\nx-sentinel: {sentinel}\n".encode("utf-8")

        int_claude_args = (
            "jobs:\n  review:\n    steps:\n"
            f"      - uses: anthropics/claude-code-action@{SHA}\n"
            f"        with:\n          claude_args: 123\n          note: {sentinel}\n"
        ).encode("utf-8")
        map_claude_args = (
            "jobs:\n  review:\n    steps:\n"
            f"      - uses: anthropics/claude-code-action@{SHA}\n"
            f"        with:\n          claude_args: {{{sentinel}: 1}}\n"
        ).encode("utf-8")
        missing_rules_claude_args = (
            "jobs:\n  review:\n    steps:\n"
            f"      - uses: anthropics/claude-code-action@{SHA}\n"
            f"        with:\n          claude_args: '--model {sentinel}'\n"
        ).encode("utf-8")
        deep_chain = "\n".join(
            [f"x-deep: &n0 {{{sentinel}: {sentinel}}}"]
            + [f"x-deep: &n{i} {{k: *n{i - 1}}}" for i in range(1, 601)]
        ) + "\n"
        cases: dict[str, tuple[str, bytes | Callable[[], bytes] | None, str]] = {
            "YAML syntax error": (dumped, f"name: x\non: [{sentinel}\njobs: {{}}\n".encode("utf-8"), "not valid YAML"),
            "unknown YAML tag": (dumped, f"name: !{sentinel} value\njobs: {{}}\n".encode("utf-8"), "not valid YAML"),
            "non-UTF-8 bytes": (dumped, b"name: x\nsecret: \xff\xfe" + sentinel.encode("ascii") + b"\n", "could not be read as UTF-8 text"),
            "missing file": (dumped, None, "could not be read as UTF-8 text"),
            "non-mapping YAML": (dumped, f"- {sentinel}\n".encode("utf-8"), "not a YAML mapping"),
            "boundary failure on dumped copy": (dumped, f"on: {{pull_request_target: null}}\npermissions: {{}}\njobs:\n  {sentinel}: {{steps: []}}\n".encode("utf-8"), "failed the boundary check"),
            "dumped copy with oversized hex int": (dumped, f"jobs:\n  {sentinel}:\n    v: 0x{'f' * 5000}\n".encode("utf-8"), "could not be serialized as YAML"),
            "boundary failure on WORKFLOW": (boundary, f"on: {{pull_request_target: null}}\npermissions: {{}}\njobs:\n  {sentinel}: {{steps: []}}\n".encode("utf-8"), "failed the boundary check"),
            "excluded-paths on empty file": (excluded, b"", "not a YAML mapping"),
            "excluded-paths on YAML sequence": (excluded, f"- {sentinel}\n".encode("utf-8"), "not a YAML mapping"),
            "excluded-paths on missing review job": (excluded, f"jobs: {{{sentinel}: {{}}}}\n".encode("utf-8"), "the review job has no list of steps"),
            "excluded-paths on empty steps": (excluded, b"jobs:\n  review:\n    steps: []\n", "the review job has no single exclude step"),
            "excluded-paths on wrong PATHS_FILE": (
                excluded,
                (
                    "jobs:\n  review:\n    steps:\n"
                    f"      - id: exclude\n        env: {{PATHS_FILE: {sentinel}}}\n"
                    "      - id: gate\n        env: {PATHS_FILE: '${{ runner.temp }}/claude-review-excluded.json'}\n"
                ).encode("utf-8"),
                "exclude does not write PATHS_FILE",
            ),
            "excluded-paths on wrong gate PATHS_FILE": (
                excluded,
                (
                    "jobs:\n  review:\n    steps:\n"
                    "      - id: exclude\n        env: {PATHS_FILE: '${{ runner.temp }}/claude-review-excluded.json'}\n"
                    f"      - id: gate\n        env: {{PATHS_FILE: {sentinel}}}\n"
                ).encode("utf-8"),
                "gate does not read PATHS_FILE",
            ),
            "hidden characters missing definition": (hidden, f"def unseen: {sentinel};\n".encode("utf-8"), "each define unseen once"),
            "hidden characters differing definitions": (hidden, f"def unseen: a;\ndef unseen: b;\ndef unseen: {sentinel};\n".encode("utf-8"), "remove the same characters"),
            "exclusion ordering missing exclude and gate": (ordering, f"jobs:\n  review:\n    steps:\n      - id: {sentinel}\n".encode("utf-8"), "no single exclude and gate step"),
            "exclusion ordering missing later step": (ordering, f"jobs:\n  review:\n    steps:\n      - id: exclude\n      - id: gate\n      - name: {sentinel}\n".encode("utf-8"), "no step 'Refuse debug logging'"),
            "exclusion ordering with one step in two roles": (
                ordering,
                (
                    "jobs:\n  review:\n    steps:\n"
                    f"      - uses: actions/checkout@{CHECKOUT_SHA}\n"
                    f"      - id: exclude\n        name: Refuse debug logging\n        run: '{sentinel}'\n"
                    "      - id: gate\n"
                    "      - name: Fetch the change\n"
                    "      - id: prompt\n"
                    "      - id: claude\n"
                    "      - id: check\n"
                ).encode("utf-8"),
                "steps are not distinct",
            ),
            "exclusion ordering with deeply nested aliases": (
                ordering,
                (
                    deep_chain
                    + "jobs:\n  review:\n    steps:\n"
                    + f"      - uses: actions/checkout@{CHECKOUT_SHA}\n"
                    + "      - name: Refuse debug logging\n"
                    + "      - id: exclude\n"
                    + "      - id: gate\n"
                    + "      - name: Fetch the change\n"
                    + "      - id: prompt\n"
                    + "      - id: claude\n"
                    + "      - id: check\n"
                ).encode("utf-8"),
                "could not be copied or mutated cleanly",
            ),
            "deny-list missing review job": (denylist, f"jobs: {{{sentinel}: {{}}}}\n".encode("utf-8"), "the review job has no list of steps"),
            "deny-list missing Claude step": (denylist, f"jobs:\n  review:\n    steps:\n      - uses: {sentinel}\n".encode("utf-8"), "the review job has no Claude step"),
            "deny-list non-text integer claude_args": (denylist, int_claude_args, "the Claude step has no string claude_args"),
            "deny-list non-text mapping claude_args": (denylist, map_claude_args, "the Claude step has no string claude_args"),
            "deny-list missing rule in claude_args": (denylist, missing_rules_claude_args, "leaves this rule out"),
            "deny-spelling missing rule in claude_args": (deny_spelling, missing_rules_claude_args, "does not contain"),
            "deny-spelling non-text integer claude_args": (deny_spelling, int_claude_args, "the Claude step has no string claude_args"),
            "way-back on before-two-job fixture": (way_back, before_two_job_with_sentinel, "the Claude step"),
            "way-back non-text integer claude_args": (way_back, int_claude_args, "the Claude step has no string claude_args"),
            "messages-no-quote non-text integer claude_args": (no_quote, int_claude_args, "the Claude step has no string claude_args"),
            "messages-no-quote missing rule in claude_args": (no_quote, missing_rules_claude_args, "does not contain"),
            "one-line missing jobs mapping": (one_line, f"jobs: null\nnote: {sentinel}\n".encode("utf-8"), "the workflow lacks the expected structure for this mutation"),
            "missing deny-list without Claude step": (missing_deny, f"jobs:\n  review:\n    steps:\n      - uses: {sentinel}\n".encode("utf-8"), "the review job has no Claude step"),
            "missing deny-list with deeply nested aliases": (
                missing_deny,
                (
                    deep_chain
                    + "jobs:\n  review:\n    steps:\n"
                    + f"      - uses: anthropics/claude-code-action@{SHA}\n"
                    + "        with:\n"
                    + "          claude_args: --disallowedTools \"Read(./.git/**)\"\n"
                ).encode("utf-8"),
                "could not be serialized as YAML",
            ),
        }
        # A bad override fails step setup before the workflow loader gets to inspect the fixture.
        if BASH and JQ and not TOOL_ENV_ERROR:
            approve = f"{stem}.CoverageTest.test_a_complete_list_keeps_the_approve"
            cases["coverage test on missing review job"] = (approve, f"jobs: {{{sentinel}: {{}}}}\n".encode("utf-8"), "the review job has no list of steps")
            cases["coverage test on missing fetch step"] = (approve, f"jobs:\n  review:\n    steps:\n      - name: {sentinel}\n".encode("utf-8"), "no step 'Fetch the change'")
            cases["debug guard on empty steps"] = (debug, b"jobs:\n  review:\n    steps: []\n", "no step 'Refuse debug logging'")
            cases["debug guard missing Claude step with oversized uses"] = (
                debug,
                f"jobs:\n  review:\n    steps:\n      - name: Refuse debug logging\n        run: 'true'\n      - uses: 0x{'f' * 5000}\n        name: {sentinel}\n".encode("utf-8"),
                "the review job has no Claude step",
            )
            cases["debug guard with non-string DEBUG_SETTINGS"] = (
                debug,
                (
                    "jobs:\n  review:\n    steps:\n"
                    f"      - name: Refuse debug logging\n        run: 'true'\n        env: {{DEBUG_SETTINGS: 0x{'f' * 5000}, NOTE: {sentinel}}}\n"
                    f"      - uses: anthropics/claude-code-action@{SHA}\n"
                ).encode("utf-8"),
                "DEBUG_SETTINGS is not a string",
            )
        for label, (target, raw, phrase) in cases.items():
            with self.subTest(label):
                problem = _workflow_loader_case_error(target, raw, phrase, sentinel)
                if problem is not None:
                    self.fail(problem)

        # Direct step/action lookups must also guard missing jobs/steps without naming the override path.
        with unittest.mock.patch.object(sys.modules[__name__], "WORKFLOW", Path(f"/nonexistent/{sentinel}.yml")):
            with self.assertRaises(AssertionError) as missing_job:
                _step({"jobs": {}}, "review", "fetch")
            self.assertIn("the review job has no list of steps", str(missing_job.exception))
            self.assertNotIn(sentinel, str(missing_job.exception))
            with self.assertRaises(AssertionError) as missing_step:
                _step({"jobs": {"review": {"steps": [{"name": sentinel}]}}}, "review", "fetch")
            self.assertIn("no step 'fetch' in job 'review' of the workflow", str(missing_step.exception))
            self.assertNotIn(sentinel, str(missing_step.exception))
            with self.assertRaises(AssertionError) as missing_checkout:
                _checkout({"jobs": {"review": {"steps": [{"uses": sentinel}]}}})
            self.assertIn("the review job has no checkout step", str(missing_checkout.exception))
            self.assertNotIn(sentinel, str(missing_checkout.exception))
            for bad_args_label, bad_step in (
                ("missing with", {"uses": f"anthropics/claude-code-action@{SHA}", "name": sentinel}),
                ("int claude_args", {"uses": f"anthropics/claude-code-action@{SHA}", "with": {"claude_args": 123, "note": sentinel}}),
                ("mapping claude_args", {"uses": f"anthropics/claude-code-action@{SHA}", "with": {"claude_args": {sentinel: 1}}}),
            ):
                with self.subTest(bad_args_label), self.assertRaises(AssertionError) as bad_args:
                    _args({"jobs": {"review": {"steps": [bad_step]}}}, "--model", "--x")
                self.assertIn("the Claude step has no string claude_args", str(bad_args.exception))
                self.assertNotIn(sentinel, str(bad_args.exception))
            with self.assertRaises(AssertionError) as missing_arg:
                _args({"jobs": {"review": {"steps": [{"uses": f"anthropics/claude-code-action@{SHA}", "with": {"claude_args": sentinel}}]}}}, "--model", "--x")
            self.assertIn("does not contain '--model'", str(missing_arg.exception))
            self.assertNotIn(sentinel, str(missing_arg.exception))

    def test_claude_output_never_goes_through_step_env(self) -> None:
        # Reads the workflow only, so it runs on every system. GitHub prints a step's env at the top of its log, so
        # the unscreened answer must not travel in one.
        # Failure messages are fixed text: an assertion never echoes the workflow's keys or values.
        problem = _claude_output_env_error()
        if problem is not None:
            self.fail(problem)

    def test_the_env_check_ends_cleanly_on_any_env_value(self) -> None:
        # Both env checks read the workflow CLAUDE_REVIEW_WORKFLOW names, so each planted workflow runs them in a child
        # process, with a time limit (and on Linux a memory limit; macOS refuses one), so a check that would hang or
        # crash fails here instead of stalling the suite. A scalar the check can't turn into text (a hex integer over
        # Python's 4,300-digit limit) passes; a value that isn't a scalar (an alias chain, a list, a mapping) fails with
        # fixed text. Neither prints a traceback. The chain is six levels (about 5 MB if expanded): enough to show the
        # check refuses it, and small enough that a regression that expands it can't exhaust a host with no memory limit.
        chain = "a0: &a0 [x, x, x, x, x, x, x, x, x, x]\n" + "".join(
            f"a{i}: &a{i} [" + ", ".join([f"*a{i - 1}"] * 10) + "]\n" for i in range(1, 6))
        step = (
            "jobs:\n  review:\n    steps:\n"
            "      - id: exclude\n        env: {PATHS_FILE: '${{ runner.temp }}/claude-review-excluded.json', V: %s}\n"
            "      - id: gate\n        env: {PATHS_FILE: '${{ runner.temp }}/claude-review-excluded.json'}\n"
            "      - id: check\n"
        )
        cases = {
            "a hex integer over 4,300 digits": (step % ("0x" + "f" * 5000), 0, None),
            "an alias chain": (chain + step % "*a5", 1, "a review step's env value is not a scalar"),
            "a list": (step % "[a, b]", 1, "a review step's env value is not a scalar"),
            "a mapping": (step % "{a: b}", 1, "a review step's env value is not a scalar"),
        }
        targets = (
            f"{Path(__file__).stem}.BoundaryTest.test_claude_output_never_goes_through_step_env",
            f"{Path(__file__).stem}.BoundaryTest.test_excluded_paths_never_go_through_step_env",
        )
        limit = None
        if sys.platform.startswith("linux"):
            import resource

            def limit() -> None:
                resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
        for target in targets:
            for label, (text, code, message) in cases.items():
                with self.subTest(f"{target.rsplit('.', 1)[-1]}: {label}"), tempfile.TemporaryDirectory() as tmp:
                    planted = Path(tmp) / "w.yml"
                    planted.write_text(text, encoding="utf-8")
                    facts = self._env_check_facts(target, planted, limit, message)
                    if facts is None:
                        self.fail("the env check failed to run or exceeded 20 seconds")
                    status, crashed, failed, matched = facts
                    self.assertEqual(status, code, "the env check ended with an unexpected result")
                    self.assertFalse(crashed, "the env check crashed instead of failing with its own message")
                    if message:
                        self.assertTrue(failed, "the env check did not record a unittest FAIL")
                        self.assertTrue(matched, "the env check failed without its fixed message")

    @_errors_stay_inside
    def _env_check_facts(self, target: str, planted: Path, limit: Callable[[], None] | None,
                         message: str | None) -> tuple[int, bool, bool, bool]:
        run = _run_boundary_python(["-m", "unittest", target], planted, limit=limit, timeout=20)
        out = run.stdout + run.stderr
        return run.returncode, "ERROR: " in out, "FAIL: " in out, message is None or message in out

    def test_excluded_paths_never_go_through_step_env(self) -> None:
        # GitHub prints every step's env at the top of its log, so unscreened excluded path names must pass from
        # exclude to gate through a private temp file outside the checkout and Claude's context folder, never in env.
        # Failure messages are fixed text: an assertion never echoes the workflow's keys or values.
        problem = _excluded_paths_env_error()
        if problem is not None:
            self.fail(problem)

    def test_both_jobs_remove_the_same_hidden_characters(self) -> None:
        # Reads the workflow only, so it runs on every system.
        # Fixed messages: a mismatch must not print the two definitions, even under unittest --locals.
        problem = _hidden_characters_error()
        if problem is not None:
            self.fail(problem)

    def _check_config(self, data: bytes | None) -> tuple[int, str]:
        """Run check_boundary.py --config in-process on a planted config (None: no file); return its exit code and output."""
        import check_boundary
        out, err = io.StringIO(), io.StringIO()
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "claude-review-config.json"
            if data is not None:
                p.write_bytes(data)
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = check_boundary.main(["check_boundary.py", "--config", str(p)])
        return code, out.getvalue() + err.getvalue()

    def test_a_valid_review_config_passes(self) -> None:
        for label, data in {"a file and a folder": CONFIG_OK, "no exclusions": _cfg([]),
                            "64 entries": _cfg([_entry(f"docs/x-{i}") for i in range(64)])}.items():
            with self.subTest(label):
                code, out = self._check_config(data)
                self.assertEqual(code, 0, "a valid review config was refused")
                self.assertIn("OK: ", out)

    def test_each_invalid_review_config_is_refused_with_fixed_text(self) -> None:
        # Each message names the rule broken and the entry's number, never a value from the file: the config is
        # main's text, but a message goes to a log. Fixed failure messages only, as in the #50 tests.
        for label, (data, phrase) in CONFIGS_REFUSED.items():
            with self.subTest(label):
                code, out = self._check_config(data)
                self.assertEqual(code, 1, f"{label}: not refused as an invalid config")
                self.assertIn(phrase, out, f"{label}: the message doesn't name the rule broken")
                self.assertNotIn(CONFIG_SENTINEL, out.lower(), f"{label}: a message quotes the file")
                self.assertNotIn("Traceback", out, f"{label}: a traceback")
                for line in out.splitlines():
                    self.assertTrue(line.startswith(("CONFIG: ", "ERROR: ")), f"{label}: an output line has no fixed prefix")

    def test_a_missing_review_config_is_a_clear_error(self) -> None:
        code, out = self._check_config(None)
        self.assertEqual(code, 2, "a missing config file did not exit 2")
        self.assertIn("can't be read", out)
        self.assertNotIn("Traceback", out)

    def test_a_non_plain_review_config_and_bare_config_flag_are_refused(self) -> None:
        import check_boundary
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # A bare --config flag prints usage instead of trying to read a workflow named "--config".
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = check_boundary.main(["check_boundary.py", "--config"])
            self.assertEqual(code, 2, "bare --config did not exit 2")
            self.assertIn("usage:", out.getvalue() + err.getvalue())

            # A directory is not a plain file (exit 1, not an unreadable error).
            folder = root / "dir.json"
            folder.mkdir()
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = check_boundary.main(["check_boundary.py", "--config", str(folder)])
            self.assertEqual(code, 1, "a directory config did not exit 1")
            self.assertIn("not a plain file", out.getvalue() + err.getvalue())

            # A symlink is refused, not followed, matching the workflow's exclude step.
            target = root / "target.json"
            target.write_bytes(CONFIG_OK)
            link = root / "link.json"
            try:
                link.symlink_to(target)
            except OSError:
                return  # Windows without symlink privilege
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = check_boundary.main(["check_boundary.py", "--config", str(link)])
            self.assertEqual(code, 1, "a symlink config was not refused")
            self.assertIn("symlink", out.getvalue() + err.getvalue())

    def test_this_repos_review_config_passes_when_it_has_one(self) -> None:
        # A repo that copies this design runs the same check on its own config, so a bad one goes red before main.
        config = ROOT / CONFIG
        if not (config.exists() or config.is_symlink()):
            return  # no config: the review runs with no exclusions, as before #59
        import check_boundary
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = check_boundary.main(["check_boundary.py", "--config", str(config)])
        self.assertEqual(code, 0, "this repo's review config is not valid; run check_boundary.py --config on it")

    def _clean_checker_env(self, home: Path) -> dict[str, str]:
        if os.name == "posix":
            return {"PATH": "/usr/bin:/bin", "HOME": str(home), "LANG": "C.UTF-8", "TMPDIR": str(home)}
        keep = {"SYSTEMROOT", "WINDIR", "COMSPEC", "PATH", "PATHEXT"}
        env = {k: v for k, v in os.environ.items() if k.upper() in keep}
        env["TEMP"] = str(home)
        env["TMP"] = str(home)
        env["USERPROFILE"] = str(home)
        return env

    def _run_checker(self, args: list[str], cwd: Path, home: Path, timeout: int = 10) -> subprocess.CompletedProcess[str]:
        return subprocess.run(  # nosec B603 - fixed argv running this repo's check_boundary.py
            [sys.executable, "-I", "-B", str(HERE / "check_boundary.py"), *args],
            cwd=cwd,
            env=self._clean_checker_env(home),
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=timeout,
            check=False,
        )

    @staticmethod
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

    @staticmethod
    @_errors_stay_inside
    def _junction_created(link: Path, target: Path) -> bool:
        run = subprocess.run(  # nosec B603 B607 - Windows mklink /J in a temp test directory
            ["cmd", "/c", "mklink", "/J", str(link), str(target)],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        return run.returncode == 0

    @staticmethod
    def _make_junction(link: Path, target: Path) -> None:
        if not BoundaryTest._junction_created(link, target):
            raise AssertionError("mklink /J failed")

    @_errors_stay_inside
    def _checker_result(self, argv: list[str], cwd: Path, home: Path, timeout: int, phrase: str) -> tuple[int, bool, bool]:
        run = self._run_checker(argv, cwd=cwd, home=home, timeout=timeout)
        out = run.stdout + run.stderr
        return run.returncode, "Traceback" in out, phrase in out.lower()

    def _assert_checker(self, argvs: list[list[str]], cwd: Path, home: Path, code: int, phrase: str = "",
                        timeout: int = 10) -> None:
        for argv in argvs:
            result = self._checker_result(argv, cwd, home, timeout, phrase)
            if result is None:
                self.fail(f"check_boundary.py failed to run or exceeded {timeout} seconds")
            status, traceback, matched = result
            self.assertEqual(status, code, "unexpected checker exit status")
            self.assertFalse(traceback, "the checker printed a traceback")
            self.assertTrue(matched, f"the checker did not report {phrase!r}")

    def _write_workflow(self, dest: Path) -> None:
        err = _write_workflow_copy(dest)
        if err != "":
            self.fail(err or "the workflow fixture could not be written")

    def test_symlinked_workflow_is_refused(self) -> None:
        # F1: a mode 120000 symlink at .github/workflows/claude-review.yml pointing to a valid workflow must be
        # refused (exit 1), never followed as if it were a plain workflow file.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            links: list[Path] = []
            try:
                self._write_workflow(root / "valid.yml")
                repo = root / "repo"
                (repo / ".git").mkdir(parents=True)
                wf_dir = repo / ".github" / "workflows"
                wf_dir.mkdir(parents=True)
                wf_link = wf_dir / "claude-review.yml"
                dangling = wf_dir / "dangling.yml"
                try:
                    wf_link.symlink_to(Path("..") / ".." / ".." / "valid.yml")
                    links.append(wf_link)
                    dangling.symlink_to(Path("..") / ".." / ".." / "missing.yml")
                    links.append(dangling)
                except OSError:
                    self.skipTest("this account cannot create symlinks")
                self._assert_checker([[".github/workflows/claude-review.yml"], [".github/workflows/dangling.yml"]], repo, root, 1, "symlink")
                for target in (wf_link, dangling):
                    code, msgs = check(target)
                    self.assertEqual(code, 1, msgs)
                    self.assertTrue(any("symlink" in m.lower() for m in msgs), msgs)
            finally:
                self._unlink_links(links)

    def test_parent_symlink_is_refused_for_workflow_and_config(self) -> None:
        # F2: a symlink at .github or .github/workflows (or higher in a relative path, or behind ..) must be refused
        # by both workflow and --config checks, while a system link above the repo root stays allowed.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            links: list[Path] = []
            try:
                outside = root / "outside"
                (outside / "workflows").mkdir(parents=True)
                self._write_workflow(outside / "workflows" / "claude-review.yml")
                (outside / "claude-review-config.json").write_bytes(CONFIG_OK)

                r1 = root / "r1"
                (r1 / ".git").mkdir(parents=True)
                (r1 / ".github").mkdir()
                try:
                    (r1 / ".github" / "workflows").symlink_to(outside / "workflows", target_is_directory=True)
                    links.append(r1 / ".github" / "workflows")
                except OSError:
                    self.skipTest("this account cannot create directory symlinks")
                self._assert_checker([[".github/workflows/claude-review.yml"]], r1, root, 1, "link")

                r2 = root / "r2"
                (r2 / ".git").mkdir(parents=True)
                (r2 / ".github").symlink_to(outside, target_is_directory=True)
                links.append(r2 / ".github")
                self._assert_checker(
                    [[".github/workflows/claude-review.yml"], ["--config", ".github/claude-review-config.json"],
                     [str(r2 / ".github" / "workflows" / "claude-review.yml")],
                     ["--config", str(r2 / ".github" / "claude-review-config.json")]],
                    r2, root, 1, "link",
                )

                r3 = root / "r3"
                (r3 / ".github" / "workflows").mkdir(parents=True)
                self._write_workflow(r3 / ".github" / "workflows" / "claude-review.yml")
                (r3 / "higher").symlink_to(r3, target_is_directory=True)
                links.append(r3 / "higher")
                self._assert_checker(
                    [["higher/.github/workflows/claude-review.yml"], ["higher/../.github/workflows/claude-review.yml"]],
                    r3, root, 1, "link",
                )

                real_box = root / "real_box"
                real_repo = real_box / "repo"
                (real_repo / ".git").mkdir(parents=True)
                (real_repo / ".github" / "workflows").mkdir(parents=True)
                self._write_workflow(real_repo / ".github" / "workflows" / "claude-review.yml")
                (real_repo / ".github" / "claude-review-config.json").write_bytes(CONFIG_OK)
                sys_link = root / "sys_link"
                sys_link.symlink_to(real_box, target_is_directory=True)
                links.append(sys_link)
                via_sys = sys_link / "repo"
                self._assert_checker(
                    [[".github/workflows/claude-review.yml"], ["--config", ".github/claude-review-config.json"],
                     [str(via_sys / ".github" / "workflows" / "claude-review.yml")],
                     ["--config", str(via_sys / ".github" / "claude-review-config.json")]],
                    via_sys, root, 0,
                )
            finally:
                self._unlink_links(links)

    @unittest.skipUnless(os.name == "nt", "Windows NTFS junctions exist only on Windows")
    def test_windows_parent_junction_is_refused(self) -> None:
        # F2 on Windows: NTFS junctions (IO_REPARSE_TAG_MOUNT_POINT) have S_ISLNK == False and must still be refused
        # at .github, .github/workflows, and higher relative components, while a junction above the repo root stays allowed.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            links: list[Path] = []
            try:
                outside = root / "outside"
                (outside / "workflows").mkdir(parents=True)
                self._write_workflow(outside / "workflows" / "claude-review.yml")
                (outside / "claude-review-config.json").write_bytes(CONFIG_OK)

                r1 = root / "r1"
                (r1 / ".git").mkdir(parents=True)
                (r1 / ".github").mkdir()
                self._make_junction(r1 / ".github" / "workflows", outside / "workflows")
                links.append(r1 / ".github" / "workflows")
                self._assert_checker([[r".github\workflows\claude-review.yml"]], r1, root, 1, "link")

                r2 = root / "r2"
                (r2 / ".git").mkdir(parents=True)
                self._make_junction(r2 / ".github", outside)
                links.append(r2 / ".github")
                self._assert_checker(
                    [[r".github\workflows\claude-review.yml"], ["--config", r".github\claude-review-config.json"],
                     [str(r2 / ".github" / "workflows" / "claude-review.yml")],
                     ["--config", str(r2 / ".github" / "claude-review-config.json")]],
                    r2, root, 1, "link",
                )

                real_box = root / "real_box"
                real_repo = real_box / "repo"
                (real_repo / ".git").mkdir(parents=True)
                (real_repo / ".github" / "workflows").mkdir(parents=True)
                self._write_workflow(real_repo / ".github" / "workflows" / "claude-review.yml")
                (real_repo / ".github" / "claude-review-config.json").write_bytes(CONFIG_OK)
                junc_above = root / "junc_above"
                self._make_junction(junc_above, real_box)
                links.append(junc_above)
                via = junc_above / "repo"
                self._assert_checker(
                    [[r".github\workflows\claude-review.yml"], ["--config", r".github\claude-review-config.json"],
                     [str(via / ".github" / "workflows" / "claude-review.yml")],
                     ["--config", str(via / ".github" / "claude-review-config.json")]],
                    via, root, 0,
                )
            finally:
                self._unlink_links(links)

    @unittest.skipUnless(hasattr(os, "mkfifo"), "POSIX FIFOs require os.mkfifo")
    def test_fifo_workflow_is_refused_without_hanging(self) -> None:
        # F3: a named pipe at the workflow or config path must be refused quickly (exit 1), never hanging for a writer.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fifo = root / "pipe.yml"
            os.mkfifo(fifo)
            self._assert_checker([[str(fifo)], ["--config", str(fifo)]], root, root, 1, "not a plain file", timeout=5)

    def test_non_plain_workflow_is_refused(self) -> None:
        # F3: directories, trailing-slash spellings, devices, and sockets at the workflow or config path are refused with exit 1.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "dir.yml"
            folder.mkdir()
            code_dir, msgs_dir = check(folder)
            self.assertEqual(code_dir, 1, msgs_dir)
            self.assertTrue(any("not a plain file" in m for m in msgs_dir), msgs_dir)

            plain = root / "w.yml"
            self._write_workflow(plain)
            self._assert_checker([[f"{plain}/"], [f"{plain}/."]], root, root, 1, "not a plain file")

            dev = Path("/dev/null") if os.name == "posix" else Path("NUL")
            for fn in (check, check_config):
                code_dev, msgs_dev = fn(dev)
                self.assertEqual(code_dev, 1, msgs_dev)
                self.assertTrue(any("not a plain file" in m for m in msgs_dev), msgs_dev)

            if hasattr(socket, "AF_UNIX"):
                sock_path = root / "s.sock"
                srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                try:
                    srv.bind(str(sock_path))
                    for fn in (check, check_config):
                        code_s, msgs_s = fn(sock_path)
                        self.assertEqual(code_s, 1, msgs_s)
                        self.assertTrue(any("not a plain file" in m for m in msgs_s), msgs_s)
                finally:
                    srv.close()

    @staticmethod
    def _rmtree_safe(root: Path, links: list[Path]) -> None:
        BoundaryTest._unlink_links(links)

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

    def _symlink_or_skip(self, link: Path, target: Path | str, links: list[Path], is_dir: bool = False) -> None:
        try:
            link.symlink_to(target, target_is_directory=is_dir)
            links.append(link)
        except OSError:
            self.skipTest("this account cannot create symlinks")

    @_errors_stay_inside
    def _git_probe(self, force_failure: bool, show_locals: bool) -> _GitProbeFacts | None:
        # #90: keep the child report and its environment out of this test's own failure frames.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            xdg = root / "ZZ_SC_XDG_R6"
            (xdg / "git").mkdir(parents=True)
            (xdg / "git" / "config").write_text("[broken\n", encoding="utf-8")
            env = self._clean_checker_env(root)
            env.update(PATH=os.environ.get("PATH", os.defpath), XDG_CONFIG_HOME=str(xdg),
                       ZZ_SC_89_SECRET="ZZ_SC_89_SECRET_VALUE_R6")
            cmd = [sys.executable, "-B", "-E"]
            if force_failure:
                env["TMPDIR"] = str(root / "ZZ_SC_TMP_R6")
                Path(env["TMPDIR"]).mkdir()
                cmd.extend(["-c", _GIT_FAILURE_PROBE, "Probe.test_failure"])
            else:
                cmd.extend(["-m", "unittest", "test_claude_review.BoundaryTest.test_git_submodule_on_checked_path_is_refused"])
            if show_locals:
                cmd.append("--locals")
            run = subprocess.run(cmd + ["-v"], cwd=HERE, env=env, capture_output=True, timeout=120, check=False)
            out = run.stdout + run.stderr
            if force_failure:
                expected = run.returncode == 1 and b"FAIL: test_failure" in out and b"git fixture command failed" in out
            else:
                expected = run.returncode == 0 and b" ... ok" in out
            return _GitProbeFacts(
                expected and b"Ran 1 test " in out,
                any(mark in out for mark in (b"ZZ_SC_89_SECRET_VALUE_R6", b"ZZ_SC_XDG_R6", b"ZZ_SC_TMP_R6",
                                             b"unexpected caller environment")),
                run.returncode == 0 and b"skipped 'this account cannot create symlinks'" in out,
            )

    def test_run_git_does_not_leak_env_in_locals(self) -> None:
        if shutil.which("git") is None:
            self.skipTest("git is not installed")
        for force_failure, show_locals in ((False, True), (True, True), (True, False)):
            with self.subTest(force_failure=force_failure, show_locals=show_locals):
                facts = self._git_probe(force_failure, show_locals)
                if facts is None:
                    self.fail("could not run the git fixture probe")
                self.assertFalse(facts.exposed, "git fixture exposed caller data")
                if not force_failure and facts.skipped_symlinks:
                    self.skipTest("this account cannot create symlinks")
                self.assertTrue(facts.expected_result, "unexpected git fixture test result")

    @_errors_stay_inside
    def _git_wrapper_probe(self, case: str) -> tuple[bool, bool] | None:
        # Only the outcome and a marker flag can reach the parent test's own --locals report.
        with tempfile.TemporaryDirectory() as tmp:
            cmd = [sys.executable, "-B", "-E", "-c", _GIT_WRAPPER_PROBE, f"Probe.test_{case}", "--locals", "-v"]
            run = subprocess.run(cmd, cwd=HERE, env=self._clean_checker_env(Path(tmp)),
                                 capture_output=True, timeout=120, check=False)
            out = run.stdout + run.stderr
            if case == "blocked":
                expected = run.returncode == 0 and b"skipped 'git cannot add a local file:// submodule'" in out
            else:
                expected = run.returncode == 1 and b"FAIL: test_" in out and b"git fixture command failed" in out
            return expected and b"Ran 1 test " in out, b"ZZ_SX_" in out

    def test_git_wrappers_do_not_leak_arguments_in_locals(self) -> None:
        for case in ("add", "init"):
            with self.subTest(case=case):
                result = self._git_wrapper_probe(case)
                if result is None:
                    self.fail("could not run the git wrapper probe")
                expected, exposed = result
                self.assertTrue(expected, "expected a fixed git fixture failure")
                self.assertFalse(exposed, "git wrapper exposed arguments or output")

    def test_add_local_submodule_does_not_skip_on_token_bearing_paths(self) -> None:
        git_bin = shutil.which("git")
        if git_bin is None:
            self.skipTest("git is not installed")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home, hooks_dir, repo = root / "home", root / "hooks", root / "repo"
            home.mkdir()
            hooks_dir.mkdir()
            self._init_local_repo(git_bin, repo, {"README": b"ok\n"}, home, hooks_dir)
            for parent in (root, root / "protocol.file"):
                for name in ("ZZ_SX_protocol.file_not_a_repo", "ZZ_SX_not a git command_not_a_repo"):
                    with self.subTest(name=name, nested=parent != root):
                        source = parent / name
                        source.mkdir(parents=True)
                        try:
                            with self.assertRaisesRegex(AssertionError, "git fixture command failed$"):
                                self._add_local_submodule(git_bin, source, "sub", repo, home, hooks_dir)
                        except unittest.SkipTest:
                            self.fail("git skipped an invalid source because of its path")
        self.assertEqual(self._git_wrapper_probe("blocked"), (True, False), "expected a clean transport skip")

    @_errors_stay_inside
    def _git_facts(
        self, git_bin: str, args: list[str], cwd: Path, home: Path, hooks_dir: Path,
        extra_env: dict[str, str] | None,
    ) -> bool | None:
        # Git needs the caller's tool search path, but must only read the fixture's configuration.
        env = self._clean_checker_env(home)
        if os.name == "posix":
            env["PATH"] = os.environ.get("PATH", "/usr/bin:/bin")
        elif "SYSTEMDRIVE" in os.environ:
            env["SYSTEMDRIVE"] = os.environ["SYSTEMDRIVE"]
        env.update(HOME=str(home), XDG_CONFIG_HOME=str(home), GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull)
        if extra_env:
            env.update(extra_env)
        cmd = [
            git_bin,
            "-c", "user.name=test",
            "-c", "user.email=test@example.invalid",
            "-c", "init.defaultBranch=main",
            "-c", "protocol.file.allow=always",
            "-c", f"core.hooksPath={hooks_dir}",
            *args,
        ]
        run = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, encoding="utf-8", timeout=30, check=False)  # nosec B603 - fixed local git argv
        return run.returncode == 0

    def _run_git(
        self, git_bin: str, args: list[str], cwd: Path, home: Path, hooks_dir: Path,
        extra_env: dict[str, str] | None = None,
    ) -> None:
        ok = self._git_facts(git_bin, args, cwd, home, hooks_dir, extra_env)
        # unittest --locals also prints arguments, including paths and explicit environment overrides.
        del git_bin, args, cwd, home, hooks_dir, extra_env
        self.assertTrue(ok, "git fixture command failed")

    @_errors_stay_inside
    def _add_local_submodule_facts(
        self, git_bin: str, source: Path, dest: str, repo: Path, home: Path, hooks_dir: Path,
    ) -> _GitFacts | None:
        added = self._git_facts(git_bin, ["submodule", "--quiet", "add", str(source), dest], repo, home, hooks_dir, None)
        if added is None:
            return None
        if added:
            return _GitFacts(True, False)

        # Git diagnostics can quote arbitrary paths. Only a failed add between two known-good repos warrants a skip.
        with tempfile.TemporaryDirectory(prefix="fdev-sub-") as tmp:
            root = Path(tmp)
            probe_home, probe_src, probe_dst = root / "home", root / "src", root / "dst"
            probe_home.mkdir()
            for path in (probe_src, probe_dst):
                if not self._init_local_repo_ok(git_bin, path, {"README": b"ok\n"}, probe_home, hooks_dir):
                    return _GitFacts(False, False)
            supported = self._git_facts(git_bin, ["submodule", "--quiet", "add", str(probe_src), "sub"],
                                        probe_dst, probe_home, hooks_dir, None)
            return _GitFacts(False, supported is False)

    def _add_local_submodule(self, git_bin: str, source: Path, dest: str, repo: Path, home: Path, hooks_dir: Path) -> None:
        facts = self._add_local_submodule_facts(git_bin, source, dest, repo, home, hooks_dir)
        del git_bin, source, dest, repo, home, hooks_dir
        if facts is None:
            self.fail("git fixture command failed")
        if facts.file_transport_blocked:
            self.skipTest("git cannot add a local file:// submodule")
        self.assertTrue(facts.exited_ok, "git fixture command failed")

    @_errors_stay_inside
    def _init_local_repo_ok(
        self, git_bin: str, repo: Path, files: Mapping[str, object], home: Path, hooks_dir: Path,
    ) -> bool | None:
        repo.mkdir(parents=True, exist_ok=True)
        if not self._git_facts(git_bin, ["init", "-q"], repo, home, hooks_dir, None):
            return False
        for rel, data in files.items():
            dest = repo / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            if data is _WORKFLOW_FIXTURE:
                data = _workflow_bytes()
            if not isinstance(data, bytes):
                return False
            dest.write_bytes(data)
        if not self._git_facts(git_bin, ["add", "-A"], repo, home, hooks_dir, None):
            return False
        return self._git_facts(git_bin, ["commit", "-qm", "init"], repo, home, hooks_dir, None)

    def _init_local_repo(self, git_bin: str, repo: Path, files: Mapping[str, object], home: Path, hooks_dir: Path) -> None:
        ok = self._init_local_repo_ok(git_bin, repo, files, home, hooks_dir)
        del git_bin, repo, files, home, hooks_dir
        self.assertTrue(ok, "git fixture command failed")

    def test_anchor_search_stops_at_links(self) -> None:
        # N-1 (A1a, A1b, A1d): the anchor search must stop at the first link or non-plain .git so a .git entry below
        # a symlink cannot become the anchor and hide the link above it.
        root = Path(tempfile.mkdtemp(prefix="fdev-n1-"))
        links: list[Path] = []
        try:
            other_tmp = root / "other_tmp"
            other_tmp.mkdir()
            fs_root = Path(root.anchor)

            outside = root / "outside"
            (outside / "workflows").mkdir(parents=True)
            (outside / "workflows" / ".git").write_text("gitdir: /nowhere\n", encoding="utf-8")
            self._write_workflow(outside / "workflows" / "claude-review.yml")

            # A1a: unpacked tree (no root .git), .github -> outside, outside/workflows/.git is a file.
            a1a = root / "a1a"
            a1a.mkdir()
            self._symlink_or_skip(a1a / ".github", outside, links, is_dir=True)
            a1a_abs = str(a1a / ".github" / "workflows" / "claude-review.yml")
            self._assert_checker([[a1a_abs]], a1a, other_tmp, 1, "link")
            self._assert_checker([[a1a_abs]], fs_root, other_tmp, 1, "link")

            # A1b: repo reached via a root link, real_repo/.github -> vendor, vendor/workflows/.git is a file.
            a1b_real = root / "a1b_real"
            (a1b_real / ".git").mkdir(parents=True)
            (a1b_real / "vendor" / "workflows").mkdir(parents=True)
            (a1b_real / "vendor" / "workflows" / ".git").write_text("gitdir: /nowhere\n", encoding="utf-8")
            self._write_workflow(a1b_real / "vendor" / "workflows" / "claude-review.yml")
            self._symlink_or_skip(a1b_real / ".github", "vendor", links, is_dir=True)
            a1b_link = root / "a1b_link"
            self._symlink_or_skip(a1b_link, a1b_real, links, is_dir=True)
            a1b_abs = str(a1b_link / ".github" / "workflows" / "claude-review.yml")
            self._assert_checker([[a1b_abs]], a1b_link, other_tmp, 1, "link")
            self._assert_checker([[a1b_abs]], fs_root, other_tmp, 1, "link")

            # A1d: repo/.git is a symlink, .github -> vendor, vendor/workflows/.git is a file.
            a1d = root / "a1d"
            (a1d / "vendor" / "workflows").mkdir(parents=True)
            (a1d / "vendor" / "workflows" / ".git").write_text("gitdir: /nowhere\n", encoding="utf-8")
            self._write_workflow(a1d / "vendor" / "workflows" / "claude-review.yml")
            real_git = root / "a1d_real_git"
            real_git.mkdir()
            self._symlink_or_skip(a1d / ".git", real_git, links, is_dir=True)
            self._symlink_or_skip(a1d / ".github", "vendor", links, is_dir=True)
            a1d_abs = str(a1d / ".github" / "workflows" / "claude-review.yml")
            self._assert_checker([[a1d_abs]], a1d, other_tmp, 1)
            self._assert_checker([[a1d_abs]], fs_root, other_tmp, 1)
        finally:
            self._rmtree_safe(root, links)

    def test_absolute_path_under_cwd_or_symlinked_tmpdir_checks_links(self) -> None:
        # N-1 (A1c): an absolute path under CWD or a symlinked TMPDIR must check links strictly below that anchor at
        # least as strictly as the matching relative call, while a plain file directly under a symlinked TMPDIR passes.
        root = Path(tempfile.mkdtemp(prefix="fdev-a1c-"))
        links: list[Path] = []
        try:
            other_tmp = root / "other_tmp"
            other_tmp.mkdir()
            box_repo = root / "box" / "real_repo"
            (box_repo / ".git").mkdir(parents=True)
            (box_repo / ".github" / "workflows").mkdir(parents=True)
            self._write_workflow(box_repo / ".github" / "workflows" / "claude-review.yml")
            (box_repo / ".github" / "claude-review-config.json").write_bytes(CONFIG_OK)

            work = root / "work"
            work.mkdir()
            self._symlink_or_skip(work / "sub", root / "box", links, is_dir=True)
            sub_wf = work / "sub" / "real_repo" / ".github" / "workflows" / "claude-review.yml"
            sub_cfg = work / "sub" / "real_repo" / ".github" / "claude-review-config.json"
            self._assert_checker(
                [["sub/real_repo/.github/workflows/claude-review.yml"], [str(sub_wf)],
                 ["--config", "sub/real_repo/.github/claude-review-config.json"], ["--config", str(sub_cfg)]],
                work, other_tmp, 1, "link",
            )

            # Simulated macOS /var -> /private/var via symlinked TMPDIR: plain file passes; symlink subdir with .git fails.
            real_tmp = root / "real_var_tmp"
            (real_tmp / "other" / "workflows").mkdir(parents=True)
            self._write_workflow(real_tmp / "w.yml")
            (real_tmp / "other" / "workflows" / ".git").write_text("gitdir: /nowhere\n", encoding="utf-8")
            self._write_workflow(real_tmp / "other" / "workflows" / "w.yml")
            self._symlink_or_skip(real_tmp / "bad_sub", real_tmp / "other", links, is_dir=True)
            var_tmp = root / "var_tmp"
            self._symlink_or_skip(var_tmp, real_tmp, links, is_dir=True)
            self._assert_checker([[str(var_tmp / "w.yml")]], root, var_tmp, 0)
            self._assert_checker([[str(var_tmp / "bad_sub" / "workflows" / "w.yml")]], root, var_tmp, 1, "link")
        finally:
            self._rmtree_safe(root, links)

    @unittest.skipUnless(os.name == "nt", "Windows NTFS junctions exist only on Windows")
    def test_windows_anchor_search_stops_at_junctions(self) -> None:
        # N-1 (Win_A1a, Win_A1b): the anchor search must stop at an NTFS junction even when a folder below it holds .git.
        root = Path(tempfile.mkdtemp(prefix="fdev-wina1-"))
        links: list[Path] = []
        try:
            other_tmp = root / "other_tmp"
            other_tmp.mkdir()
            fs_root = Path(root.anchor)

            outside = root / "outside"
            (outside / "workflows").mkdir(parents=True)
            (outside / "workflows" / ".git").write_text("gitdir: /nowhere\n", encoding="utf-8")
            self._write_workflow(outside / "workflows" / "claude-review.yml")

            # Win_A1a: unpacked tree, .github junction -> outside with workflows\.git file.
            a1a = root / "a1a_unpacked"
            a1a.mkdir()
            self._make_junction(a1a / ".github", outside)
            links.append(a1a / ".github")
            a1a_abs = str(a1a / ".github" / "workflows" / "claude-review.yml")
            self._assert_checker([[a1a_abs]], a1a, other_tmp, 1, "link")
            self._assert_checker([[a1a_abs]], fs_root, other_tmp, 1, "link")

            # Win_A1b: real repo with .git dir, .github junction -> outside, accessed through root junction.
            a1b_real = root / "a1b_real"
            (a1b_real / ".git").mkdir(parents=True)
            self._make_junction(a1b_real / ".github", outside)
            links.append(a1b_real / ".github")
            a1b_link = root / "a1b_junc_root"
            self._make_junction(a1b_link, a1b_real)
            links.append(a1b_link)
            a1b_abs = str(a1b_link / ".github" / "workflows" / "claude-review.yml")
            self._assert_checker([[a1b_abs]], a1b_link, other_tmp, 1, "link")
            self._assert_checker([[a1b_abs]], fs_root, other_tmp, 1, "link")
        finally:
            self._rmtree_safe(root, links)

    def test_git_submodule_on_checked_path_is_refused(self) -> None:
        # C-1 ((a), (a'), (b)): a git submodule (gitlink mode 160000) at .github/workflows, at .github, or reached
        # through a symlink + root link brings content from outside the repo's commit and must be refused (exit 1).
        git_bin = shutil.which("git")
        if git_bin is None:
            self.skipTest("git is not installed")
        root = Path(tempfile.mkdtemp(prefix="fdev-c1-"))
        links: list[Path] = []
        try:
            home = root / "home"
            hooks_dir = root / "empty_hooks"
            home.mkdir()
            hooks_dir.mkdir()
            fs_root = Path(root.anchor)

            # Local submodule sources: S (workflow at root) and S2 (.github content: workflows/ + config).
            sub_wf = root / "S"
            self._init_local_repo(git_bin, sub_wf, {"claude-review.yml": _WORKFLOW_FIXTURE}, home, hooks_dir)
            sub_gh = root / "S2"
            self._init_local_repo(
                git_bin, sub_gh,
                {"workflows/claude-review.yml": _WORKFLOW_FIXTURE, "claude-review-config.json": CONFIG_OK},
                home, hooks_dir,
            )

            # (a) Gitlink at .github/workflows, cloned recursively.
            r1 = root / "R1"
            self._init_local_repo(git_bin, r1, {"README": b"r1\n"}, home, hooks_dir)
            self._run_git(git_bin, ["submodule", "--quiet", "add", str(sub_wf), ".github/workflows"], r1, home, hooks_dir)
            self._run_git(git_bin, ["commit", "-qm", "sub"], r1, home, hooks_dir)
            clone1 = root / "clone1"
            self._run_git(git_bin, ["clone", "-q", "--recurse-submodules", str(r1), str(clone1)], root, home, hooks_dir)
            self._assert_checker(
                [[".github/workflows/claude-review.yml"], [str(clone1 / ".github" / "workflows" / "claude-review.yml")]],
                clone1, home, 1,
            )
            self._assert_checker([[str(clone1 / ".github" / "workflows" / "claude-review.yml")]], fs_root, home, 1)

            # (a') Gitlink at .github, cloned recursively (workflow and --config).
            r2 = root / "R2"
            self._init_local_repo(git_bin, r2, {"README": b"r2\n"}, home, hooks_dir)
            self._run_git(git_bin, ["submodule", "--quiet", "add", str(sub_gh), ".github"], r2, home, hooks_dir)
            self._run_git(git_bin, ["commit", "-qm", "sub"], r2, home, hooks_dir)
            clone2 = root / "clone2"
            self._run_git(git_bin, ["clone", "-q", "--recurse-submodules", str(r2), str(clone2)], root, home, hooks_dir)
            self._assert_checker(
                [[".github/workflows/claude-review.yml"], ["--config", ".github/claude-review-config.json"],
                 [str(clone2 / ".github" / "workflows" / "claude-review.yml")],
                 ["--config", str(clone2 / ".github" / "claude-review-config.json")]],
                clone2, home, 1,
            )
            self._assert_checker(
                [[str(clone2 / ".github" / "workflows" / "claude-review.yml")],
                 ["--config", str(clone2 / ".github" / "claude-review-config.json")]],
                fs_root, home, 1,
            )
            wf2 = str(clone2 / ".github" / "workflows" / "claude-review.yml")
            self._assert_checker([["workflows/claude-review.yml"], [wf2], ["--config", "claude-review-config.json"]], clone2 / ".github", root, 1, "a git repository or submodule")
            self._assert_checker([["claude-review.yml"]], clone2 / ".github" / "workflows", root, 1, "a git repository or submodule")

            # (b) Committed .github -> sub symlink + submodule at sub/workflows, accessed via link at repo root.
            r3 = root / "R3"
            self._init_local_repo(git_bin, r3, {"README": b"r3\n"}, home, hooks_dir)
            self._run_git(git_bin, ["submodule", "--quiet", "add", str(sub_wf), "sub/workflows"], r3, home, hooks_dir)
            self._symlink_or_skip(r3 / ".github", "sub", links, is_dir=True)
            self._run_git(git_bin, ["-c", "core.symlinks=true", "add", ".github"], r3, home, hooks_dir)
            self._run_git(git_bin, ["commit", "-qm", "link"], r3, home, hooks_dir)
            clone3 = root / "clone3"
            self._run_git(git_bin, ["-c", "core.symlinks=true", "clone", "-q", "--recurse-submodules", str(r3), str(clone3)], root, home, hooks_dir)
            links.append(clone3 / ".github")
            cur3 = root / "cur3"
            self._symlink_or_skip(cur3, clone3, links, is_dir=True)
            self._assert_checker([[".github/workflows/claude-review.yml"]], clone3, home, 1)
            self._assert_checker(
                [[str(clone3 / ".github" / "workflows" / "claude-review.yml")],
                 [str(cur3 / ".github" / "workflows" / "claude-review.yml")]],
                fs_root, home, 1,
            )
        finally:
            self._rmtree_safe(root, links)

    def test_nul_byte_in_path_is_a_clear_error(self) -> None:
        # N-2: embedded NUL in the leaf or in a parent must exit 2 with fixed text (no traceback, no fd leak).
        with tempfile.TemporaryDirectory() as tmp:
            sep = "\\" if os.name == "nt" else "/"
            abs_parent = f"{Path(tmp).anchor}a\x00b{sep}c"
            existing_parent = f"{tmp}{sep}a\x00b{sep}c"
            cases = [Path("a\x00b"), Path(f"a\x00b{sep}c"), Path(abs_parent), Path(existing_parent)]
            fd_dir = Path("/proc/self/fd") if os.name == "posix" and Path("/proc/self/fd").is_dir() else None
            before_fds = len(os.listdir(fd_dir)) if fd_dir is not None else None
            for target in cases:
                with self.subTest(f"check({target!r})"):
                    code_wf, msgs_wf = check(target)
                    self.assertEqual(code_wf, 2, msgs_wf)
                    self.assertEqual(msgs_wf, ["the workflow can't be read"])
                with self.subTest(f"check_config({target!r})"):
                    code_cfg, msgs_cfg = check_config(target)
                    self.assertEqual(code_cfg, 2, msgs_cfg)
                    self.assertEqual(msgs_cfg, ["the review config can't be read"])
            if fd_dir is not None and before_fds is not None:
                self.assertEqual(len(os.listdir(fd_dir)), before_fds, "embedded NUL leaked an open file descriptor")

    def test_plain_repo_checked_from_parent_folder_passes(self) -> None:
        # N-3: checking a plain git repo from a non-git folder above it (or when CWD == TMPDIR) must step down to
        # the repo's plain .git root rather than refusing the repo's own .git as nested.
        git_bin = shutil.which("git")
        if git_bin is None:
            self.skipTest("git is not installed")
        root = Path(tempfile.mkdtemp(prefix="fdev-n3-"))
        try:
            home = root / "home"
            hooks_dir = root / "empty_hooks"
            parent = root / "parent"
            home.mkdir()
            hooks_dir.mkdir()
            parent.mkdir()
            repo = parent / "repo"
            self._init_local_repo(
                git_bin,
                repo,
                {".github/workflows/claude-review.yml": _WORKFLOW_FIXTURE, ".github/claude-review-config.json": CONFIG_OK},
                home,
                hooks_dir,
            )
            wf_abs = str(repo / ".github" / "workflows" / "claude-review.yml")
            cfg_abs = str(repo / ".github" / "claude-review-config.json")
            self._assert_checker(
                [
                    [wf_abs],
                    ["--config", cfg_abs],
                    ["repo/.github/workflows/claude-review.yml"],
                    ["--config", "repo/.github/claude-review-config.json"],
                ],
                parent,
                home,
                0,
            )
            self._assert_checker([[wf_abs], ["--config", cfg_abs]], parent, parent, 0)
        finally:
            self._rmtree_safe(root, [])

    def test_linked_worktree_checked_from_outside(self) -> None:
        git_bin = shutil.which("git")
        if git_bin is None:
            self.skipTest("git is not installed")
        root = Path(tempfile.mkdtemp(prefix="fdev-wt-"))
        try:
            home, hooks = root / "home", root / "hooks"
            home.mkdir()
            hooks.mkdir()
            repo, wt, forged = root / "repo", root / "wt", root / "forged"
            workflow = ".github/workflows/claude-review.yml"
            self._init_local_repo(git_bin, repo, {workflow: _WORKFLOW_FIXTURE}, home, hooks)
            self._run_git(git_bin, ["worktree", "add", "-q", "--detach", str(wt)], repo, home, hooks)
            # A copy names real worktree metadata, but its back-pointer still names the original.
            shutil.copytree(wt, forged)
            self._assert_checker([[str(forged / workflow)]], root, home, 1, "submodule")
            self._assert_checker([[str(wt / workflow)], [f"wt/{workflow}"]], root, home, 0, "ok:")
        finally:
            self._rmtree_safe(root, [])

    def test_submodule_or_link_inside_repo_is_refused_from_parent_folder(self) -> None:
        # N-3 guard: stepping down from a non-git parent to a repo's plain .git must still refuse a submodule or a
        # .github link inside that repo for both absolute and relative calls from the parent folder.
        git_bin = shutil.which("git")
        if git_bin is None:
            self.skipTest("git is not installed")
        root = Path(tempfile.mkdtemp(prefix="fdev-n3-guard-"))
        links: list[Path] = []
        try:
            home, hooks_dir, parent = root / "home", root / "empty_hooks", root / "parent"
            for folder in (home, hooks_dir, parent):
                folder.mkdir()

            sub_wf, src_sub, sub_repo = root / "sub_wf", root / "src_sub", parent / "sub_repo"
            self._init_local_repo(git_bin, sub_wf, {"claude-review.yml": _WORKFLOW_FIXTURE}, home, hooks_dir)
            self._init_local_repo(git_bin, src_sub, {"README": b"r\n"}, home, hooks_dir)
            self._run_git(git_bin, ["submodule", "--quiet", "add", str(sub_wf), ".github/workflows"], src_sub, home, hooks_dir)
            self._run_git(git_bin, ["commit", "-qm", "sub"], src_sub, home, hooks_dir)
            self._run_git(git_bin, ["clone", "-q", "--recurse-submodules", str(src_sub), str(sub_repo)], parent, home, hooks_dir)
            self._assert_checker(
                [[str(sub_repo / ".github" / "workflows" / "claude-review.yml")],
                 ["sub_repo/.github/workflows/claude-review.yml"]],
                parent, home, 1, "submodule",
            )

            outside, link_repo = root / "outside", parent / "link_repo"
            (outside / "workflows").mkdir(parents=True)
            self._write_workflow(outside / "workflows" / "claude-review.yml")
            (outside / "claude-review-config.json").write_bytes(CONFIG_OK)
            self._init_local_repo(git_bin, link_repo, {"README": b"r\n"}, home, hooks_dir)
            if os.name == "nt":
                self._make_junction(link_repo / ".github", outside)
                links.append(link_repo / ".github")
            else:
                self._symlink_or_skip(link_repo / ".github", outside, links, is_dir=True)
            self._assert_checker(
                [[str(link_repo / ".github" / "workflows" / "claude-review.yml")],
                 ["--config", str(link_repo / ".github" / "claude-review-config.json")],
                 ["link_repo/.github/workflows/claude-review.yml"],
                 ["--config", "link_repo/.github/claude-review-config.json"]],
                parent, home, 1, "link",
            )
        finally:
            self._rmtree_safe(root, links)

    def test_submodule_refused_from_inner_subdir_and_worktree(self) -> None:
        # C-1 regression (R3): stepping down from a plain subfolder inside a repo or linked worktree must not anchor
        # at a submodule below it (cases 1, 2, and 3: CWD=.github, real git worktree, and packages/app/.github).
        git_bin = shutil.which("git")
        if git_bin is None:
            self.skipTest("git is not installed")
        root = Path(tempfile.mkdtemp(prefix="fdev-c1-r3-sub-"))
        try:
            home, hooks_dir = root / "home", root / "empty_hooks"
            home.mkdir()
            hooks_dir.mkdir()
            sub_wf, sub_gh = root / "sub_wf", root / "sub_gh"
            self._init_local_repo(git_bin, sub_wf, {"claude-review.yml": _WORKFLOW_FIXTURE}, home, hooks_dir)
            self._init_local_repo(
                git_bin, sub_gh,
                {"workflows/claude-review.yml": _WORKFLOW_FIXTURE, "claude-review-config.json": CONFIG_OK},
                home, hooks_dir,
            )

            src1, clone1, wt1 = root / "src1", root / "clone1", root / "wt1"
            self._init_local_repo(git_bin, src1, {"README": b"r1\n"}, home, hooks_dir)
            self._add_local_submodule(git_bin, sub_wf, ".github/workflows", src1, home, hooks_dir)
            self._run_git(git_bin, ["commit", "-qm", "sub"], src1, home, hooks_dir)
            self._run_git(git_bin, ["clone", "-q", "--recurse-submodules", str(src1), str(clone1)], root, home, hooks_dir)
            self._run_git(git_bin, ["worktree", "add", "-q", str(wt1), "-b", "wt-sub"], clone1, home, hooks_dir)
            self._run_git(git_bin, ["submodule", "--quiet", "update", "--init"], wt1, home, hooks_dir)
            for tree in (clone1, wt1):
                wf = tree / ".github" / "workflows" / "claude-review.yml"
                self._assert_checker([[str(wf)]], root, home, 1, "a git repository or submodule")
                cases, root_cases = [["workflows/claude-review.yml"], [str(wf)]], [["claude-review.yml"], [str(wf)]]
                if os.name == "nt":
                    cases.append([wf.drive + r"workflows\claude-review.yml"])
                    root_cases.append([wf.drive + "claude-review.yml"])
                self._assert_checker(cases, tree / ".github", root, 1, "a git repository or submodule")
                self._assert_checker(root_cases, tree / ".github" / "workflows", root, 1, "a git repository or submodule")

            src3, clone3 = root / "src3", root / "clone3"
            self._init_local_repo(git_bin, src3, {"README": b"r3\n"}, home, hooks_dir)
            self._add_local_submodule(git_bin, sub_gh, "packages/app/.github", src3, home, hooks_dir)
            self._run_git(git_bin, ["commit", "-qm", "sub"], src3, home, hooks_dir)
            self._run_git(git_bin, ["clone", "-q", "--recurse-submodules", str(src3), str(clone3)], root, home, hooks_dir)
            wf3 = clone3 / "packages" / "app" / ".github" / "workflows" / "claude-review.yml"
            self._assert_checker([["app/.github/workflows/claude-review.yml"], [str(wf3)]], clone3 / "packages", root, 1, "a git repository or submodule")
            self._assert_checker([["workflows/claude-review.yml"], [str(wf3)], ["--config", "claude-review-config.json"]], clone3 / "packages" / "app" / ".github", root, 1, "a git repository or submodule")
            self._assert_checker([["claude-review.yml"], [str(wf3)]], clone3 / "packages" / "app" / ".github" / "workflows", root, 1, "a git repository or submodule")
        finally:
            self._rmtree_safe(root, [])

    def test_submodule_refused_in_separate_git_dir_worktree(self) -> None:
        # C-1 regression (R3, case 4): a separate-git-dir work tree has no root .git entry, so step-down must not
        # anchor at a populated submodule's .git file at .github/workflows from either the work-tree root or parent.
        git_bin = shutil.which("git")
        if git_bin is None:
            self.skipTest("git is not installed")
        root = Path(tempfile.mkdtemp(prefix="fdev-c1-r3-sep-"))
        try:
            home, hooks_dir, parent = root / "home", root / "empty_hooks", root / "parent"
            for folder in (home, hooks_dir, parent):
                folder.mkdir()
            sub_wf, src, bare, wt = root / "sub_wf", root / "src", parent / "bare.git", parent / "wt"
            self._init_local_repo(git_bin, sub_wf, {"claude-review.yml": _WORKFLOW_FIXTURE}, home, hooks_dir)
            self._init_local_repo(git_bin, src, {"README": b"r4\n"}, home, hooks_dir)
            self._add_local_submodule(git_bin, sub_wf, ".github/workflows", src, home, hooks_dir)
            self._run_git(git_bin, ["commit", "-qm", "sub"], src, home, hooks_dir)
            self._run_git(git_bin, ["clone", "-q", "--bare", str(src), str(bare)], parent, home, hooks_dir)
            wt.mkdir()
            gd = ["--git-dir", str(bare), "--work-tree", str(wt)]
            self._run_git(git_bin, [*gd, "config", "core.bare", "false"], wt, home, hooks_dir)
            self._run_git(git_bin, [*gd, "checkout", "-q", "-f", "main"], wt, home, hooks_dir)
            self._run_git(
                git_bin, ["submodule", "--quiet", "update", "--init"], wt, home, hooks_dir,
                extra_env={"GIT_DIR": str(bare), "GIT_WORK_TREE": str(wt)},
            )
            self.assertFalse(os.path.lexists(wt / ".git"))
            self.assertTrue((wt / ".github" / "workflows" / ".git").is_file())
            wf = wt / ".github" / "workflows" / "claude-review.yml"
            self._assert_checker(
                [[".github/workflows/claude-review.yml"], [str(wf)]],
                wt, root, 1, "a git repository or submodule",
            )
            self._assert_checker(
                [["wt/.github/workflows/claude-review.yml"], [str(wf)]],
                parent, root, 1, "a git repository or submodule",
            )
        finally:
            self._rmtree_safe(root, [])

    def test_the_exclusion_steps_come_before_the_session(self) -> None:
        # The excluded paths must leave the checkout, and a change that touches one must stop the job, before the
        # change is fetched or the session starts; a step that could run after a stop at the gate is refused too.
        results, err = _run_exclusion_order_checks(self._check_wf)
        if err is not None:
            self.fail(err)
        for label, problem in results:
            with self.subTest(label):
                if problem is not None:
                    self.fail(problem)


@unittest.skipUnless(STEPS_RUN, STEPS_SKIP)
class CoverageTest(unittest.TestCase):
    """The fetch step records a coverage gap, and the check step won't let an APPROVE through it."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="claude-review-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.stub = self.tmp / "stub"
        (self.stub / "blobs").mkdir(parents=True)
        self.bin = self.tmp / "bin"
        self.bin.mkdir()
        gh = self.bin / "gh"
        gh.write_text(STUB_GH, encoding="utf-8")
        gh.chmod(0o755)
        if TOOL_ENV_ERROR:
            self.fail(TOOL_ENV_ERROR)
        if BASH is None or JQ is None:
            self.skipTest(STEPS_SKIP)
        # Expose only the resolved bash and jq via exec launchers so tools outside /usr/bin and /bin work
        # (including shell launchers that look up siblings via $0) without leaking caller PATH.
        self.tools = self.tmp / "tools"
        self.tools.mkdir()
        _write_exec_launcher(self.tools / "bash", BASH)
        _write_exec_launcher(self.tools / "jq", JQ)
        if STAT is not None:  # CLAUDE_REVIEW_STAT: ahead of /usr/bin's stat on the steps' PATH
            _write_exec_launcher(self.tools / "stat", STAT)
        self.ctx = self.tmp / "ctx" / "claude-review"
        self.wf = _workflow()

    def _env(self, **extra: str) -> dict[str, str]:
        env = {
            "PATH": f"{self.bin}:{self.tools}:/usr/bin:/bin",
            "HOME": str(self.tmp),
            "STUB": str(self.stub),
            "GITHUB_REPOSITORY": "example/repo",
            "GITHUB_OUTPUT": str(self.tmp / "github_output"),
            "CONTEXT_DIR": str(self.ctx),
            "TMPDIR": str(self.tmp),
        }
        env.update(extra)
        return env

    def _run(self, script: str, env: dict[str, str], timeout: int = 300, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
        if BASH is None:
            self.skipTest(STEPS_SKIP)
        # Checked where bash first runs, after the test has read the workflow, so a workflow that can't be read
        # still fails with its own message.
        problem = _step_tools_problem(BASH, self.tools)
        if problem:
            self.fail(problem)
        path = self.tmp / "step.sh"
        path.write_text(script, encoding="utf-8")
        (self.tmp / "github_output").write_text("", encoding="utf-8")
        return subprocess.run(  # nosec B603 - fixed argv
            [BASH, "--noprofile", "--norc", "-e", str(path)], env=env, cwd=cwd or self.tmp,
            capture_output=True, text=True, timeout=timeout, check=False)

    def _fetch(self, changed_files: Any, listed: int, head: str = HEAD, extra: list[dict[str, Any]] | None = None,
               diff_omits: int = 0, diff_edit: Callable[[str], str] | None = None, trees: str = "whole",
               diff_bytes: Callable[[bytes], bytes] | None = None, run_step: bool = True) -> None:
        # Removed files carry no diff text here, as a removed binary would; a removed file needs none.
        files = [{"filename": "src/a.txt", "status": "modified", "sha": "a" * 40, "additions": 1, "deletions": 0, "changes": 1, "patch": "@@ -1 +1 @@\n-y\n+x"}]
        files += [{"filename": f"gone/{i}.txt", "status": "removed", "sha": None, "additions": 0, "deletions": 1, "changes": 1}
                  for i in range(listed - 1)]
        files += extra or []
        (self.stub / "compare.json").write_text(json.dumps({"files": files, "merge_base_commit": {"sha": BASE}}), encoding="utf-8")
        # The trees the modes come from: base paths (previous names for renames) and head paths, with any _base_mode
        # or _head_mode the case gives. trees="cut" marks them truncated; "missing" leaves them unreadable.
        (self.stub / "trees").mkdir(exist_ok=True)
        base_tree = [{"path": f.get("previous_filename") or f["filename"], "mode": f.get("_base_mode", "100644"), "type": "blob"}
                     for f in files if f["status"] != "added"]
        head_tree = [{"path": f["filename"], "mode": f.get("_head_mode", "100644"), "type": "blob"} for f in files if f["status"] != "removed"]
        for sha, tree in ((BASE, base_tree), (HEAD, head_tree)):
            target = self.stub / "trees" / f"{sha}.json"
            if trees == "missing":
                target.unlink(missing_ok=True)
            else:
                target.write_text(json.dumps({"sha": sha, "tree": tree, "truncated": trees == "cut"}), encoding="utf-8")
        # One section per file, with a hunk holding as many added and removed lines as the compare data counts.
        diff = "".join(f"diff --git a/{f['filename']} b/{f['filename']}\n--- a/{f['filename']}\n+++ b/{f['filename']}\n"
                       + ("@@ -1 +1 @@\n" + "-x\n" * f["deletions"] + "+x\n" * f["additions"] if f["additions"] or f["deletions"] else "")
                       for f in files[:len(files) - diff_omits])
        if diff_edit is not None:
            diff = diff_edit(diff)
        (self.stub / "pr.diff").write_text(diff, encoding="utf-8")
        if diff_bytes is not None:
            (self.stub / "pr.diff").write_bytes(diff_bytes((self.stub / "pr.diff").read_bytes()))
        (self.stub / "blobs" / ("a" * 40)).write_text("x\n", encoding="utf-8")
        pr = {"number": 7, "title": "t", "body": "b", "user": {"login": "someone"}, "draft": False,
              "changed_files": changed_files, "state": "open", "base": {"ref": "main", "sha": BASE}, "head": {"ref": "f", "sha": head}}
        (self.stub / "pr.json").write_text(json.dumps(pr), encoding="utf-8")
        if not run_step:
            return
        run = self._run(_step(self.wf, "review", "Fetch the change"),
                        self._env(GH_TOKEN="dummy", PR="7", HEAD_SHA=HEAD, BASE_SHA=BASE))
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)

    def _transcript(self, result: Any = None, read_files_json: bool | str = False, diff: bool | str | list[str] = True,
                    copies: list[str] | None = None, extra: list[dict[str, Any]] | None = None) -> Path:
        """The session's transcript, ending in its result message, which carries the structured result. It reads
        pr.diff (diff=True: the whole file, numbered as the Read tool shows it; a string: that text), then each head copy
        named in copies (None: every copy under head/). With read_files_json, it reads files.json too: True returns the
        whole file numbered as the Read tool shows it, and a string is returned as it is."""
        ctx = str(self.ctx)

        def numbered(path: Path) -> str:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines() if path.exists() else []
            return "\n".join(f"{n:6}\t{line}" for n, line in enumerate(lines, start=1))

        def read(n: int, path: str, out: str) -> list[dict[str, Any]]:
            return [{"type": "assistant", "message": {"content": [{"type": "tool_use", "id": f"t{n}", "name": "Read", "input": {"file_path": path}}]}},
                    {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": f"t{n}", "content": out}]}}]

        shown = read_files_json
        if shown is True:
            shown = numbered(self.ctx / "files.json")
        if copies is None:
            head = self.ctx / "head"
            copies = sorted(p.relative_to(head).as_posix() for p in head.rglob("*") if p.is_file()) if head.is_dir() else []
        events: list[dict[str, Any]] = [{"type": "system", "subtype": "init", "tools": ["Read", "Grep", "Glob", "StructuredOutput"],
                                         "mcp_servers": [], "permissionMode": "default"}]
        pages = [numbered(self.ctx / "pr.diff")] if diff is True else diff if isinstance(diff, list) else [str(diff)]
        for n, page in enumerate(pages, start=100):
            events += read(n, f"{ctx}/pr.diff", page)
        if shown is not False:
            events += read(2, f"{ctx}/files.json", shown)
        for n, rel in enumerate(copies, start=10):
            events += read(n, f"{ctx}/head/{rel}", numbered(self.ctx / "head" / rel))
        events += extra or []
        events.append({"type": "assistant", "message": {"content": [{"type": "tool_use", "id": "t3", "name": "StructuredOutput", "input": {}}]}})
        if result is not None:
            events.append({"type": "result", "subtype": "success", "is_error": False, "structured_output": result})
        path = self.tmp / "transcript.json"
        path.write_text(json.dumps(events), encoding="utf-8")
        return path

    def _check(self, verdict: str) -> dict[str, Any]:
        result = {"verdict": verdict, "summary": "Looks fine.", "coverage": "Read everything supplied.", "findings": []}
        run = self._run(_step(self.wf, "review", "check"),
                        self._env(EXEC_FILE=str(self._transcript(result)), CLAUDE_TOKEN="dummy-claude-token"))
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        out = (self.tmp / "github_output").read_text(encoding="utf-8").splitlines()
        return json.loads(out[1])

    def _assert_blocked(self, why: str) -> None:
        self.assertTrue((self.ctx / "coverage-gap").exists(), "the fetch step recorded no coverage gap")
        posted = self._check("APPROVE")
        self.assertEqual(posted["verdict"], "BLOCK")
        self.assertTrue(posted["coverage"].startswith("Not approved: " + why), posted["coverage"])

    def test_a_list_short_of_the_pull_requests_count_blocks_an_approve(self) -> None:
        self._fetch(changed_files=5, listed=3)
        self._assert_blocked("The compare API listed 3 changed files and the pull request reports 5")

    def test_a_list_longer_than_the_count_blocks_an_approve(self) -> None:
        self._fetch(changed_files=2, listed=3)
        self._assert_blocked("The compare API listed 3 changed files and the pull request reports 2")

    def test_a_list_at_the_300_file_cap_blocks_an_approve(self) -> None:
        self._fetch(changed_files=300, listed=300)
        self._assert_blocked("The compare API listed 300 changed files, its limit")

    def test_an_unusable_count_blocks_an_approve(self) -> None:
        for count in (None, "1", -1, 1.5, 99999999999999999999):
            with self.subTest(count=count):
                self._fetch(changed_files=count, listed=1)
                self._assert_blocked("The pull request reported no usable count" if count != 99999999999999999999 else "The compare API listed 1 changed files and the pull request reports")

    def test_a_moved_pull_request_blocks_an_approve(self) -> None:
        self._fetch(changed_files=1, listed=1, head="3" * 40)
        self._assert_blocked("The pull request moved after the review pinned its head and base")

    def test_an_empty_pr_lookup_stops_the_fetch(self) -> None:
        self._fetch(changed_files=1, listed=1)
        (self.stub / "pr.json").write_text("", encoding="utf-8")
        run = self._run(_step(self.wf, "review", "Fetch the change"),
                        self._env(GH_TOKEN="dummy", PR="7", HEAD_SHA=HEAD, BASE_SHA=BASE))
        self.assertNotEqual(run.returncode, 0, "the fetch step went on with no PR object")
        self.assertIn("did not return one PR object", run.stdout + run.stderr)

    def test_fetch_refuses_raw_nul_bytes_in_pr_json(self) -> None:
        self._fetch(changed_files=1, listed=1, run_step=False)
        lookup = self.stub / "pr.json"
        good = lookup.read_bytes()
        for label, raw in (
            ("before JSON", b"\x00" + good),
            ("inside a string", good.replace(b"someone", b"some\x00one")),
            ("after JSON", good + b"\x00"),
            ("invalid UTF-8 inside a string", good.replace(b"someone", b"some\xffone")),
            ("invalid UTF-8 after JSON", good + b"\xff"),
        ):
            with self.subTest(label):
                lookup.write_bytes(raw)
                run = self._run(_step(self.wf, "review", "Fetch the change"),
                                self._env(GH_TOKEN="dummy", PR="7", HEAD_SHA=HEAD, BASE_SHA=BASE))
                self.assertNotEqual(run.returncode, 0, "the fetch step accepted malformed PR JSON")
                self.assertIn("did not return one PR object", run.stdout)
                self.assertFalse((self.ctx / "pr.json").exists())

    def test_fetch_does_not_normalize_nul_in_compare_fields(self) -> None:
        self._fetch(changed_files=1, listed=1, run_step=False)
        lookup = self.stub / "compare.json"
        good = lookup.read_bytes()
        reads = self.stub / "blob-reads"
        copy_path = self.ctx / "head/src/a.txt"
        step = _step(self.wf, "review", "Fetch the change")
        env = self._env(GH_TOKEN="dummy", PR="7", HEAD_SHA=HEAD, BASE_SHA=BASE)

        def fetch(merge_base: str = BASE, **fields: Any) -> None:
            compare = json.loads(good)
            compare["merge_base_commit"]["sha"] = merge_base
            compare["files"][0].update(fields)
            lookup.write_text(json.dumps(compare), encoding="utf-8")
            reads.write_text("", encoding="utf-8")
            run = self._run(step, env)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)

        with self.subTest("status with a valid blob"):
            fetch(status="rem\x00oved")
            self.assertTrue(copy_path.is_file(), "a malformed status hid the head copy")
            self.assertEqual(copy_path.read_bytes(), b"x\n")
            self.assertFalse((self.ctx / "coverage-gap").exists())

        with self.subTest("merge base"):
            fetch(merge_base=BASE[:20] + "\x00" + BASE[20:])
            self._assert_blocked("The file modes of the change could not be read in full")

        for label, fields in (
            ("status without a blob", {"status": "rem\x00oved", "sha": None}),
            ("blob", {"sha": "a" * 20 + "\x00" + "a" * 20}),
            ("non-string filename", {"filename": None}),
        ):
            with self.subTest(label):
                fetch(**fields)
                self.assertEqual(reads.read_bytes(), b"", "the fetch step requested a blob")
                self.assertFalse(copy_path.exists())
                self._assert_blocked("1 of the changed files were not in view")

        for label, raw in (
            ("raw NUL", good.replace(b"modified", b"mod\x00ified")),
            ("raw NUL after JSON", good + b"\x00"),
            ("invalid UTF-8", good.replace(b"modified", b"mod\xffified")),
        ):
            with self.subTest(label):
                lookup.write_bytes(raw)
                run = self._run(step, env)
                self.assertNotEqual(run.returncode, 0, "the fetch step accepted malformed compare JSON")
                self.assertFalse((self.ctx / "files.json").exists())
                self.assertIn("did not return one compare object", run.stdout)

    def test_bad_tree_bytes_block_approval(self) -> None:
        for side, sha in (("base", BASE), ("head", HEAD)):
            self._fetch(changed_files=1, listed=1, run_step=False)
            tree = self.stub / "trees" / f"{sha}.json"
            # An unrelated path leaves every changed file's mode readable even if jq replaces bad bytes.
            doc = json.loads(tree.read_bytes())
            doc["tree"].append({"path": "café", "mode": "100644", "type": "blob"})
            good = json.dumps(doc, ensure_ascii=False).encode()
            for label, raw in (
                ("valid UTF-8", good),
                ("raw NUL after JSON", good + b"\x00"),
                ("invalid UTF-8", good.replace("é".encode(), b"\xff")),
            ):
                with self.subTest(tree=side, case=label):
                    tree.write_bytes(raw)
                    run = self._run(_step(self.wf, "review", "Fetch the change"),
                                    self._env(GH_TOKEN="dummy", PR="7", HEAD_SHA=HEAD, BASE_SHA=BASE))
                    self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
                    if raw == good:
                        self.assertEqual(self._check("APPROVE")["verdict"], "APPROVE")
                    else:
                        self._assert_blocked("The file modes of the change could not be read in full")

    def test_a_complete_list_keeps_the_approve(self) -> None:
        self._fetch(changed_files=4, listed=4)
        self.assertFalse((self.ctx / "coverage-gap").exists())
        posted = self._check("APPROVE")
        self.assertEqual(posted["verdict"], "APPROVE")
        self.assertEqual(posted["coverage"], "Read everything supplied.")

    def test_a_block_stays_a_block_with_its_own_coverage_line(self) -> None:
        self._fetch(changed_files=5, listed=3)
        posted = self._check("BLOCK")
        self.assertEqual(posted["verdict"], "BLOCK")
        self.assertEqual(posted["coverage"], "Read everything supplied.")

    def test_a_diff_that_leaves_out_a_listed_file_blocks_an_approve(self) -> None:
        # A diff that downloaded without error but names fewer files than the list is missing part of the change.
        self._fetch(changed_files=3, listed=3, diff_omits=1)
        self._assert_blocked("pr.diff has 2 file sections")

    def test_a_diff_that_lost_lines_blocks_an_approve(self) -> None:
        # Every header kept, but a hunk or a removed file's body is gone: the line counts no longer match.
        for label, edit in {"a modified file's hunk": lambda d: d.replace("@@ -1 +1 @@\n+x\n", "", 1),
                            "a removed file's body": lambda d: d.replace("@@ -1 +1 @@\n-x\n", "", 1)}.items():
            with self.subTest(label):
                self._fetch(changed_files=3, listed=3, diff_edit=edit)
                self._assert_blocked("pr.diff has 3 file sections")

    def test_a_diff_with_no_file_section_is_a_gap_not_a_failed_step(self) -> None:
        # A body that holds no "diff --git" line at all (an error page, say) must record a gap, not stop the step.
        self._fetch(changed_files=2, listed=2, diff_edit=lambda d: "<html>rate limited</html>\n\x00\n")
        self._assert_blocked("pr.diff has 0 file sections")

    def test_files_json_carries_each_files_modes(self) -> None:
        # A mode change has no lines, so the review learns of it from files.json, whatever the diff holds.
        (self.stub / "blobs" / ("e" * 40)).write_text("#!/bin/sh\n", encoding="utf-8")
        self._fetch(changed_files=2, listed=1, extra=[{"filename": "bin/run", "status": "modified", "sha": "e" * 40, "additions": 0, "deletions": 0,
                                                       "changes": 0, "_base_mode": "100644", "_head_mode": "100755"}],
                    diff_edit=lambda d: d.replace("diff --git a/bin/run b/bin/run\n--- a/bin/run\n+++ b/bin/run\n", "diff --git a/bin/run b/bin/run\n"))
        text = (self.ctx / "files.json").read_text(encoding="utf-8")
        modes = {f["filename"]: (f["base_mode"], f["head_mode"]) for f in json.loads(text)}
        self.assertEqual(modes["bin/run"], ("100644", "100755"))
        self.assertEqual(modes["src/a.txt"], ("100644", "100644"))
        # One file per line, each line the file's whole entry, so the check step can tell which lines a Read returned.
        rows = [line.rstrip(",") for line in text.splitlines()[1:-1]]
        self.assertEqual([json.loads(row) for row in rows], json.loads(text))

    def test_a_mode_change_needs_files_json_read(self) -> None:
        # When a file's mode changed, the verdict must follow successful Reads of files.json that returned that file's
        # line, which holds both modes: a Read of some other part of the file doesn't count.
        (self.stub / "blobs" / ("e" * 40)).write_text("#!/bin/sh\n", encoding="utf-8")
        self._fetch(changed_files=2, listed=1, extra=[{"filename": "bin/run", "status": "modified", "sha": "e" * 40, "additions": 0, "deletions": 0,
                                                       "changes": 0, "_base_mode": "100644", "_head_mode": "100755"}])
        self.assertFalse((self.ctx / "coverage-gap").exists())
        approve = {"verdict": "APPROVE", "summary": "s", "coverage": "c", "findings": []}
        run = self._run(_step(self.wf, "review", "check"), self._env(EXEC_FILE=str(self._transcript(approve)), CLAUDE_TOKEN="dummy-claude-token"))
        self.assertNotEqual(run.returncode, 0, "an APPROVE without reading files.json was accepted")
        self.assertIn("files.json", run.stdout + run.stderr)
        lines = (self.ctx / "files.json").read_text(encoding="utf-8").splitlines()
        partial = "\n".join(f"{n:6}\t{line}" for n, line in enumerate(lines, start=1) if "bin/run" not in line)
        run = self._run(_step(self.wf, "review", "check"), self._env(EXEC_FILE=str(self._transcript(approve, read_files_json=partial)), CLAUDE_TOKEN="dummy-claude-token"))
        self.assertNotEqual(run.returncode, 0, "an APPROVE after a Read of files.json that left out the changed file's line was accepted")
        self.assertIn("files.json", run.stdout + run.stderr)
        run = self._run(_step(self.wf, "review", "check"), self._env(EXEC_FILE=str(self._transcript(approve, read_files_json=True)), CLAUDE_TOKEN="dummy-claude-token"))
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)

    def test_fetch_malformed_previous_filename_is_a_coverage_gap(self) -> None:
        # Keep both trees valid. Change only the paths in the compare response.
        def fetch(status: str, previous: Any, filename: str = "src/new.txt") -> None:
            old = "src/old.txt" if status == "renamed" else None
            self._fetch(changed_files=2, listed=1, run_step=False, extra=[{
                "filename": "src/new.txt", "previous_filename": old, "status": status, "sha": "a" * 40,
                "additions": 0, "deletions": 0, "changes": 0, "_base_mode": "100644", "_head_mode": "100755",
            }])
            lookup = self.stub / "compare.json"
            compare = json.loads(lookup.read_text(encoding="utf-8"))
            compare["files"][1].update(previous_filename=previous, filename=filename)
            lookup.write_text(json.dumps(compare), encoding="utf-8")
            run = self._run(_step(self.wf, "review", "Fetch the change"),
                            self._env(GH_TOKEN="dummy", PR="7", HEAD_SHA=HEAD, BASE_SHA=BASE))
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)

        gap = self.ctx / "coverage-gap"
        for previous in (17, True, False, {}, [], ""):
            # False falls back to the new name on a rename. An empty string hides even an unchanged path.
            status = "renamed" if previous is False else "modified"
            with self.subTest(status=status, previous_filename=previous):
                fetch(status, previous)
                posted = self._check("APPROVE")
                self.assertEqual((gap.exists(), posted["verdict"]), (True, "BLOCK"))
                self.assertIn("The file modes of the change could not be read in full", gap.read_text(encoding="utf-8"))

        for previous, filename in (
            ("src/old\x00.txt", "src/new.txt"),
            ("src/old\n.txt", "src/new.txt"),
            ("src/missing.txt", "src/new.txt"),
            ("src/old.txt", "src/missing.txt"),
        ):
            with self.subTest(previous_filename=previous, filename=filename):
                fetch("renamed", previous, filename)
                files = json.loads((self.ctx / "files.json").read_text(encoding="utf-8"))
                posted = self._check("APPROVE")
                self.assertEqual((gap.exists(), posted["verdict"]), (True, "BLOCK"), files[1])
                self.assertIn("The file modes of the change could not be read in full", posted["coverage"])
                for entry in files:
                    self.assertNotIn("base_mode", entry)
                    self.assertNotIn("head_mode", entry)

        for status, previous in (("modified", None), ("renamed", "src/old.txt")):
            with self.subTest(status=status, previous_filename=previous):
                fetch(status, previous)
                self.assertFalse(gap.exists())
                entry = json.loads((self.ctx / "files.json").read_text(encoding="utf-8"))[1]
                self.assertEqual((entry["base_mode"], entry["head_mode"]), ("100644", "100755"))
                approve = {"verdict": "APPROVE", "summary": "s", "coverage": "c", "findings": []}
                run = self._run(_step(self.wf, "review", "check"),
                                self._env(EXEC_FILE=str(self._transcript(approve)), CLAUDE_TOKEN="dummy-claude-token"))
                self.assertNotEqual(run.returncode, 0, "an APPROVE without reading files.json was accepted")
                self.assertIn("files.json", run.stdout + run.stderr)

    def test_trees_that_cant_be_read_in_full_block_an_approve(self) -> None:
        for label in ("cut", "missing"):
            with self.subTest(label):
                shutil.rmtree(self.ctx, ignore_errors=True)
                self._fetch(changed_files=1, listed=1, trees=label)
                self._assert_blocked("The file modes of the change could not be read in full")

    def test_a_null_file_mode_is_a_gap_not_an_absent_path(self) -> None:
        # A tree entry whose mode is null (or not a mode at all) used to read as "this path doesn't exist", so a changed
        # file whose head mode was null and whose base mode wasn't showed no mode change and needed no files.json Read.
        for side, mode in (("_head_mode", None), ("_base_mode", None), ("_head_mode", 100755), ("_head_mode", "")):
            with self.subTest(side=side, mode=mode):
                shutil.rmtree(self.ctx, ignore_errors=True)
                (self.stub / "blobs" / ("e" * 40)).write_text("#!/bin/sh\n", encoding="utf-8")
                self._fetch(changed_files=2, listed=1, extra=[{"filename": "bin/run", "status": "modified", "sha": "e" * 40,
                                                               "additions": 0, "deletions": 0, "changes": 0, side: mode}])
                self._assert_blocked("The file modes of the change could not be read in full")

    def test_a_null_tree_entry_path_is_a_coverage_gap_not_a_crash(self) -> None:
        # A tree entry with a valid 6-octal mode and a null (or non-string) path used to pass the tree check and crash
        # jq's from_entries with exit 5 instead of recording a coverage gap.
        for tree_sha, bad_path in ((HEAD, None), (BASE, None), (HEAD, 123)):
            with self.subTest(tree="head" if tree_sha == HEAD else "base", path=bad_path):
                shutil.rmtree(self.ctx, ignore_errors=True)
                self._fetch(changed_files=1, listed=1, run_step=False)
                tree_file = self.stub / "trees" / f"{tree_sha}.json"
                doc = json.loads(tree_file.read_text(encoding="utf-8"))
                doc["tree"].append({"path": bad_path, "mode": "100644", "type": "blob", "sha": "c" * 40})
                tree_file.write_text(json.dumps(doc), encoding="utf-8")
                run = self._run(_step(self.wf, "review", "Fetch the change"),
                                self._env(GH_TOKEN="dummy", PR="7", HEAD_SHA=HEAD, BASE_SHA=BASE))
                self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
                self._assert_blocked("The file modes of the change could not be read in full")

    def test_an_empty_tree_entry_path_is_a_coverage_gap_and_blocks_approve(self) -> None:
        # A tree entry whose path is "" used to pass (.path | type == "string"), storing its mode under key "" and
        # leaving the changed file's mode empty so Check the review output accepted APPROVE without seeing the mode change.
        for label, trees_to_corrupt in (("base", (BASE,)), ("head", (HEAD,)), ("both", (BASE, HEAD))):
            with self.subTest(label):
                shutil.rmtree(self.ctx, ignore_errors=True)
                (self.stub / "blobs" / ("e" * 40)).write_text("#!/bin/sh\n", encoding="utf-8")
                self._fetch(
                    changed_files=2,
                    listed=1,
                    extra=[{
                        "filename": "bin/run",
                        "status": "modified",
                        "sha": "e" * 40,
                        "additions": 0,
                        "deletions": 0,
                        "changes": 0,
                        "_base_mode": "100644",
                        "_head_mode": "100755",
                    }],
                    run_step=False,
                )
                for tree_sha in trees_to_corrupt:
                    tree_file = self.stub / "trees" / f"{tree_sha}.json"
                    doc = json.loads(tree_file.read_text(encoding="utf-8"))
                    replaced = False
                    for entry in doc["tree"]:
                        if entry.get("path") == "bin/run":
                            entry["path"] = ""
                            replaced = True
                    self.assertTrue(replaced, f"bin/run missing from {tree_sha} tree fixture")
                    tree_file.write_text(json.dumps(doc), encoding="utf-8")
                run = self._run(_step(self.wf, "review", "Fetch the change"),
                                self._env(GH_TOKEN="dummy", PR="7", HEAD_SHA=HEAD, BASE_SHA=BASE))
                self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
                self._assert_blocked("The file modes of the change could not be read in full")

    def test_a_type_change_counts_as_one_file(self) -> None:
        # git writes two sections, under one header, for a file replaced by a symlink.
        self._fetch(changed_files=4, listed=4, diff_edit=lambda d: d.replace("diff --git a/gone/0.txt b/gone/0.txt\n", "diff --git a/gone/0.txt b/gone/0.txt\nold mode 100644\nnew mode 120000\ndiff --git a/gone/0.txt b/gone/0.txt\n", 1))
        self.assertFalse((self.ctx / "coverage-gap").exists(), (self.ctx / "notes.txt").read_text(encoding="utf-8"))
        # With another file's section dropped, the duplicate header must not make up for it.
        self._fetch(changed_files=4, listed=4, diff_edit=lambda d: d.replace("diff --git a/gone/0.txt b/gone/0.txt\n", "diff --git a/gone/0.txt b/gone/0.txt\nold mode 100644\nnew mode 120000\ndiff --git a/gone/0.txt b/gone/0.txt\n", 1).replace("diff --git a/gone/1.txt b/gone/1.txt\n--- a/gone/1.txt\n+++ b/gone/1.txt\n@@ -1 +1 @@\n-x\n", "", 1))
        self._assert_blocked("pr.diff has 3 file sections")

    def test_a_binary_file_beside_a_text_file_blocks_an_approve(self) -> None:
        # The text file is read in full; the binary has no copy and no diff text, so it was never in view.
        (self.stub / "blobs" / ("b" * 40)).write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00")
        self._fetch(changed_files=2, listed=1, extra=[{"filename": "img/logo.png", "status": "modified", "sha": "b" * 40, "additions": 0, "deletions": 0, "changes": 0}])
        self._assert_blocked("1 of the changed files were not in view")

    def test_a_renamed_binary_blocks_an_approve_whether_or_not_it_changed(self) -> None:
        # A renamed binary can change with no line counted and no diff text, so a rename never counts as seen
        # without a head copy. A rename that kept the bytes blocks too: nothing supplied shows that it did.
        (self.stub / "blobs" / ("d" * 40)).write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x01\x02")
        for label, entry in {
            "renamed and changed": {"filename": "img/brand.png", "previous_filename": "img/logo.png", "status": "renamed", "sha": "d" * 40, "additions": 0, "deletions": 0, "changes": 0},
            "renamed only": {"filename": "img/moved.png", "previous_filename": "img/logo.png", "status": "renamed", "sha": "d" * 40, "additions": 0, "deletions": 0, "changes": 0},
        }.items():
            with self.subTest(label):
                shutil.rmtree(self.ctx, ignore_errors=True)
                self._fetch(changed_files=2, listed=1, extra=[entry])
                self._assert_blocked("1 of the changed files were not in view")

    def test_a_removed_binary_blocks_an_approve(self) -> None:
        # A removed binary's section in pr.diff is only a header, with no lines to count, so it was never in view.
        self._fetch(changed_files=2, listed=1, extra=[{"filename": "img/old.png", "status": "removed", "sha": None, "additions": 0, "deletions": 0, "changes": 0}])
        self._assert_blocked("1 of the changed files were not in view")

    def test_a_removed_empty_file_keeps_the_approve(self) -> None:
        # git's empty blob has nothing to see, so removing an empty file (a .gitkeep) is no gap.
        self._fetch(changed_files=2, listed=1, extra=[{"filename": "logs/.gitkeep", "status": "removed", "sha": "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391", "additions": 0, "deletions": 0, "changes": 0}])
        self.assertFalse((self.ctx / "coverage-gap").exists(), (self.ctx / "notes.txt").read_text(encoding="utf-8"))
        self.assertEqual(self._check("APPROVE")["verdict"], "APPROVE")

    def test_the_read_proof_needs_every_diff_section_and_every_head_copy(self) -> None:
        # A partial Read of pr.diff that skipped a file's section, or a head copy left unread, doesn't count.
        (self.stub / "blobs" / ("f" * 40)).write_text("y\n", encoding="utf-8")
        self._fetch(changed_files=2, listed=1, extra=[{"filename": "src/b.txt", "status": "modified", "sha": "f" * 40, "additions": 1, "deletions": 0, "changes": 1}])
        self.assertFalse((self.ctx / "coverage-gap").exists())
        approve = {"verdict": "APPROVE", "summary": "s", "coverage": "c", "findings": []}
        lines = (self.ctx / "pr.diff").read_text(encoding="utf-8").splitlines()
        first = "\n".join(f"{n:6}\t{line}" for n, line in enumerate(lines, start=1) if "src/b.txt" not in line)
        quoted = first + "\n    90\t+diff --git a/src/b.txt b/src/b.txt\n    91\t diff --git a/src/b.txt b/src/b.txt"
        ctx = str(self.ctx)
        grep = [{"type": "assistant", "message": {"content": [{"type": "tool_use", "id": "g1", "name": "Grep", "input": {"pattern": ".", "path": f"{ctx}/head"}}]}},
                {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "g1", "content": "Found 2 files\nsrc/a.txt\nsrc/b.txt"}]}}]
        part_copy = [{"type": "assistant", "message": {"content": [{"type": "tool_use", "id": "p1", "name": "Read", "input": {"file_path": f"{ctx}/head/src/b.txt", "limit": 0}}]}},
                     {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "p1", "content": "File has 1 line; none shown."}]}}]
        for label, kwargs in {"a Read of pr.diff that skipped a file's section": {"diff": first},
                              "a skipped section whose header is quoted in another file": {"diff": quoted},
                              "a head copy left unread": {"copies": ["src/a.txt"]},
                              "a head copy read under a name in other letter case": {"copies": ["src/a.txt", "SRC/B.TXT"]},
                              "no head copy read": {"copies": []},
                              "a Grep of head/ that matched, in place of reading the copies": {"copies": [], "extra": grep},
                              "a head copy read only in part": {"copies": ["src/a.txt"], "extra": part_copy}}.items():
            with self.subTest(label):
                run = self._run(_step(self.wf, "review", "check"), self._env(EXEC_FILE=str(self._transcript(approve, **kwargs)), CLAUDE_TOKEN="dummy-claude-token"))
                self.assertNotEqual(run.returncode, 0, f"{label}: accepted")
                self.assertIn("returning all of pr.diff", run.stdout + run.stderr)
        numbered = [f"{n:6}\t{line}" for n, line in enumerate(lines, start=1)]
        for label, kwargs in {"one Read of the whole diff": {}, "the diff read in two pages": {"diff": ["\n".join(numbered[:3]), "\n".join(numbered[3:])]}}.items():
            with self.subTest(label):
                run = self._run(_step(self.wf, "review", "check"), self._env(EXEC_FILE=str(self._transcript(approve, **kwargs)), CLAUDE_TOKEN="dummy-claude-token"))
                self.assertEqual(run.returncode, 0, run.stdout + run.stderr)

    def test_a_head_copy_with_a_backslash_in_its_name_is_read_by_that_name(self) -> None:
        # On Linux a backslash is part of a name, so "a\\..\\b.txt" is one file, read by exactly that name.
        (self.stub / "blobs" / ("9" * 40)).write_text("y\n", encoding="utf-8")
        self._fetch(changed_files=2, listed=1, extra=[{"filename": "src/a\\..\\b.txt", "status": "modified", "sha": "9" * 40, "additions": 1, "deletions": 0, "changes": 1}])
        if not (self.ctx / "head" / "src" / "a\\..\\b.txt").exists():
            self.skipTest("this filesystem doesn't keep a backslash in a name")
        approve = {"verdict": "APPROVE", "summary": "s", "coverage": "c", "findings": []}
        run = self._run(_step(self.wf, "review", "check"), self._env(EXEC_FILE=str(self._transcript(approve)), CLAUDE_TOKEN="dummy-claude-token"))
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)

    def test_the_read_proof_needs_a_removed_files_lines(self) -> None:
        # A removed file has no head copy; its removed lines in pr.diff are all there is to see.
        self._fetch(changed_files=2, listed=2)
        approve = {"verdict": "APPROVE", "summary": "s", "coverage": "c", "findings": []}
        lines = (self.ctx / "pr.diff").read_text(encoding="utf-8").splitlines()
        start = lines.index("diff --git a/gone/0.txt b/gone/0.txt")
        body = next(n for n in range(start, len(lines)) if lines[n] == "-x") + 1
        partial = "\n".join(f"{n:6}\t{line}" for n, line in enumerate(lines, start=1) if n != body)
        run = self._run(_step(self.wf, "review", "check"), self._env(EXEC_FILE=str(self._transcript(approve, diff=partial)), CLAUDE_TOKEN="dummy-claude-token"))
        self.assertNotEqual(run.returncode, 0, "a Read of pr.diff without a removed file's lines was accepted")
        self.assertIn("returning all of pr.diff", run.stdout + run.stderr)

    def test_crlf_endings_and_a_leading_bom_still_count_as_read(self) -> None:
        # The Read tool shows no carriage return and drops a file's leading byte-order mark, so a copy returned
        # that way is whole. A stray Latin-1 byte before a line break must not merge two lines: the review still
        # finishes, though as a BLOCK, since the byte itself was never in view.
        cases = {"CRLF endings": b"first\r\nshort\r\n", "a leading BOM": "\ufefffirst\nshort\n".encode("utf-8"),
                 "a Latin-1 byte ending a line": b"first\xe9\nshort\n"}
        ctx = str(self.ctx)
        approve = {"verdict": "APPROVE", "summary": "s", "coverage": "c", "findings": []}
        for label, raw in cases.items():
            with self.subTest(label):
                shutil.rmtree(self.ctx, ignore_errors=True)
                (self.stub / "blobs" / ("8" * 40)).write_bytes(raw)
                self._fetch(changed_files=2, listed=1, extra=[{"filename": "src/c.txt", "status": "modified", "sha": "8" * 40, "additions": 1, "deletions": 0, "changes": 1}])
                first = "first\ufffd" if b"\xe9" in raw else "first"
                read = [{"type": "assistant", "message": {"content": [{"type": "tool_use", "id": "w1", "name": "Read", "input": {"file_path": f"{ctx}/head/src/c.txt"}}]}},
                        {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "w1", "content": f"     1\t{first}\n     2\tshort"}]}}]
                run = self._run(_step(self.wf, "review", "check"), self._env(EXEC_FILE=str(self._transcript(approve, copies=["src/a.txt"], extra=read)), CLAUDE_TOKEN="dummy-claude-token"))
                self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
                posted = json.loads((self.tmp / "github_output").read_text(encoding="utf-8").splitlines()[1])
                self.assertEqual(posted["verdict"], "BLOCK" if b"\xe9" in raw else "APPROVE", posted["coverage"])

    def test_bytes_that_arent_utf8_are_a_coverage_gap(self) -> None:
        # The Read tool shows such bytes as replacement characters, as the check step's decoding does, so a full
        # Read matches while the real bytes were never in view: in a copy, or in pr.diff (a removed file's line
        # has no copy at all). A real replacement character is valid text and no gap.
        why = "The change has bytes that aren't valid UTF-8"
        approve = {"verdict": "APPROVE", "summary": "s", "coverage": "c", "findings": []}
        for label, kwargs, gap in (
            ("a copy with a Latin-1 byte", {"extra": [{"filename": "src/c.txt", "status": "modified", "sha": "8" * 40, "additions": 1, "deletions": 0, "changes": 1}]}, True),
            ("a removed file's line with a Latin-1 byte", {"diff_edit": lambda d: d.replace("+++ b/gone/0.txt\n@@ -1 +1 @@\n-x\n", "+++ b/gone/0.txt\n@@ -1 +1 @@\n-@BAD@\n"),
                                                           "diff_bytes": lambda b: b.replace(b"@BAD@", b"caf\xe9")}, True),
            ("a real replacement character", {"extra": [{"filename": "src/c.txt", "status": "modified", "sha": "9" * 40, "additions": 1, "deletions": 0, "changes": 1}]}, False),
        ):
            with self.subTest(label):
                shutil.rmtree(self.ctx, ignore_errors=True)
                (self.stub / "blobs" / ("8" * 40)).write_bytes(b"caf\xe9\nshort\n")
                (self.stub / "blobs" / ("9" * 40)).write_bytes("caf�\nshort\n".encode("utf-8"))
                self._fetch(changed_files=2, listed=2 if "diff_edit" in kwargs else 1, **kwargs)
                self.assertEqual((self.ctx / "coverage-gap").exists(), gap, (self.ctx / "notes.txt").read_text(encoding="utf-8"))
                run = self._run(_step(self.wf, "review", "check"), self._env(EXEC_FILE=str(self._transcript(approve)), CLAUDE_TOKEN="dummy-claude-token"))
                self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
                posted = json.loads((self.tmp / "github_output").read_text(encoding="utf-8").splitlines()[1])
                if gap:
                    self.assertEqual(posted["verdict"], "BLOCK")
                    self.assertTrue(posted["coverage"].startswith("Not approved: " + why), posted["coverage"])
                else:
                    self.assertEqual(posted["verdict"], "APPROVE", posted["coverage"])

    def test_a_line_over_2000_characters_is_a_coverage_gap(self) -> None:
        # The Read tool may not return such a line whole, so no review can show it read it: the change can't be
        # approved, and the reason says so, while the review that returned the rest still finishes.
        (self.stub / "blobs" / ("7" * 40)).write_text("z" * 2500 + "\nshort\n", encoding="utf-8")
        self._fetch(changed_files=2, listed=1, extra=[{"filename": "src/wide.txt", "status": "modified", "sha": "7" * 40, "additions": 1, "deletions": 0, "changes": 1}])
        self._assert_blocked("The change has a line over 2,000 characters")

    def test_a_long_line_returned_in_part_still_finishes_as_a_block(self) -> None:
        # The read proof doesn't ask for a line over 2,000 characters, so a Read that returned only its first 2,000
        # still finishes, and the coverage gap makes the verdict BLOCK.
        (self.stub / "blobs" / ("7" * 40)).write_text("z" * 2500 + "\nshort\n", encoding="utf-8")
        self._fetch(changed_files=2, listed=1, extra=[{"filename": "src/wide.txt", "status": "modified", "sha": "7" * 40, "additions": 1, "deletions": 0, "changes": 1}])
        ctx = str(self.ctx)
        approve = {"verdict": "APPROVE", "summary": "s", "coverage": "c", "findings": []}
        cut = [{"type": "assistant", "message": {"content": [{"type": "tool_use", "id": "w1", "name": "Read", "input": {"file_path": f"{ctx}/head/src/wide.txt"}}]}},
               {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "w1", "content": "     1\t" + "z" * 2000 + "\n     2\tshort"}]}}]
        run = self._run(_step(self.wf, "review", "check"), self._env(EXEC_FILE=str(self._transcript(approve, copies=["src/a.txt"], extra=cut)), CLAUDE_TOKEN="dummy-claude-token"))
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        posted = json.loads((self.tmp / "github_output").read_text(encoding="utf-8").splitlines()[1])
        self.assertEqual(posted["verdict"], "BLOCK")
        self.assertTrue(posted["coverage"].startswith("Not approved: The change has a line over 2,000 characters"), posted["coverage"])

    def test_a_long_line_with_a_stray_byte_is_still_a_gap(self) -> None:
        # Both steps read the file whole, so a stray invalid byte near a line's end can't make the line measure
        # 2,000 characters in the fetch step and 2,001 in the read proof (which would skip it with no gap).
        (self.stub / "blobs" / ("6" * 40)).write_text("short\n", encoding="utf-8")
        self._fetch(changed_files=2, listed=1, extra=[{"filename": "src/bad.txt", "status": "modified", "sha": "6" * 40, "additions": 1, "deletions": 0, "changes": 1}],
                    diff_edit=lambda d: d.replace("+++ b/src/bad.txt\n@@ -1 +1 @@\n+x\n", "+++ b/src/bad.txt\n@@ -1 +1 @@\n+" + "z" * 1998 + "@BAD@\n"),
                    diff_bytes=lambda b: b.replace(b"@BAD@", b"\xe9a"))
        self._assert_blocked("The change has a line over 2,000 characters")
        # The same in a copy, with a cut 4-byte sequence before the line break (CRLF), and a plain long line that is
        # only in pr.diff (a removed file's line).
        for label, kwargs in {
            "a stray byte in a copy": {"extra": [{"filename": "src/bad.txt", "status": "modified", "sha": "5" * 40, "additions": 1, "deletions": 0, "changes": 1}]},
            "a cut byte sequence placed against the reader's boundary": {
                "extra": [{"filename": "src/edge.c", "status": "modified", "sha": "2" * 40, "additions": 1, "deletions": 0, "changes": 1}],
                "diff_edit": lambda d: d.replace("+++ b/src/edge.c\n@@ -1 +1 @@\n+x\n", "+++ b/src/edge.c\n@@ -1 +1 @@\n+@EDGE@\n"),
                "diff_bytes": lambda b: b.replace(b"@EDGE@", EDGE)},
            "a long line only in pr.diff": {"extra": [{"filename": "gone/long.txt", "status": "removed", "sha": None, "additions": 0, "deletions": 1, "changes": 1}],
                                            "diff_edit": lambda d: d.replace("+++ b/gone/long.txt\n@@ -1 +1 @@\n-x\n", "+++ b/gone/long.txt\n@@ -1 +1 @@\n-" + "q" * 2500 + "\n")},
        }.items():
            with self.subTest(label):
                shutil.rmtree(self.ctx, ignore_errors=True)
                (self.stub / "blobs" / ("5" * 40)).write_bytes(b"a" * 1998 + b"\xf0xy\r\nok\r\n")
                (self.stub / "blobs" / ("2" * 40)).write_bytes(EDGE + b"\nok\n")
                self._fetch(changed_files=2, listed=1, **kwargs)
                self._assert_blocked("The change has a line over 2,000 characters")

    def test_a_copy_made_only_of_long_lines_needs_no_read(self) -> None:
        # The Read tool may refuse a single huge line outright, so such a copy can't be read; the review still
        # finishes, as a BLOCK for the coverage gap, rather than failing as unfinished.
        (self.stub / "blobs" / ("4" * 40)).write_text("m" * 5000 + "\n", encoding="utf-8")
        self._fetch(changed_files=2, listed=1, extra=[{"filename": "dist/app.min.js", "status": "modified", "sha": "4" * 40, "additions": 1, "deletions": 0, "changes": 1}])
        approve = {"verdict": "APPROVE", "summary": "s", "coverage": "c", "findings": []}
        run = self._run(_step(self.wf, "review", "check"), self._env(EXEC_FILE=str(self._transcript(approve, copies=["src/a.txt"])), CLAUDE_TOKEN="dummy-claude-token"))
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        posted = json.loads((self.tmp / "github_output").read_text(encoding="utf-8").splitlines()[1])
        self.assertEqual(posted["verdict"], "BLOCK")

    def test_a_line_of_2000_characters_cut_short_is_refused(self) -> None:
        # Only lines over 2,000 characters are excused; a 2,000-character line must come back whole.
        (self.stub / "blobs" / ("3" * 40)).write_text("y" * 2000 + "\n", encoding="utf-8")
        self._fetch(changed_files=2, listed=1, extra=[{"filename": "src/edge.txt", "status": "modified", "sha": "3" * 40, "additions": 1, "deletions": 0, "changes": 1}])
        self.assertFalse((self.ctx / "coverage-gap").exists())
        ctx = str(self.ctx)
        approve = {"verdict": "APPROVE", "summary": "s", "coverage": "c", "findings": []}
        cut = [{"type": "assistant", "message": {"content": [{"type": "tool_use", "id": "e1", "name": "Read", "input": {"file_path": f"{ctx}/head/src/edge.txt"}}]}},
               {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "e1", "content": "     1\t" + "y" * 1999}]}}]
        run = self._run(_step(self.wf, "review", "check"), self._env(EXEC_FILE=str(self._transcript(approve, copies=["src/a.txt"], extra=cut)), CLAUDE_TOKEN="dummy-claude-token"))
        self.assertNotEqual(run.returncode, 0, "a 2,000-character line returned cut short counted as read")

    def test_the_long_line_limit_measures_lines_as_the_read_proof_does(self) -> None:
        # A copy's leading byte-order mark and a trailing carriage return don't count toward the 2,000 characters,
        # in the copy and in pr.diff alike, so a line of exactly 2,000 is no gap and one of 2,001 is.
        for label, raw, gap in (("2,000 characters after a BOM, with CRLF", ("\ufeff" + "z" * 2000 + "\r\nshort\r\n").encode("utf-8"), False),
                                ("2,001 characters after a BOM, with CRLF", ("\ufeff" + "z" * 2001 + "\r\nshort\r\n").encode("utf-8"), True)):
            with self.subTest(label):
                shutil.rmtree(self.ctx, ignore_errors=True)
                (self.stub / "blobs" / ("7" * 40)).write_bytes(raw)
                width = 1999 if not gap else 2000
                self._fetch(changed_files=2, listed=1, extra=[{"filename": "src/wide.txt", "status": "modified", "sha": "7" * 40, "additions": 1, "deletions": 0, "changes": 1}],
                            diff_edit=lambda d: d.replace("+++ b/src/wide.txt\n@@ -1 +1 @@\n+x\n", "+++ b/src/wide.txt\n@@ -1 +1 @@\n+" + "z" * width + "\r\n"))
                self.assertEqual((self.ctx / "coverage-gap").exists(), gap, (self.ctx / "notes.txt").read_text(encoding="utf-8"))

    def test_the_read_proof_counts_both_sections_of_a_type_change(self) -> None:
        # A type change writes two sections under one header; returning only the first leaves the second unread.
        self._fetch(changed_files=4, listed=4, diff_edit=lambda d: d.replace("diff --git a/gone/0.txt b/gone/0.txt\n", "diff --git a/gone/0.txt b/gone/0.txt\nold mode 100644\nnew mode 120000\ndiff --git a/gone/0.txt b/gone/0.txt\n", 1))
        self.assertFalse((self.ctx / "coverage-gap").exists())
        approve = {"verdict": "APPROVE", "summary": "s", "coverage": "c", "findings": []}
        lines = (self.ctx / "pr.diff").read_text(encoding="utf-8").splitlines()
        second = [n for n, line in enumerate(lines, start=1) if line == "diff --git a/gone/0.txt b/gone/0.txt"][1]
        partial = "\n".join(f"{n:6}\t{line}" for n, line in enumerate(lines, start=1) if n != second)
        run = self._run(_step(self.wf, "review", "check"), self._env(EXEC_FILE=str(self._transcript(approve, diff=partial)), CLAUDE_TOKEN="dummy-claude-token"))
        self.assertNotEqual(run.returncode, 0, "a Read that skipped a type change's second section was accepted")
        self.assertIn("returning all of pr.diff", run.stdout + run.stderr)
        arrows = "\n".join(f"{n:6}\u2192{line}" for n, line in enumerate(lines, start=1))
        for label, diff in {"tab-numbered": True, "arrow-numbered": arrows}.items():
            with self.subTest(label):
                run = self._run(_step(self.wf, "review", "check"), self._env(EXEC_FILE=str(self._transcript(approve, diff=diff)), CLAUDE_TOKEN="dummy-claude-token"))
                self.assertEqual(run.returncode, 0, run.stdout + run.stderr)

    def test_the_read_proof_follows_the_transcripts_order(self) -> None:
        # Only Reads before the session's result count, and a tool result counts only after its own call: a
        # transcript that puts the result first, or a result before its call, didn't read the change first.
        self._fetch(changed_files=1, listed=1)
        approve = {"verdict": "APPROVE", "summary": "s", "coverage": "c", "findings": []}
        events = json.loads(self._transcript(approve).read_text(encoding="utf-8"))
        result = events[-1]
        verdict = events[-2]
        reads = events[1:-2]
        call = next(i for i, e in enumerate(reads) if e["type"] == "assistant")
        swapped = reads[:call] + [reads[call + 1], reads[call]] + reads[call + 2:]
        cases = {
            "the success result before the Reads": [events[0], result] + reads + [verdict],
            "a tool result before its own call": [events[0]] + swapped + [verdict, result],
        }
        for label, case in cases.items():
            with self.subTest(label):
                path = self.tmp / "transcript-order.json"
                path.write_text(json.dumps(case), encoding="utf-8")
                run = self._run(_step(self.wf, "review", "check"), self._env(EXEC_FILE=str(path), CLAUDE_TOKEN="dummy-claude-token"))
                self.assertNotEqual(run.returncode, 0, f"{label}: accepted")
                self.assertIn("returning all of pr.diff", run.stdout + run.stderr)
        path = self.tmp / "transcript-order.json"
        path.write_text(json.dumps(events), encoding="utf-8")
        run = self._run(_step(self.wf, "review", "check"), self._env(EXEC_FILE=str(path), CLAUDE_TOKEN="dummy-claude-token"))
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)

    def test_each_result_counts_for_one_call(self) -> None:
        # A call and its result are matched by an id that is a nonempty string used by one call and one successful
        # result; anything else is ambiguous and counts for nothing, so no Read borrows another call's result.
        # Parallel calls in one message, with their results together (in any order) in the next, still count.
        self._fetch(changed_files=1, listed=1)
        approve = {"verdict": "APPROVE", "summary": "s", "coverage": "c", "findings": []}
        events = json.loads(self._transcript(approve).read_text(encoding="utf-8"))
        init, reads, tail = events[:1], events[1:-2], events[-2:]

        def blank(event: dict[str, Any]) -> dict[str, Any]:
            event = copy.deepcopy(event)
            block = event["message"]["content"][0]
            block["id" if "id" in block else "tool_use_id"] = ""
            return event

        cases = {
            "a call id used by two calls": init + reads[:1] + [copy.deepcopy(reads[0])] + reads[1:] + tail,
            "two results for one call": init + reads[:2] + [copy.deepcopy(reads[1])] + reads[2:] + tail,
            "an empty id": init + [blank(reads[0]), blank(reads[1])] + reads[2:] + tail,
        }
        path = self.tmp / "transcript-ids.json"
        for label, case in cases.items():
            with self.subTest(label):
                path.write_text(json.dumps(case), encoding="utf-8")
                run = self._run(_step(self.wf, "review", "check"), self._env(EXEC_FILE=str(path), CLAUDE_TOKEN="dummy-claude-token"))
                self.assertNotEqual(run.returncode, 0, f"{label}: accepted")
                self.assertIn("returning all of pr.diff", run.stdout + run.stderr)
        calls = [e["message"]["content"][0] for e in reads if e["type"] == "assistant"]
        results = [e["message"]["content"][0] for e in reads if e["type"] == "user"]
        parallel = init + [{"type": "assistant", "message": {"content": calls}}, {"type": "user", "message": {"content": results[::-1]}}] + tail
        path.write_text(json.dumps(parallel), encoding="utf-8")
        run = self._run(_step(self.wf, "review", "check"), self._env(EXEC_FILE=str(path), CLAUDE_TOKEN="dummy-claude-token"))
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)

    def test_a_changed_notebook_is_a_coverage_gap(self) -> None:
        # The Read tool shows a notebook as cells, not as its JSON text, so no Read can return its copy line by
        # line: it gets no copy, and the change can't be approved, with that reason, rather than every verdict
        # being refused as unfinished.
        (self.stub / "blobs" / ("1" * 40)).write_text('{"cells": []}\n', encoding="utf-8")
        self._fetch(changed_files=2, listed=1, extra=[{"filename": "notes/explore.ipynb", "status": "modified", "sha": "1" * 40, "additions": 1, "deletions": 0, "changes": 1}])
        self.assertFalse((self.ctx / "head" / "notes" / "explore.ipynb").exists())
        self._assert_blocked("1 of the changed files were not in view")

    def test_a_result_missing_or_mistyping_a_field_is_refused(self) -> None:
        # The post job would publish a missing field as the text "null", so the whole schema is checked.
        self._fetch(changed_files=1, listed=1)
        finding = {"severity": "nit", "category": "other", "path": "src/a.txt", "line": 1, "title": "t", "body": "b"}
        base = {"verdict": "APPROVE", "summary": "s", "coverage": "c", "findings": [finding]}
        cases = {
            "no summary": {k: v for k, v in base.items() if k != "summary"},
            "no coverage": {k: v for k, v in base.items() if k != "coverage"},
            "a null summary": {**base, "summary": None},
            "an extra field": {**base, "extra": "x"},
            "a finding with no body": {**base, "findings": [{k: v for k, v in finding.items() if k != "body"}]},
            "a finding with no path": {**base, "findings": [{k: v for k, v in finding.items() if k != "path"}]},
            "a negative line": {**base, "findings": [{**finding, "line": -1}]},
            "a fractional line": {**base, "findings": [{**finding, "line": 1.5}]},
            "a line as text": {**base, "findings": [{**finding, "line": "3"}]},
            "a title that isn't text": {**base, "findings": [{**finding, "title": ["t"]}]},
        }
        for label, result in cases.items():
            with self.subTest(label):
                run = self._run(_step(self.wf, "review", "check"), self._env(EXEC_FILE=str(self._transcript(result)), CLAUDE_TOKEN="dummy-claude-token"))
                self.assertNotEqual(run.returncode, 0, f"{label}: accepted")
                self.assertIn("Claude returned no valid review", run.stdout + run.stderr)
        run = self._run(_step(self.wf, "review", "check"), self._env(EXEC_FILE=str(self._transcript(base)), CLAUDE_TOKEN="dummy-claude-token"))
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)

    def test_malformed_transcript_bytes_are_refused(self) -> None:
        self._fetch(changed_files=1, listed=1)
        approve = {"verdict": "APPROVE", "summary": "Looks fine.", "coverage": "Read everything.", "findings": []}
        path = self._transcript(approve, read_files_json=True)
        raw = path.read_bytes()
        step = _step(self.wf, "review", "check")
        env = self._env(EXEC_FILE=str(path), CLAUDE_TOKEN="dummy-claude-token")
        output = Path(env["GITHUB_OUTPUT"])

        # The replacement character itself is valid, as is a JSON escape for NUL.
        summary = "café \x00 \ufffd"
        path.write_bytes(raw.replace(b'"Looks fine."', json.dumps(summary, ensure_ascii=False).encode()))
        run = self._run(step, env)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        result = json.loads(output.read_bytes().splitlines()[1])
        self.assertEqual(result["verdict"], "APPROVE")
        self.assertEqual(result["summary"], summary)

        for label, data in (
            ("trailing NUL", raw + b"\x00"),
            ("NUL before another object", raw + b'\x00{"extra":"ignored"}'),
            ("leading NUL", b"\x00" + raw),
            ("NUL in summary", raw.replace(b"fine", b"fi\x00ne")),
            ("invalid byte", raw.replace(b"fine", b"\xff")),
            ("lone continuation", raw.replace(b"fine", b"\x80")),
            ("overlong encoding", raw.replace(b"fine", b"\xc0\xaf")),
            ("truncated sequence", raw.replace(b"fine", b"\xe2\x82")),
            ("surrogate", raw.replace(b"fine", b"\xed\xa0\x80")),
        ):
            with self.subTest(label):
                path.write_bytes(data)
                run = self._run(step, env)
                self.assertNotEqual(run.returncode, 0, "the check accepted malformed transcript bytes")
                self.assertIn("Claude returned no valid review", run.stdout)
                self.assertEqual(output.read_bytes(), b"")

    def test_a_malformed_transcript_never_reaches_the_log(self) -> None:
        # jq's error message quotes part of the value it failed on, and the transcript isn't screened yet, so the
        # check step prints only its own fixed error line. The sentinel is made up; it stands for any text.
        self._fetch(changed_files=1, listed=1)
        approve = {"verdict": "APPROVE", "summary": "s", "coverage": "c", "findings": []}
        events = json.loads(self._transcript(approve).read_text(encoding="utf-8"))
        bad = [{"type": "assistant", "message": {"content": [{"type": "tool_use", "id": "t9", "name": "Read", "input": {"file_path": {"x": "zz-transcript-sentinel-41"}}}]}},
               {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "t9", "content": "x"}]}}]
        path = self.tmp / "transcript-bad.json"
        path.write_text(json.dumps(events[:1] + bad + events[1:]), encoding="utf-8")
        run = self._run(_step(self.wf, "review", "check"), self._env(EXEC_FILE=str(path), CLAUDE_TOKEN="dummy-claude-token"))
        self.assertNotEqual(run.returncode, 0, "a transcript the read proof can't parse was accepted")
        # jq quotes a cut-down copy of the value, so no jq error and no fragment of the value may show at all.
        for fragment in ("jq: error", '{"x"', "zz-transcript"):
            self.assertNotIn(fragment, run.stdout + run.stderr, "the check step printed part of the unscreened transcript")
        self.assertIn("::error::", run.stdout + run.stderr)

    def test_debug_logging_stops_the_review_before_claude_starts(self) -> None:
        # The runner reads these settings with .NET's bool parser, which takes a padded " true " too, so the guard
        # counts any value but empty or "false" as on. Only fixed text is printed on failure, never the step's env.
        script, err = _debug_guard_spec(self.wf)
        if err is not None or script is None:
            self.fail(err)
        for label, extra in {"a debug re-run": {"RUNNER_DEBUG": "1"}, "step debug for the action": {"ACTIONS_STEP_DEBUG": "true"},
                             "a debug secret or variable": {"DEBUG_SETTINGS": "true"}}.items():
            with self.subTest(label):
                run = self._run(script, self._env(**extra))
                self.assertNotEqual(run.returncode, 0, f"{label}: the review would have run")
                self.assertIn("Debug logging is on", run.stdout + run.stderr)
        self.assertEqual(self._run(script, self._env(DEBUG_SETTINGS="false")).returncode, 0, "the guard stopped a run with debug logging off")

    def test_a_pure_rename_and_removed_files_keep_the_approve(self) -> None:
        (self.stub / "blobs" / ("c" * 40)).write_text("y\n", encoding="utf-8")
        self._fetch(changed_files=4, listed=3, extra=[{"filename": "src/new.txt", "previous_filename": "src/old.txt", "status": "renamed", "sha": "c" * 40, "additions": 0, "deletions": 0, "changes": 0}])
        self.assertFalse((self.ctx / "coverage-gap").exists())
        self.assertEqual(self._check("APPROVE")["verdict"], "APPROVE")

    def test_the_check_step_takes_the_answer_from_the_transcript_only(self) -> None:
        self._fetch(changed_files=4, listed=4)
        approve = {"verdict": "APPROVE", "summary": "s", "coverage": "c", "findings": []}
        run = self._run(_step(self.wf, "review", "check"),
                        self._env(RESULT=json.dumps(approve), EXEC_FILE=str(self._transcript()), CLAUDE_TOKEN="dummy-claude-token"))
        self.assertNotEqual(run.returncode, 0, "an answer passed in env was accepted")
        self.assertIn("Claude returned no valid review", run.stdout + run.stderr)

    def test_a_transcript_without_one_successful_result_is_refused(self) -> None:
        self._fetch(changed_files=4, listed=4)
        approve = {"verdict": "APPROVE", "summary": "s", "coverage": "c", "findings": []}
        twice = json.loads(self._transcript(approve).read_text(encoding="utf-8"))
        cases = {
            "two results": twice + [twice[-1]],
            "a failed result": twice[:-1] + [{**twice[-1], "subtype": "error_max_turns"}],
            "an error result": twice[:-1] + [{**twice[-1], "is_error": True}],
            "a result with no answer": twice[:-1] + [{k: v for k, v in twice[-1].items() if k != "structured_output"}],
            "not a list": {"type": "result", "subtype": "success", "is_error": False, "structured_output": approve},
        }
        for label, events in cases.items():
            with self.subTest(label):
                path = self.tmp / "transcript-case.json"
                path.write_text(json.dumps(events), encoding="utf-8")
                run = self._run(_step(self.wf, "review", "check"), self._env(EXEC_FILE=str(path), CLAUDE_TOKEN="dummy-claude-token"))
                self.assertNotEqual(run.returncode, 0, f"{label}: accepted")
                self.assertIn("Claude returned no valid review", run.stdout + run.stderr)



# Synthetic stand-ins only: none is a real credential. GitHub renders the posted comments, so text whose
# rendering differs from its spelling could show a credential the screen never saw. HIDDEN spells one with
# Markdown or HTML (references, escapes, emphasis, links, code spans, tags) or with a control byte inside a
# reference; the post job must publish each so it shows as written. INVISIBLE hides one
# with characters that show as nothing; the screen must withhold each.
# 2,001 characters whose bytes put a cut UTF-8 sequence where a line-by-line reader splits a long line: such a
# reader counted it short of 2,001.
EDGE = "\u20ac".encode("utf-8") * 1362 + b"x" + b"\xf0\xf0AA" + b"/" * 633 + b"\\"
TOKEN = "sk-ant-oat01-" + "Q" * 30
HIDDEN = {
    "decimal references": "sk&#45;ant&#45;oat01&#45;" + "E" * 20,
    "leading-zero reference": "sk&#00045;ant-oat01-" + "E" * 20,
    "hex reference": "ghp&#x5f;" + "A" * 24,
    "named references": "github&lowbar;pat&UnderBar;" + "B" * 24,
    "two-letter named reference": "sk-ant-oat01-" + "&fjlig;" * 6,
    "backslash escapes": "github\\_pat\\_" + "B" * 24,
    "emphasis split": "sk-ant-oat01-*E*" + "X" * 20,
    "underscore emphasis": "github_**_pat_**_" + "B" * 24,
    "underscore emphasis after a reference": "ghp&#95;_A_&#65;" + "A" * 20,
    "strikethrough split": "ghp_~~A~~" + "A" * 24,
    "inline link": "[sk-ant-](https://example.invalid)oat01-" + "L" * 20,
    "reference link": "[sk-ant-][r]oat01-" + "L" * 20 + "\n\n[r]: https://example.invalid",
    "code span": "sk-ant-`oat01-`" + "C" * 20,
    "autolink": "sk-ant-<https://x>" + "C" * 20,
    "tag split": "ghp_AAAA<b></b>" + "A" * 20,
    "comment split": "ghp_AAAA<!-- x -->" + "A" * 20,
    "control byte inside a reference": "sk&#x2d\u0007;ant-oat01-" + "Z" * 20,
    "double-encoded reference": "sk&#38;#45;ant-oat01-" + "Z" * 20,
    "the token as references": "".join(f"&#{ord(c)};" for c in TOKEN),
    # Forms that beat an earlier screen that tried to predict the rendering.
    "code spans inside a token": "ghp_" + "A" * 10 + "`" + "A" * 10 + "`" + "A" * 10,
    "code span with the token": "`" + TOKEN[:10] + "`" + TOKEN[10:],
    "link around a token prefix": "[ghp_" + "A" * 10 + "](https://example.invalid)" + "A" * 20,
    "link with the token": "[" + TOKEN[:10] + "](#)" + TOKEN[10:],
    "image turned link": "![sk-ant](#)-oat01-" + "E" * 20,
    "shortcut reference link": "[sk-ant]-oat01-" + "E" * 20 + "\n\n[sk-ant]: #",
    "angle brackets with spaces": "x < ghp&#95;" + "A" * 24 + " > y",
    "comment with a reference": "<!-- ghp&#95;" + "A" * 24 + " -->",
    "tag-like reference": "<ghp&#95;" + "A" * 24 + ">",
    "token as references in brackets": "a < " + "".join(f"&#{ord(c)};" for c in TOKEN) + " > b",
    "angle link destination": "[see](<#sk&#45;ant&#45;oat01&#45;" + "E" * 20 + ">)",
    "decoded brackets": "&lt;sk&#45;ant&#45;oat01&#45;" + "E" * 20 + "&gt;",
    "named invisible references": "github_pat_&shy;" + "B" * 24 + " ghp_AAAA&ZeroWidthSpace;" + "A" * 20 + " ghp_AAAA&NoBreak;" + "A" * 20,
    "two-letter references in a token": "ghp_" + "&fjlig;" * 12,
    "math delimiters": "sk$-$ant-oat01-" + "E" * 20,
}
# Forms that beat a regex screen of the raw text: a literal _ next to emphasis (REGEX_SCREEN_EMPHASIS), and code
# spans a backtick scanner loses track of (REGEX_SCREEN_CODE_SPANS). Synthetic values.
REGEX_SCREEN_EMPHASIS = [
    "**ghs_**_FAKETESTGITHUBTOKEN1234567890123456_", "`ghs_`_FAKETESTGITHUBTOKEN1234567890123456_",
    "~~ghs_~~_FAKETESTGITHUBTOKEN1234567890123456_", "*ghs_*_FAKETESTGITHUBTOKEN1234567890123456_",
    "_ghs_`_`FAKETESTGITHUBTOKEN1234567890123456", "ghs\\__FAKETESTGITHUBTOKEN1234567890123456_",
    "**ghp_**_12345678901234567890_", "**github_**_pat_12345678901234567890_", "**Pz8-Pj8_**_Pj4_Pz4-Pz8-Pg==_",
    "coverage: **ghs_**_FAKETESTGITHUBTOKEN1234567890123456_",
]
REGEX_SCREEN_CODE_SPANS = [
    "\\`sk-ant-` ABCD1234EFGH `", "&#96;sk-ant-` ABCD1234EFGH `", "~~~\n`\n~~~\n\nsk-ant-` ABCD1234EFGH `",
    "    `\n\nsk-ant-` ABCD1234EFGH `", "note `\n\nsk-ant-` ABCD1234EFGH `", "note `\n\nghp_` 12345678901234567890 `",
    "\\`github_pat_` 12345678901234567890 `", "&#96;&#96;sk-ant-`` ABCD1234EFGH ``",
    "\\`sk-ant-` oat01- `**FAKE_**_TEST_TOKEN_1234567890_", "~~~\n`\n~~~\n\nsk-ant-` oat01- `**FAKE_**_TEST_TOKEN_1234567890_",
]
HIDDEN.update({f"regex-screen emphasis form {i}": s for i, s in enumerate(REGEX_SCREEN_EMPHASIS, 1)})
HIDDEN.update({f"regex-screen code-span form {i}": s for i, s in enumerate(REGEX_SCREEN_CODE_SPANS, 1)})
INVISIBLE = {
    "zero-width split": "ghp_AAAA\u200b" + "A" * 20,
    "soft hyphen split": "github_pat_\u00ad" + "B" * 24,
    "bidi control split": "sk-ant-\u202e" + "X" * 20,
    "word joiner split": "sk-ant-oat01-\u2060" + "X" * 20,
    "control byte split": "ghp_AAAA\u0007" + "A" * 20,
    "variation selector split": "github_pat_\ufe0f" + "B" * 24,
    "supplementary variation selector split": "sk-ant-oat01-\U000e0100" + "X" * 20,
    "unassigned default-ignorable split": "ghp_AAAA\u2065" + "A" * 20 + " ghp_AAAA\ufff0" + "A" * 20,
    "the token, split by a zero-width space": TOKEN[:9] + "\u200b" + TOKEN[9:],
}
# Made-up tokens in the shapes GitHub documents for installation tokens (none is a real credential): the stateless
# ghs_APPID_JWT form (GitHub changelog, 2026-04-24 and 2026-10-02), with a numeric app ID or a client ID, which
# carries a dot, and the legacy ghs_ + 36 form. The JWT's header is base64url for {"FAKE":"TEST"}.
FAKE_JWT = "eyJGQUtFIjoiVEVTVCJ9." + "RkFLRS1URVNULU9OTFk" * 18 + "." + "Tk9U-QV9TSUdOQVRVUkU_" * 6
STATELESS = {
    "stateless, numeric app ID": "ghs_1234567_" + FAKE_JWT,
    "stateless, client ID as app ID": "ghs_Iv1.0123456789abcdef_" + FAKE_JWT,
    "stateless, short app ID": "ghs_7_" + FAKE_JWT,
    "stateless, in a sentence": "The log shows ghs_1234567_" + FAKE_JWT + ", which should not be there.",
    "stateless, split by a zero-width space": "ghs_1234567_\u200b" + FAKE_JWT,
    "stateless user token shape": "ghu_1234567_" + FAKE_JWT,
    "legacy installation token": "ghs_FAKETESTTOKEN" + "0" * 23,
}
# Credentials wrapped across lines: the screen joins lines (CRLF, a lone CR, U+2028, and U+2029 count as line breaks,
# and each line's leading and trailing space characters, NBSP and other Unicode spaces included, are removed).
# Each break falls before the 20th character after the prefix, so no line matches on its own.
WRAPPED = {
    "stateless, wrapped once": "ghs_1234567_" + FAKE_JWT[:5] + "\n" + FAKE_JWT[5:],
    "stateless, wrapped with indentation": "ghs_1234567_" + FAKE_JWT[:5] + "  \n    " + FAKE_JWT[5:],
    "stateless, wrapped with carriage returns": "ghs_1234567_\r\n" + FAKE_JWT[:10] + "\r\n" + FAKE_JWT[10:],
    "legacy, wrapped after the prefix": "ghs_\nFAKETESTTOKEN" + "0" * 23,
    "stateless, wrapped with a lone carriage return": "ghs_1234567_" + FAKE_JWT[:5] + "\r" + FAKE_JWT[5:],
    "stateless, wrapped with a blank line of spaces": "ghs_1234567_" + FAKE_JWT[:5] + "\n   \n" + FAKE_JWT[5:],
    "stateless, wrapped with a line separator": "ghs_1234567_" + FAKE_JWT[:5] + "\u2028" + FAKE_JWT[5:],
    "stateless, wrapped with a paragraph separator": "ghs_1234567_" + FAKE_JWT[:5] + "\u2029" + FAKE_JWT[5:],
    "stateless, a no-break space before the break": "ghs_1234567_" + FAKE_JWT[:5] + "\u00a0\n" + FAKE_JWT[5:],
    "stateless, an ideographic space after the break": "ghs_1234567_" + FAKE_JWT[:5] + "\n\u3000" + FAKE_JWT[5:],
    "anthropic, wrapped": "sk-ant-FAKE\nTESTKEYONLY",
    "personal access token, wrapped": "github_pat_FAKETEST\nTOKEN00000000000",
}
# Text a review legitimately writes: it must pass, and show as written.
PLAIN = "Fine. A path C:\\x, a && b, *bold*, _it_, ~~old~~, &amp; &lt;tag&gt;, <b>x</b>, [a](b), `code`, #12, a | b."
# An indented suggestion, as reviews write them: indentation must not make a code block.
# A field at its cap that ends in punctuation: the cut must not split an escape.
AT_CAP = "A" * 199 + "."
# Titles that end in a space after the cut, or in a newline: the header must still close.
AT_CAP_SPACE = "A" * 150 + ". " + "B" * 47 + " and more"
TRAILING_NEWLINE = "Short title\n"
# A field that starts indented: the start of a field must not open a code block either.
STARTS_INDENTED = "    def g(y):\n\treturn y != 0"
INDENTED = "Fix:\n\n    def f(x):\n        return x_y['k'] -> 1\n\n1. item\n\n   continued\n\n\tTabbed line."
# The check step's screen pattern, both copies (test_the_screen_and_the_oracle_match_the_same_shapes). After a gh?_ prefix
# it takes _ . and -, the stateless installation token's separators (STATELESS).
CREDENTIAL = r"sk-ant-[A-Za-z0-9_-]{8,}|gh[opsur]_[A-Za-z0-9_.-]{20,}|github_pat_[A-Za-z0-9_]{20,}"
# A folder holding node_modules/commonmark (npm install commonmark@0.31.2); the render tests skip without it.
COMMONMARK = Path(os.environ.get("CLAUDE_REVIEW_COMMONMARK", "") or "/nonexistent")
# Renders a comment body with commonmark.js, the CommonMark reference renderer (GitHub's cmark-gfm follows the same
# spec for references, escapes, emphasis, links, and code spans), and prints the text a reader sees.
RENDER_JS = r"""
const cm = require(process.argv[2] + "/node_modules/commonmark");
const tree = new cm.Parser().parse(require("fs").readFileSync(0, "utf8"));
let text = ""; const w = tree.walker(); let e;
while ((e = w.next())) {
  if (!e.entering) continue;
  const n = e.node;
  if (n.type === "text" || n.type === "code" || n.type === "code_block" || n.type === "html_inline" || n.type === "html_block") text += n.literal;
  else if (n.type === "softbreak" || n.type === "linebreak" || n.type === "paragraph") text += "\n";
  if (n.type === "link" || n.type === "image") text += " " + (n.destination || "") + " " + (n.title || "") + " ";
}
// A reader sees nothing of format and other invisible characters, so they are dropped, as GitHub's page shows it.
process.stdout.write(text.replace(/[\p{Cf}\p{Default_Ignorable_Code_Point}\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f-\u009f]/gu, ""));
"""
# Default-ignorable code points outside category Cf (Python has no property for them).
UNSEEN = re.compile("[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f-\u009f\u034f\u115f\u1160\u17b4\u17b5\u180b-\u180f\u2065\u3164\ufe00-\ufe0f\uffa0\ufff0-\ufff8\U000e0000-\U000e0fff]")


def _unseen(text: str) -> str:
    import unicodedata
    return "".join(c for c in UNSEEN.sub("", text) if unicodedata.category(c) != "Cf")


def _joined(text: str) -> str:
    """The check step's joined reading: CRLF, CR, U+2028, and U+2029 are line breaks, and each line is trimmed of
    space characters (str.strip, which takes Unicode spaces such as NBSP)."""
    text = _unseen(text)
    for brk in ("\r\n", "\r", "\u2028", "\u2029"):
        text = text.replace(brk, "\n")
    return "".join(line.strip() for line in text.split("\n"))


@unittest.skipUnless(STEPS_RUN, STEPS_SKIP)
class RenderedScreenTest(unittest.TestCase):
    """What leaves the review job shows as written, and the screen withholds what would show a credential."""

    # The coverage tests' stand-in machinery, without their test methods.
    setUp = CoverageTest.setUp
    _env = CoverageTest._env
    _run = CoverageTest._run
    _fetch = CoverageTest._fetch
    _transcript = CoverageTest._transcript

    def _screen(self, text: str, title: str | None = None, coverage: str = "Read everything supplied.") -> subprocess.CompletedProcess[str]:
        self._fetch(changed_files=1, listed=1)
        result = {"verdict": "APPROVE", "summary": text, "coverage": coverage,
                  "findings": [{"severity": "nit", "category": "other", "title": text[:100] if title is None else title,
                                "body": text, "path": "src/a.txt", "line": 1}]}
        return self._run(_step(self.wf, "review", "check"),
                         self._env(EXEC_FILE=str(self._transcript(result)), CLAUDE_TOKEN=TOKEN))

    def _posted(self) -> list[str]:
        """Run the post step on what the check step passed; return every body it would post."""
        shutil.rmtree(self.stub / "posted", ignore_errors=True)
        compact = (self.tmp / "github_output").read_text(encoding="utf-8").split("\n")[1]
        post = self._run(_step(self.wf, "post", "Post the review"),
                         self._env(GH_TOKEN="dummy", PR="7", HEAD_SHA=HEAD, BASE_REF="main", BASE_SHA=BASE,
                                   REVIEW_RESULT="success", RESULT=compact, EXCLUDED="", RUN_URL="https://example.invalid/run"))
        self.assertEqual(post.returncode, 0, post.stdout + post.stderr)
        bodies = []
        for f in sorted((self.stub / "posted").glob("*.json")):
            sent = json.loads(f.read_text(encoding="utf-8"))
            bodies += [sent.get("body", "")] + [c.get("body", "") for c in sent.get("comments", [])]
        self.assertTrue(bodies, "the post step posted nothing")
        return bodies

    def _render(self, body: str) -> str:
        render = self.tmp / "render.js"
        render.write_text(RENDER_JS, encoding="utf-8")
        return subprocess.run(["node", str(render), str(COMMONMARK)], input=body, capture_output=True,  # nosec B603 B607 - fixed argv
                              text=True, check=True).stdout

    @unittest.skipUnless(shutil.which("node") and (COMMONMARK / "node_modules" / "commonmark").is_dir(),
                         "needs node and commonmark.js (set CLAUDE_REVIEW_COMMONMARK)")
    def test_a_title_at_its_cap_keeps_its_header_bold(self) -> None:
        render = self.tmp / "render-html.js"
        render.write_text(r"""const cm = require(process.argv[2] + "/node_modules/commonmark");
process.stdout.write(new cm.HtmlRenderer().render(new cm.Parser().parse(require("fs").readFileSync(0, "utf8"))));""", encoding="utf-8")
        # A trailing space behind a hidden character: the trim must see the title as clean() leaves it.
        for label, title in {"punctuation at the cap": AT_CAP, "a space at the cap": AT_CAP_SPACE, "a trailing newline": TRAILING_NEWLINE,
                             "a trailing space behind a hidden character": "Fine.  ​",
                             "a trailing em space": "Fine.\u2003", "a trailing ideographic space": "Fine.\u3000"}.items():
            with self.subTest(label):
                run = self._screen("Fine.", title=title)
                self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
                inline = [b for b in self._posted() if b.startswith("**[nit] ")]
                self.assertTrue(inline, "no inline comment was posted")
                html = subprocess.run(["node", str(render), str(COMMONMARK)], input=inline[0], capture_output=True,  # nosec B603 B607 - fixed argv
                                      text=True, check=True).stdout
                self.assertIn("<strong>[nit] ", html, html[:300])

    @unittest.skipUnless(shutil.which("node") and (COMMONMARK / "node_modules" / "commonmark").is_dir(),
                         "needs node and commonmark.js (set CLAUDE_REVIEW_COMMONMARK)")
    def test_a_line_of_spaces_still_separates_paragraphs(self) -> None:
        run = self._screen("First paragraph.\n    \nSecond paragraph.")
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        render = self.tmp / "render-html.js"
        render.write_text(r"""const cm = require(process.argv[2] + "/node_modules/commonmark");
process.stdout.write(new cm.HtmlRenderer().render(new cm.Parser().parse(require("fs").readFileSync(0, "utf8"))));""", encoding="utf-8")
        html = subprocess.run(["node", str(render), str(COMMONMARK)], input=self._posted()[-1], capture_output=True,  # nosec B603 B607 - fixed argv
                              text=True, check=True).stdout
        self.assertIn("<p>Second paragraph", html, html[:400])

    def test_a_stateless_installation_token_is_withheld(self) -> None:
        # GitHub's installation tokens are now ghs_APPID_JWT, about 520 characters, with an underscore after the app ID
        # and a JWT (base64url parts joined by dots) after that; tokens minted before keep the legacy ghs_ + 36 form.
        for label, text in STATELESS.items():
            with self.subTest(label):
                self.assertRegex(_unseen(text), CREDENTIAL, "the test oracle misses this shape")
                run = self._screen(text)
                self.assertNotEqual(run.returncode, 0, f"{label!r} passed the screen")
                self.assertIn("credential-shaped string", run.stdout + run.stderr)

    def test_a_credential_wrapped_across_lines_is_withheld(self) -> None:
        for label, text in WRAPPED.items():
            with self.subTest(label):
                self.assertRegex(_joined(text), CREDENTIAL, "the test oracle misses this shape")
                run = self._screen(text)
                self.assertNotEqual(run.returncode, 0, f"{label!r} passed the screen")
                self.assertIn("credential-shaped string", run.stdout + run.stderr)

    def test_a_credential_split_between_two_fields_is_withheld(self) -> None:
        # Fields are joined with a line break before the screen, so a credential split across them is joined too.
        head, tail = "ghs_1234567_" + FAKE_JWT[:5], FAKE_JWT[5:]
        run = self._screen("The summary ends with " + head, coverage=tail + " and the coverage goes on.")
        self.assertNotEqual(run.returncode, 0, "a credential split between the summary and the coverage passed the screen")
        self.assertIn("credential-shaped string", run.stdout + run.stderr)

    def _publish(self, result: dict[str, Any]) -> tuple[bool, list[str]]:
        """Run the check step, then (if it passed) the post step, on an answer; return whether either withheld it and
        every body posted, with the post step's escapes undone so a test reads what a reader sees."""
        self._fetch(changed_files=1, listed=1)
        check = self._run(_step(self.wf, "review", "check"),
                          self._env(EXEC_FILE=str(self._transcript(result)), CLAUDE_TOKEN=TOKEN))
        if check.returncode != 0:
            return "credential-shaped string" in check.stdout + check.stderr, []
        compact = (self.tmp / "github_output").read_text(encoding="utf-8").split("\n")[1]
        shutil.rmtree(self.stub / "posted", ignore_errors=True)
        post = self._run(_step(self.wf, "post", "Post the review"),
                         self._env(GH_TOKEN="dummy", PR="7", HEAD_SHA=HEAD, BASE_REF="main", BASE_SHA=BASE,
                                   REVIEW_RESULT="success", RESULT=compact, EXCLUDED="", RUN_URL="https://example.invalid/run"))
        bodies = []
        for f in sorted((self.stub / "posted").glob("*.json")):
            sent = json.loads(f.read_text(encoding="utf-8"))
            for body in [sent.get("body", "")] + [c.get("body", "") for c in sent.get("comments", [])]:
                bodies.append(re.sub(r"\\([!-/:-@\[-`{-~])", r"\1", body))
        return post.returncode != 0 and "withheld" in post.stdout + post.stderr, bodies

    def _never_posted(self, result: dict[str, Any], tail: str, label: str) -> None:
        withheld, bodies = self._publish(result)
        self.assertTrue(withheld, f"{label}: the split credential was not withheld")
        self.assertTrue(all(tail not in body for body in bodies), f"{label}: the credential's second half was posted")

    def test_a_credential_split_between_fields_is_withheld_whatever_the_key_order(self) -> None:
        # With no findings, the summary and the coverage line show one after the other; the coverage key comes first
        # in the JSON, so the JSON order doesn't put the halves together, but the order the post job shows them does.
        head, tail = "ghs_12", "34567_" + FAKE_JWT
        self._never_posted({"verdict": "BLOCK", "coverage": tail + " and the coverage goes on.", "findings": [],
                            "summary": "The summary ends with " + head}, tail, "coverage key first")

    def test_a_credential_split_between_a_findings_path_and_title_is_withheld(self) -> None:
        # The summary lists each finding as `path` title, with the path as the post job shows it: hidden characters
        # removed, backticks and control characters made spaces, cut to 500 characters.
        head, tail = "ghs_12", "34567_" + FAKE_JWT
        for label, path in {"a plain path": "src/" + head, "a path cut at 500 characters": "x" * 494 + head + " " + "y" * 50,
                            "a path that ends in a backtick": "src/" + head + "`"}.items():
            with self.subTest(label):
                self._never_posted({"verdict": "BLOCK", "summary": "A summary.", "coverage": "Read everything supplied.",
                                    "findings": [{"line": 0, "title": tail, "body": "A body.", "category": "other",
                                                  "severity": "P2", "path": path}]}, tail, label)

    def test_a_credential_split_between_a_cut_title_and_its_body_is_withheld(self) -> None:
        # The post job cuts a title to 200 characters, so what follows the cut never shows, and the body comes next.
        head, tail = "ghs_12", "34567_" + FAKE_JWT
        self._never_posted({"verdict": "BLOCK", "summary": "A summary.", "coverage": "Read everything supplied.",
                            "findings": [{"line": 0, "title": "x" * 194 + head + " and more words", "body": tail,
                                          "category": "other", "severity": "P2", "path": "src/a.txt"}]}, tail, "cut title")

    def test_a_credential_split_between_the_last_shown_finding_and_the_coverage_is_withheld(self) -> None:
        # The post job sorts findings by severity and shows the coverage line after the last one. The nit comes first
        # in the JSON, so only the post job's sort puts it last, next to the coverage.
        head, tail = "ghs_12", "34567_" + FAKE_JWT
        findings = [{"severity": "nit", "category": "other", "title": "Another title", "body": "It ends " + head, "path": "src/b.txt", "line": 0},
                    {"severity": "P2", "category": "other", "title": "A title", "body": "A body.", "path": "src/a.txt", "line": 0}]
        for order in ("coverage last", "findings last"):
            with self.subTest(order):
                result: dict[str, Any] = {"verdict": "BLOCK", "summary": "A summary."}
                if order == "coverage last":
                    result.update(findings=findings, coverage=tail + " and the coverage goes on.")
                else:
                    result.update(coverage=tail + " and the coverage goes on.", findings=findings)
                self._never_posted(result, tail, order)

    def test_a_credential_split_around_an_inline_finding_is_withheld(self) -> None:
        # A finding posted inline shows only its title in the summary, so its title sits next to what follows it: the
        # next finding's path, or the coverage line.
        head, tail = "ghs_12", "34567_" + FAKE_JWT
        inline = {"severity": "P2", "category": "other", "title": "It ends " + head, "body": "A body.", "path": "src/a.txt", "line": 3}
        cases = {
            "the coverage line": {"verdict": "BLOCK", "coverage": tail + " goes on.", "summary": "A summary.", "findings": [inline]},
            "the next finding's path": {"verdict": "BLOCK", "summary": "A summary.", "coverage": "Read everything supplied.",
                                        "findings": [inline, {"severity": "P3", "category": "other", "title": "B", "body": "B.",
                                                              "path": tail, "line": 0}]},
        }
        for label, result in cases.items():
            with self.subTest(label):
                self._never_posted(result, tail, label)

    def test_a_credential_split_across_the_overflow_list_is_withheld(self) -> None:
        # Past 60,000 characters the summary lists findings by title only, and their bodies go to numbered comments, so
        # the last title in the list sits next to the coverage line.
        head, tail = "ghs_12", "34567_" + FAKE_JWT
        findings = [{"severity": "P2", "category": "other", "title": f"Title {i}", "body": "a body word " * 499, "path": "src/a.txt",
                     "line": 0} for i in range(11)]
        findings[-1]["title"] = "It ends " + head
        self._never_posted({"verdict": "BLOCK", "summary": "A summary.", "findings": findings,
                            "coverage": tail + " goes on."}, tail, "overflow")

    def test_a_credential_split_across_two_comments_is_withheld(self) -> None:
        # The post job screened each comment alone, so a credential split across two comments it posts passed both
        # screens and both halves were posted. Every comment it may post is now screened joined, in posting order,
        # before the first one goes out. All three splits below are made up.
        head, tail = "ghs_12", "34567_" + FAKE_JWT

        def overflow(split: str) -> dict[str, Any]:
            # 8 findings of about 12,000 shown characters each (6,000 escaped dots) overflow the 60,000-character
            # summary into two findings comments of four each: findings 1 to 4, then 5 to 8.
            findings = [{"severity": "P2", "category": "other", "title": f"Title {i}", "body": "." * 6000,
                         "path": "src/a.txt", "line": 0} for i in range(8)]
            summary = "A summary."
            if split == "between two findings comments":
                findings[3]["body"] = "." * (6000 - len(head)) + head
                findings[4]["path"] = tail
            else:
                findings[7]["body"] = "." * (6000 - len(head)) + head
                summary = tail + " goes on."
            return {"verdict": "BLOCK", "summary": summary, "coverage": "Read everything supplied.", "findings": findings}

        inline = {"verdict": "BLOCK", "summary": "A summary.", "coverage": "Read everything supplied.", "findings": [
            {"severity": "P2", "category": "other", "title": "First", "body": "It ends " + head, "path": "src/a.txt", "line": 3},
            {"severity": "P2", "category": "other", "title": tail, "body": "A body.", "path": "src/b.txt", "line": 4}]}
        cases = {"between two findings comments": overflow("between two findings comments"),
                 "between the last findings comment and the summary": overflow("between the last findings comment and the summary"),
                 "between two inline comments": inline}
        self._fetch(changed_files=1, listed=1)
        for label, result in cases.items():
            with self.subTest(label):
                if label != "between two inline comments":
                    # The case must really overflow, and put the halves on either side of a comment boundary.
                    shutil.rmtree(self.stub / "posted", ignore_errors=True)
                    clean = json.loads(json.dumps(result).replace(head, "plain").replace(tail, "plainer"))
                    self._post_compact(json.dumps(clean))
                    bodies = [json.loads(f.read_text(encoding="utf-8"))["body"] for f in sorted((self.stub / "posted").glob("*.json"))]
                    self.assertEqual(len(bodies), 3, f"{label}: the case doesn't post two findings comments and a summary")
                    self.assertIn("plainer", bodies[1] if label == "between two findings comments" else bodies[2])
                post = self._post_compact(json.dumps(result))
                out = post.stdout + post.stderr
                self.assertNotEqual(post.returncode, 0, f"{label}: the run passed")
                self.assertIn("withheld", out)
                posted = [json.loads(f.read_text(encoding="utf-8")) for f in sorted((self.stub / "posted").glob("*.json"))]
                bodies = [re.sub(r"\\([!-/:-@\[-`{-~])", r"\1", body) for sent in posted
                          for body in [sent.get("body", "")] + [c.get("body", "") for c in sent.get("comments", [])]]
                self.assertTrue(all(tail not in body and not body.endswith(head) for body in bodies),
                                f"{label}: half of the split credential was posted")
                self.assertEqual(len(bodies), 1, f"{label}: comments were posted before the screen withheld the rest")
                self.assertIn("withheld", bodies[0])

    def test_a_finding_with_no_path_shows_no_empty_code_span(self) -> None:
        # An empty path showed as `` (two backticks), which renders as literal backticks, not as a path.
        self._fetch(changed_files=1, listed=1)
        compact = json.dumps({"verdict": "BLOCK", "summary": "A summary.", "coverage": "c", "findings": [
            {"severity": "P2", "category": "other", "title": "No file", "body": "A body.", "path": "", "line": 0}]})
        post = self._post_compact(compact)
        self.assertEqual(post.returncode, 1, "the post step didn't end with the BLOCK verdict")
        summary = json.loads(sorted((self.stub / "posted").glob("*.json"))[-1].read_text(encoding="utf-8"))["body"]
        self.assertNotIn("``", summary)
        self.assertIn("1. [P2] [other] (no path) No file", summary)

    def _post_compact(self, compact: str, timeout: int = 300, run_url: str = "https://example.invalid/run") -> subprocess.CompletedProcess[str]:
        shutil.rmtree(self.stub / "posted", ignore_errors=True)
        return self._run(_step(self.wf, "post", "Post the review"),
                         self._env(GH_TOKEN="dummy", PR="7", HEAD_SHA=HEAD, BASE_REF="main", BASE_SHA=BASE,
                                   REVIEW_RESULT="success", RESULT=compact, EXCLUDED="", RUN_URL=run_url), timeout=timeout)

    def test_an_inline_comments_path_reaches_the_api_unchanged(self) -> None:
        # Only bodies lose the post job's marks; a path holding the mark characters goes to the API as written.
        self._fetch(changed_files=1, listed=1)
        path = "src/a\u0001b\u0002c.txt"
        compact = json.dumps({"verdict": "BLOCK", "summary": "A summary.", "coverage": "c",
                              "findings": [{"severity": "P2", "category": "other", "title": "T", "body": "B.", "path": path, "line": 3}]})
        post = self._post_compact(compact)
        self.assertEqual(post.returncode, 1, "the post step didn't end with the BLOCK verdict")
        sent = [json.loads(f.read_text(encoding="utf-8")) for f in sorted((self.stub / "posted").glob("*.json"))]
        paths = [c.get("path") for s in sent for c in s.get("comments", [])]
        self.assertTrue(paths == [path], "the inline comment's path was changed")

    def test_a_long_overflow_layout_stays_fast(self) -> None:
        # 900 short findings, under the output cap and past the summary's 60,000 characters: the layout overflows
        # into findings comments and measures each item once, so it takes seconds.
        self._fetch(changed_files=1, listed=1)
        findings = [{"severity": "P2", "category": "other", "title": f"T{i}", "body": "b " * 15, "path": "src/a.txt", "line": 0}
                    for i in range(900)]
        compact = json.dumps({"verdict": "BLOCK", "summary": "A summary.", "coverage": "c", "findings": findings})
        try:
            post = self._post_compact(compact, timeout=60)
        except subprocess.TimeoutExpired:
            self.fail("laying out 900 findings took over 60 seconds")
        self.assertEqual(post.returncode, 1, "the post step didn't end with the BLOCK verdict")
        posted = sorted((self.stub / "posted").glob("*.json"))
        self.assertGreater(len(posted), 1, "900 findings didn't overflow into findings comments")
        self.assertIn(": BLOCK", json.loads(posted[-1].read_text(encoding="utf-8")).get("body", ""))

    def test_overflow_budget_includes_rendered_summary_and_coverage(self) -> None:
        self._fetch(changed_files=1, listed=1)
        expanded = "\t" * 6 + "[\n"
        for inline in (False, True):
            with self.subTest(inline=inline):
                findings = [
                    {"severity": "P2", "category": "other", "title": f"Finding {index}: " + "t" * 180,
                     "body": f"Finding detail {index:03d}.", "path": f"src/f{index:03d}-" + "a" * 485,
                     "line": 3 if inline else 0}
                    for index in range(100)
                ]
                compact = json.dumps({"verdict": "BLOCK", "summary": "Summary starts.\n" + expanded * 500,
                                      "coverage": "Coverage starts.\n" + expanded * 250, "findings": findings}, separators=(",", ":"))
                self.assertLessEqual(len(compact.encode("utf-8")), 120000, "the fixture exceeds the review input cap")
                run = self._post_compact(compact)
                self.assertEqual(run.returncode, 1, "the post step did not return the BLOCK verdict")
                posted = [json.loads(path.read_text(encoding="utf-8")) for path in sorted((self.stub / "posted").glob("*.json"))]
                summary = posted[-1]["body"]
                self.assertLessEqual(len(summary), 60000, "the rendered verdict exceeds the comment budget")
                self.assertIn(": BLOCK", summary)
                self.assertIn("Summary starts", summary)
                self.assertIn("Coverage starts", summary)
                self.assertIn("https://example.invalid/run", summary)
                self.assertIn("more findings, each in full", summary)
                detail_bodies = [item["body"] for post in posted[:-1] for item in post.get("comments", [post])]
                self.assertTrue(all(len(body) <= 65536 for body in detail_bodies), "a findings comment exceeds GitHub's limit")
                self.assertIn("Finding detail 099", "\n".join(detail_bodies))

    def test_the_overflow_layout_measures_each_item_once(self) -> None:
        # The post step's layout program alone, on 2,000 findings (more than the 120,000-byte input cap lets
        # through, which the layout doesn't depend on). Measuring each item once takes well under a second; measuring
        # the accumulated text again for every item took minutes.
        found = re.search(r"--slurpfile anchored \"\$work/anchored\.json\" '\n(.*?)\n\s*' \"\$work/review\.json\"",
                          _step(self.wf, "post", "Post the review"), re.S)
        self.assertIsNotNone(found, "the post step's layout program wasn't found")
        review = self.tmp / "layout-review.json"
        review.write_text(json.dumps({"verdict": "BLOCK", "summary": "s", "coverage": "c", "findings": [
            {"severity": "P2", "category": "other", "title": f"T{i}", "body": "b " * 10, "dpath": "src/a.txt",
             "path": "src/a.txt", "line": 0} for i in range(2000)]}), encoding="utf-8")
        (self.tmp / "anchored.json").write_text("[]", encoding="utf-8")
        if JQ is None:
            self.skipTest(STEPS_SKIP)
        try:
            run = subprocess.run(  # nosec B603 - fixed argv: jq on the workflow's own program
                [JQ, "--arg", "title", "T", "--arg", "run", "R", "--arg", "base", "B", "--arg", "pr", "7",
                 "--arg", "head", HEAD, "--arg", "base_ref", "main", "--slurpfile", "anchored",
                 str(self.tmp / "anchored.json"), found.group(1), str(review)],
                capture_output=True, text=True, timeout=30, check=False)
        except subprocess.TimeoutExpired:
            self.fail("laying out 2,000 findings took over 30 seconds")
        self.assertEqual(run.returncode, 0, "the layout program failed")
        self.assertGreater(len(json.loads(run.stdout)["parts"]), 1, "2,000 findings didn't overflow into findings comments")

    def test_the_post_job_withholds_a_credential_that_reaches_it(self) -> None:
        # Screened again just before each post, whatever the review job passed.
        self._fetch(changed_files=1, listed=1)
        compact = json.dumps({"verdict": "BLOCK", "summary": "ghs_1234567_" + FAKE_JWT, "coverage": "c", "findings": []})
        shutil.rmtree(self.stub / "posted", ignore_errors=True)
        post = self._run(_step(self.wf, "post", "Post the review"),
                         self._env(GH_TOKEN="dummy", PR="7", HEAD_SHA=HEAD, BASE_REF="main", BASE_SHA=BASE,
                                   REVIEW_RESULT="success", RESULT=compact, EXCLUDED="", RUN_URL="https://example.invalid/run"))
        self.assertNotEqual(post.returncode, 0, "the post job posted a credential")
        posted = [f.read_text(encoding="utf-8") for f in sorted((self.stub / "posted").glob("*.json"))]
        self.assertTrue(all("1234567" not in body for body in posted), "the credential reached a posted body")

    def _left_on_the_pr(self) -> dict[str, str]:
        """Replay the stub's writes: a POST makes comment id n + 1 (the stub's answer), a PATCH replaces that comment's
        body, and a DELETE removes it. What is left is what the PR shows."""
        comments: dict[str, str] = {}
        log = self.stub / "writes.log"
        for line in (log.read_text(encoding="utf-8").splitlines() if log.exists() else []):
            n, method, path = line.split(" ", 2)
            sent = json.loads((self.stub / "posted" / f"{n}.json").read_text(encoding="utf-8"))
            if method == "POST":
                comments[str(int(n) + 1)] = sent.get("body", "")
                continue
            target = path.rsplit("/", 1)[1]
            self.assertEqual(path, f"repos/example/repo/issues/comments/{target}")
            self.assertIn(target, comments, "an edit or delete went to a comment this run didn't post")
            if method == "PATCH":
                comments[target] = sent["body"]
            else:
                self.assertEqual(method, "DELETE", line)
                del comments[target]
        return comments

    def _stub_reset(self) -> None:
        for name in ("writes.log", "refuse-patch", "refuse-delete", "refuse-later-posts", "reject-next-post",
                     "refuse-batch-review", "refuse-later-inline", "refuse-get-comments", "ambiguous-post",
                     "post-id-response", "extra-comments.json", "crlf-comments",
                     "pulls-exit", "pulls-exit.after-post", "pr.after-post.json"):
            (self.stub / name).unlink(missing_ok=True)

    def test_verdict_post_without_valid_comment_id_triggers_recovery(self) -> None:
        self._fetch(changed_files=1, listed=1)
        compact = json.dumps({"verdict": "APPROVE", "summary": "Fine.", "coverage": "Read everything.", "findings": []})
        for response in (b"{", b"{}", b'{"id": 0}', b'{"id": ""}', b'{"id": "abc"}', b'{"id": 1, "note": "bad\xffutf8"}'):
            with self.subTest(response=response):
                self._stub_reset()
                (self.stub / "post-id-response").write_bytes(response)
                post = self._post_compact(compact)
                self.assertEqual(post.returncode, 1, post.stdout + post.stderr)
                self.assertIn("had a verdict post that could not be confirmed", post.stdout)
                shown = self._left_on_the_pr()
                self.assertTrue(shown["1"].startswith(f"Claude review (Opus) at {HEAD}: not a verdict"))
                self.assertTrue(all(": APPROVE" not in body for body in shown.values()))

    def test_a_verdict_posted_as_the_pr_moved_no_longer_reads_as_one(self) -> None:
        # Issue #70: the base commit moves while the verdict comment is posted, the head stays. The check after the post
        # fails the run, and the comment already on the PR, which said APPROVE, must say it is not a verdict. If GitHub
        # refuses that edit, the APPROVE still can't stay readable: the comment is deleted. Only when GitHub refuses the
        # delete too does it stay, and then a note right after it says it is not a verdict.
        compact = json.dumps({"verdict": "APPROVE", "summary": "Fine.", "coverage": "Read everything supplied.", "findings": []})
        for label, refuse, lookup_failed in (
            ("the edit goes through", (), False),
            ("the edit is refused", ("refuse-patch",), False),
            ("the edit and the delete are refused", ("refuse-patch", "refuse-delete"), False),
            ("the lookup fails", (), True),
            ("the lookup fails and the edit is refused", ("refuse-patch",), True),
        ):
            with self.subTest(label):
                self._fetch(changed_files=1, listed=1)
                self._stub_reset()
                pr = json.loads((self.stub / "pr.json").read_text(encoding="utf-8"))
                pr["base"]["sha"] = "3" * 40
                (self.stub / "pr.after-post.json").write_text("" if lookup_failed else json.dumps(pr), encoding="utf-8")
                for name in refuse:
                    (self.stub / name).write_text("", encoding="utf-8")
                post = self._post_compact(compact)
                out = post.stdout + post.stderr
                self.assertNotEqual(post.returncode, 0, "a verdict posted as the PR moved passed the run")
                if lookup_failed:
                    self.assertIn("could not be checked", out)
                    self.assertNotIn("is now  at", out)
                else:
                    self.assertIn("moved as the verdict was posted", out)
                shown = list(self._left_on_the_pr().values())
                self.assertTrue(shown, "the post step left nothing on the PR")
                self.assertTrue(shown[-1].startswith(f"Claude review (Opus) at {HEAD}: not a verdict"),
                                "the last comment on the PR doesn't say the verdict is not one")
                if lookup_failed:
                    self.assertIn("could not be checked", shown[-1])
                    self.assertNotIn("moved", shown[-1])
                if "refuse-delete" in refuse:
                    self.assertIn("::warning::", out)
                    self.assertEqual(len(shown), 2, "the APPROVE comment that GitHub wouldn't change or delete is not followed by one note")
                    continue
                self.assertTrue(all(": APPROVE" not in body for body in shown), "an APPROVE verdict stayed on the PR")

    def test_a_pr_lookup_that_cant_be_trusted_never_leaves_an_approve(self) -> None:
        # The post job looks the PR up before posting, before the verdict, and after it. A lookup that fails or gives
        # anything but one well-formed PR (valid JSON and then garbage, two PR records, a nonzero exit after a good
        # record, or a field padded with spaces, which the shell's read used to strip) can't show the PR still at the
        # reviewed head and base, so the verdict must not stand. Every field is made up.

        def variants() -> dict[str, tuple[str, str | None]]:
            pr = json.loads((self.stub / "pr.json").read_text(encoding="utf-8"))
            one = json.dumps(pr)

            def padded(edit: Callable[[dict[str, Any]], None]) -> str:
                copy_ = json.loads(one)
                edit(copy_)
                return json.dumps(copy_)

            return {
                "valid JSON and then garbage": (one + "\n{not json", None),
                "two PR records": (one + "\n" + one, None),
                "a nonzero exit after a good record": (one, "1"),
                "a head SHA padded with spaces": (padded(lambda p: p["head"].__setitem__("sha", f"  {HEAD}  ")), None),
                "a base SHA padded with spaces": (padded(lambda p: p["base"].__setitem__("sha", f" {BASE} ")), None),
                "a state padded with spaces": (padded(lambda p: p.__setitem__("state", " open ")), None),
                "a base branch padded with spaces": (padded(lambda p: p["base"].__setitem__("ref", " main ")), None),
            }

        compact = json.dumps({"verdict": "APPROVE", "summary": "Fine.", "coverage": "Read everything supplied.", "findings": []})
        self._fetch(changed_files=1, listed=1)
        good = (self.stub / "pr.json").read_text(encoding="utf-8")
        for when in ("before anything is posted", "after the verdict is posted"):
            for label, (answer, code) in variants().items():
                with self.subTest(f"{label}, {when}"):
                    self._stub_reset()
                    shutil.rmtree(self.stub / "posted", ignore_errors=True)
                    (self.stub / "pr.json").write_text(good, encoding="utf-8")
                    if when == "before anything is posted":
                        (self.stub / "pr.json").write_text(answer, encoding="utf-8")
                        if code is not None:
                            (self.stub / "pulls-exit").write_text(code, encoding="utf-8")
                    else:
                        (self.stub / "pr.after-post.json").write_text(answer, encoding="utf-8")
                        if code is not None:
                            (self.stub / "pulls-exit.after-post").write_text(code, encoding="utf-8")
                    post = self._post_compact(compact)
                    out = post.stdout + post.stderr
                    self.assertNotEqual(post.returncode, 0, "the run passed on a PR lookup it can't trust")
                    self.assertIn("could not be checked", out)
                    self.assertNotIn("moved", out)
                    shown = list(self._left_on_the_pr().values())
                    self.assertTrue(all(": APPROVE" not in body for body in shown), "an APPROVE verdict stayed on the PR")
                    if when == "before anything is posted":
                        self.assertEqual(shown, [], "something was posted after a PR lookup the run can't trust")

    def test_raw_nul_bytes_in_pr_lookup_never_leave_an_approve(self) -> None:
        # Bash command substitution drops literal NUL bytes before jq parses the PR JSON, so raw NULs inside head.sha
        # or before the JSON read as valid/fresh unless gh writes directly to a file that jq reads.
        compact = json.dumps({"verdict": "APPROVE", "summary": "Fine.", "coverage": "Read everything supplied.", "findings": []})
        self._fetch(changed_files=1, listed=1)
        good_bytes = (self.stub / "pr.json").read_bytes()
        variants = {
            "raw NUL inside head.sha": good_bytes.replace(HEAD.encode("ascii"), HEAD[:20].encode("ascii") + b"\x00" + HEAD[20:].encode("ascii"), 1),
            "raw NUL before JSON": b"\x00" + good_bytes,
            "raw NUL after JSON": good_bytes + b"\x00",
            "invalid UTF-8": good_bytes.replace(b"someone", b"some\xffone"),
        }
        for when in ("before anything is posted", "after the verdict is posted"):
            for label, payload in variants.items():
                with self.subTest(f"{label}, {when}"):
                    self._stub_reset()
                    shutil.rmtree(self.stub / "posted", ignore_errors=True)
                    (self.stub / "pr.json").write_bytes(good_bytes)
                    if when == "before anything is posted":
                        (self.stub / "pr.json").write_bytes(payload)
                    else:
                        (self.stub / "pr.after-post.json").write_bytes(payload)
                    post = self._post_compact(compact)
                    out = post.stdout + post.stderr
                    self.assertNotEqual(post.returncode, 0, "the run passed on malformed PR JSON")
                    self.assertIn("could not be checked", out)
                    self.assertNotIn("moved", out)
                    shown = list(self._left_on_the_pr().values())
                    self.assertTrue(all(": APPROVE" not in body for body in shown), "an APPROVE verdict stayed on the PR")
                    if when == "before anything is posted":
                        self.assertEqual(shown, [], "something was posted after a malformed PR lookup")

    def test_stale_approve_is_rewritten_even_when_summary_ends_with_token_prefix(self) -> None:
        # End-to-end check -> post: when coverage is empty/whitespace and summary ends with a short token prefix,
        # stale.json (workflow-owned text) must still rewrite the stale APPROVE instead of tripping withheld().
        cases = (
            ("sk-ant-123, empty coverage, PR moved", "sk-ant-123", "", False),
            ("sk-ant-123, whitespace coverage, lookup failed", "sk-ant-123", "   ", True),
            ("ghp_14chars, empty coverage, PR moved", "ghp_" + "1" * 14, "", False),
        )
        for label, prefix, coverage, lookup_failed in cases:
            with self.subTest(label):
                self._fetch(changed_files=1, listed=1)
                self._stub_reset()
                result = {"verdict": "APPROVE", "summary": f"Looks fine; prefix {prefix}", "coverage": coverage, "findings": []}
                check = self._run(_step(self.wf, "review", "check"),
                                  self._env(EXEC_FILE=str(self._transcript(result)), CLAUDE_TOKEN=TOKEN))
                self.assertEqual(check.returncode, 0, check.stdout + check.stderr)
                compact = (self.tmp / "github_output").read_text(encoding="utf-8").split("\n")[1]
                pr = json.loads((self.stub / "pr.json").read_text(encoding="utf-8"))
                pr["base"]["sha"] = "3" * 40
                (self.stub / "pr.after-post.json").write_text("" if lookup_failed else json.dumps(pr), encoding="utf-8")
                post = self._post_compact(compact)
                out = post.stdout + post.stderr
                self.assertNotEqual(post.returncode, 0, "a stale APPROVE passed the run")
                self.assertNotIn("withheld", out, "stale.json falsely tripped withheld()")
                shown = list(self._left_on_the_pr().values())
                self.assertTrue(shown, "the post step left nothing on the PR")
                self.assertTrue(shown[-1].startswith(f"Claude review (Opus) at {HEAD}: not a verdict"),
                                "the stale APPROVE was not rewritten to 'not a verdict'")
                self.assertTrue(all(": APPROVE" not in body for body in shown), "a stale APPROVE stayed on the PR")

    def test_overflow_part_ending_with_short_token_prefix_is_not_falsely_withheld(self) -> None:
        # Plain-form cross-comment joins concatenated the next comment's "Claude review..." header onto Claude's text,
        # falsely withholding an overflow comment ending in ghp_ + 14 chars.
        self._fetch(changed_files=1, listed=1)
        self._stub_reset()
        prefix = "ghp_" + "a" * 14
        findings = [{"severity": "P2", "category": "other", "title": f"Title {i}", "body": "." * 6000,
                     "path": "src/a.txt", "line": 0} for i in range(8)]
        findings[3]["body"] = "." * (6000 - len(prefix)) + prefix
        result = {"verdict": "BLOCK", "summary": "A summary.", "coverage": "Read everything supplied.", "findings": findings}
        check = self._run(_step(self.wf, "review", "check"),
                          self._env(EXEC_FILE=str(self._transcript(result)), CLAUDE_TOKEN=TOKEN))
        self.assertEqual(check.returncode, 0, check.stdout + check.stderr)
        compact = (self.tmp / "github_output").read_text(encoding="utf-8").split("\n")[1]
        post = self._post_compact(compact)
        out = post.stdout + post.stderr
        self.assertEqual(post.returncode, 1, out)
        self.assertNotIn("withheld", out, "a benign overflow part ending in ghp_+14 chars was falsely withheld")
        bodies = [json.loads(f.read_text(encoding="utf-8"))["body"] for f in sorted((self.stub / "posted").glob("*.json"))]
        self.assertEqual(len(bodies), 3, "expected two overflow findings comments plus one summary comment")
        self.assertIn(": BLOCK", bodies[-1])
        self.assertNotIn("withheld", bodies[-1])

    def test_withheld_fallback_after_partial_inline_post_never_completes_a_credential(self) -> None:
        # When the batch inline review is refused, inline comment 1 succeeds ending in ghs_+14 digits, inline comment 2
        # is refused, and the later layout triggers withheld(), joining all posted bodies must not form a credential.
        self._fetch(changed_files=1, listed=1)
        self._stub_reset()
        (self.stub / "refuse-batch-review").write_text("", encoding="utf-8")
        (self.stub / "refuse-later-inline").write_text("", encoding="utf-8")
        prefix = "ghs_" + "1" * 14
        result = {
            "verdict": "BLOCK",
            "summary": "222222 summary text.",
            "coverage": "Read everything supplied.",
            "findings": [
                {"severity": "P2", "category": "other", "title": "First", "body": f"Ends {prefix}", "path": "src/a.txt", "line": 3},
                {"severity": "P2", "category": "other", "title": "! Second", "body": "Second body.", "path": "", "line": 4},
            ],
        }
        check = self._run(_step(self.wf, "review", "check"),
                          self._env(EXEC_FILE=str(self._transcript(result)), CLAUDE_TOKEN=TOKEN))
        self.assertEqual(check.returncode, 0, check.stdout + check.stderr)
        compact = (self.tmp / "github_output").read_text(encoding="utf-8").split("\n")[1]
        post = self._post_compact(compact)
        out = post.stdout + post.stderr
        self.assertNotEqual(post.returncode, 0, "the withheld layout passed")
        self.assertIn("withheld", out)
        posted_files = sorted((self.stub / "posted").glob("*.json"))
        self.assertEqual(len(posted_files), 2, "expected one anchored inline comment and one withheld notice")
        raw_bodies = [json.loads(f.read_text(encoding="utf-8")).get("body", "") for f in posted_files]
        self.assertIn("withheld", raw_bodies[-1])
        unescaped = [
            _unseen("\\".join("".join(part.split("\\")) for part in body.split("\\\\")))
            for body in raw_bodies
        ]
        joined_all = _joined("\n".join(unescaped))
        self.assertIsNone(re.search(CREDENTIAL, joined_all),
                          f"posted bodies joined into a credential shape: {joined_all!r}")

    def test_withheld_notice_still_posts_after_benign_inline_and_overflow_part(self) -> None:
        # When an accepted inline comment ending in ghp_+14 and an overflow part 1 starting "Claude review..." are both
        # posted (allowed by projection screening), a later withhold must still post the safe [withheld] BLOCK notice
        # instead of tripping on the earlier plain-form pair.
        self._fetch(changed_files=1, listed=1)
        self._stub_reset()
        (self.stub / "refuse-batch-review").write_text("", encoding="utf-8")
        (self.stub / "refuse-later-inline").write_text("", encoding="utf-8")
        findings = [
            {"severity": "P2", "category": "other", "title": f"B{i}", "body": "." * 6000, "path": "a/b.txt", "line": 0}
            for i in range(3)
        ] + [
            {"severity": "P2", "category": "other", "title": "B3",
             "body": "." * (6000 - len("sk-ant-12345")) + "sk-ant-12345", "path": "a/b.txt", "line": 0},
            {"severity": "P3", "category": "other", "title": "Inline A",
             "body": "Ends ghp_" + "a" * 14, "path": "a/a.txt", "line": 3},
            {"severity": "P3", "category": "other", "title": "! Second",
             "body": "." * 6000, "path": "222/c.txt", "line": 4},
        ]
        result = {"verdict": "BLOCK", "summary": "OK.", "coverage": "Read everything supplied.", "findings": findings}
        check = self._run(_step(self.wf, "review", "check"),
                          self._env(EXEC_FILE=str(self._transcript(result)), CLAUDE_TOKEN=TOKEN))
        self.assertEqual(check.returncode, 0, check.stdout + check.stderr)
        compact = (self.tmp / "github_output").read_text(encoding="utf-8").split("\n")[1]
        post = self._post_compact(compact)
        out = post.stdout + post.stderr
        self.assertEqual(post.returncode, 1, out)
        self.assertNotIn("could not be posted safely", out)
        self.assertIn("withheld", out)
        posted_files = sorted((self.stub / "posted").glob("*.json"))
        self.assertEqual(len(posted_files), 3,
                         "expected one inline comment, one overflow part, and one [withheld] BLOCK notice")
        bodies = [json.loads(f.read_text(encoding="utf-8")).get("body", "") for f in posted_files]
        self.assertIn("findings in full, part 1 of 2", bodies[1])
        self.assertTrue(bodies[2].startswith(f"[withheld] Claude review (Opus) at {HEAD}: BLOCK"), bodies[2])

    def test_rerun_recovery_leaves_the_previous_attempt_alone(self) -> None:
        self._fetch(changed_files=1, listed=1)
        compact = json.dumps({"verdict": "APPROVE", "summary": "Fine.", "coverage": "Read everything supplied.", "findings": []})
        # Render both attempts from the workflow so dropping the attempt reproduces the collision.
        template = (_post_run_url().replace("${{ github.server_url }}", "https://example.invalid")
                    .replace("${{ github.repository }}", "example/repo").replace("${{ github.run_id }}", "123"))
        first, second = (template.replace("${{ github.run_attempt }}", n) for n in ("1", "2"))
        self.assertEqual(self._post_compact(compact, run_url=first).returncode, 0)
        prior = {"id": 555, "user": {"login": "github-actions[bot]", "type": "Bot"}, "body": self._left_on_the_pr()["1"]}
        for failure, methods in (("reject-next-post", ["POST"]), ("ambiguous-post", ["POST", "PATCH"])):
            with self.subTest(failure):
                self._stub_reset()
                (self.stub / "extra-comments.json").write_text(json.dumps([prior]), encoding="utf-8")
                (self.stub / failure).touch()
                post = self._post_compact(compact, run_url=second)
                self.assertNotEqual(post.returncode, 0)
                writes = (self.stub / "writes.log").read_text(encoding="utf-8").splitlines()
                self.assertFalse(any(line.endswith("/555") for line in writes), writes)
                self.assertEqual([line.split()[1] for line in writes], methods)
                shown = self._left_on_the_pr()
                self.assertEqual(list(shown), ["1"])
                self.assertTrue(shown["1"].startswith(f"Claude review (Opus) at {HEAD}: not a verdict"))
                self.assertIn(second, shown["1"])

    def test_ambiguous_post_and_unrecoverable_stale_approve(self) -> None:
        # (a) If the summary POST writes the comment and exits nonzero before returning .id, the post step must recover
        # the comment ID by run marker and rewrite/delete it so no APPROVE remains.
        # (b) If PATCH+DELETE+note are all refused, or .id is invalid and recovery+note fail, the run exits 1 and any
        # surviving APPROVE body explicitly carries the conditional "not a verdict" validity statement.
        compact = json.dumps({"verdict": "APPROVE", "summary": "Fine.", "coverage": "Read everything supplied.", "findings": []})
        for label, extra_refuse in (
            ("ambiguous POST recovered and rewritten", ()),
            ("ambiguous POST recovered and deleted when PATCH refused", ("refuse-patch",)),
        ):
            with self.subTest(label):
                self._fetch(changed_files=1, listed=1)
                self._stub_reset()
                (self.stub / "ambiguous-post").write_text("", encoding="utf-8")
                for name in extra_refuse:
                    (self.stub / name).write_text("", encoding="utf-8")
                post = self._post_compact(compact)
                self.assertNotEqual(post.returncode, 0, "an ambiguous POST passed the run")
                shown = list(self._left_on_the_pr().values())
                self.assertTrue(shown, "the post step left nothing on the PR")
                self.assertTrue(shown[-1].startswith(f"Claude review (Opus) at {HEAD}: not a verdict"),
                                "the recovered comment was not replaced by 'not a verdict'")
                self.assertTrue(all(": APPROVE" not in body for body in shown),
                                "an APPROVE survived an ambiguous POST")

        unrecoverable_cases: tuple[tuple[str, str | None, tuple[str, ...]], ...] = (
            ("PATCH, DELETE, and note all refused", None, ("refuse-patch", "refuse-delete", "refuse-later-posts")),
            ("invalid id empty string + recovery and note refused", json.dumps({"id": ""}), ("refuse-get-comments", "refuse-later-posts")),
            ("invalid id 0 + recovery and note refused", json.dumps({"id": 0}), ("refuse-get-comments", "refuse-later-posts")),
            ("invalid id abc + recovery and note refused", json.dumps({"id": "abc"}), ("refuse-get-comments", "refuse-later-posts")),
            ("invalid id padded 1 + recovery and note refused", json.dumps({"id": " 1 "}), ("refuse-get-comments", "refuse-later-posts")),
            ("ambiguous POST + recovery and note refused", None, ("ambiguous-post", "refuse-get-comments", "refuse-later-posts")),
        )
        for label, id_resp, flags in unrecoverable_cases:
            with self.subTest(label):
                self._fetch(changed_files=1, listed=1)
                self._stub_reset()
                pr = json.loads((self.stub / "pr.json").read_text(encoding="utf-8"))
                pr["base"]["sha"] = "3" * 40
                (self.stub / "pr.after-post.json").write_text(json.dumps(pr), encoding="utf-8")
                if id_resp is not None:
                    (self.stub / "post-id-response").write_text(id_resp, encoding="utf-8")
                for name in flags:
                    (self.stub / name).write_text("", encoding="utf-8")
                post = self._post_compact(compact)
                self.assertNotEqual(post.returncode, 0, f"{label}: the run passed")
                shown = list(self._left_on_the_pr().values())
                self.assertEqual(len(shown), 1, f"{label}: expected only the surviving APPROVE comment")
                self.assertTrue(shown[0].startswith(f"Claude review (Opus) at {HEAD}: APPROVE"))
                self.assertIn(f"Valid only while PR #7 stays open at {HEAD} into main at {BASE}", shown[0])
                self.assertIn("https://example.invalid/run", shown[0])
                self.assertIn("not a verdict", shown[0])

    def test_stale_approve_recovery_ignores_spoofed_and_other_run_comments(self) -> None:
        # Comment-ID recovery must match only a github-actions[bot] (type Bot) comment whose body exactly equals
        # summary.json (normalizing CRLF), so third-party comments or prefix-colliding run URLs cannot hijack PATCH/DELETE.
        title = f"Claude review (Opus) at {HEAD}"
        default_run = "https://example.invalid/run"

        def rendered_body(verdict: str, run_url: str) -> str:
            valid = (
                f"Valid only while PR #7 stays open at {HEAD} into main at {BASE} and this run passes ({run_url}). "
                "If this run failed or the PR moved, this comment is not a verdict.\n\n"
                if verdict == "APPROVE"
                else ""
            )
            return (
                f"{title}: {verdict}\n\n{valid}Fine\\.\n\nNo findings.\n\n"
                f"Coverage: Read everything supplied\\.\n\nReviewed against base commit {BASE}. Run log: {run_url}"
            )

        def writes() -> list[str]:
            log = self.stub / "writes.log"
            return log.read_text(encoding="utf-8").splitlines() if log.exists() else []

        approve = json.dumps({"verdict": "APPROVE", "summary": "Fine.", "coverage": "Read everything supplied.", "findings": []})
        block = json.dumps({"verdict": "BLOCK", "summary": "Fine.", "coverage": "Read everything supplied.", "findings": []})
        approve_body = rendered_body("APPROVE", default_run)
        spoofed_comments = [
            {"id": 998, "user": {"login": "attacker", "type": "User"},
             "body": f"{title}: APPROVE\n\nSpoofed. Run log: {default_run}"},
            {"id": 999, "user": {"login": "attacker", "type": "User"}, "body": approve_body},
            {"id": 1000, "user": {"login": "github-actions[bot]", "type": "User"}, "body": approve_body},
            {"id": 1001, "user": {"login": "other-bot[bot]", "type": "Bot"}, "body": approve_body},
        ]

        # 1 & 2: Ambiguous POST + hostile comments after real bot comment 1 -> PATCH (or DELETE on refuse-patch) comment 1 only.
        for label, refuse_patch in (("recovers and PATCHes bot comment 1", False), ("recovers and DELETEs bot comment 1", True)):
            with self.subTest(label):
                self._fetch(changed_files=1, listed=1)
                self._stub_reset()
                (self.stub / "ambiguous-post").write_text("", encoding="utf-8")
                (self.stub / "extra-comments.json").write_text(json.dumps(spoofed_comments), encoding="utf-8")
                if refuse_patch:
                    (self.stub / "refuse-patch").write_text("", encoding="utf-8")
                post = self._post_compact(approve)
                self.assertNotEqual(post.returncode, 0, "an ambiguous POST passed the run")
                self.assertEqual(json.loads((self.stub / "posted" / "000.json").read_text(encoding="utf-8"))["body"], approve_body)
                log_lines = writes()
                for bad_id in ("998", "999", "1000", "1001"):
                    self.assertFalse(any(line.endswith(f"/issues/comments/{bad_id}") for line in log_lines),
                                     f"recovery targeted spoofed comment {bad_id}: {log_lines}")
                expected_verb = "DELETE" if refuse_patch else "PATCH"
                self.assertTrue(any(f" {expected_verb} repos/example/repo/issues/comments/1" in line for line in log_lines),
                                f"expected {expected_verb} on comment 1, got {log_lines}")
                shown = list(self._left_on_the_pr().values())
                self.assertTrue(shown and shown[-1].startswith(f"{title}: not a verdict"))
                self.assertTrue(all(": APPROVE" not in body for body in shown), "an APPROVE stayed on the PR")

        # 3: Rejected POST (APPROVE and BLOCK) + third-party comment 777 -> zero PATCH/DELETE on 777; posts fallback note.
        for verdict, payload in (("APPROVE", approve), ("BLOCK", block)):
            with self.subTest(f"rejected {verdict} POST ignores third-party comment 777"):
                self._fetch(changed_files=1, listed=1)
                self._stub_reset()
                (self.stub / "reject-next-post").write_text("", encoding="utf-8")
                (self.stub / "extra-comments.json").write_text(json.dumps([
                    {"id": 777, "user": {"login": "attacker", "type": "User"}, "body": rendered_body(verdict, default_run)},
                ]), encoding="utf-8")
                post = self._post_compact(payload)
                self.assertNotEqual(post.returncode, 0, f"a rejected {verdict} POST passed the run")
                log_lines = writes()
                self.assertFalse(any(" PATCH " in line or " DELETE " in line for line in log_lines),
                                 f"rejected POST mutated an existing comment: {log_lines}")
                shown = list(self._left_on_the_pr().values())
                self.assertEqual(len(shown), 1, f"expected only the fallback note, got {shown}")
                self.assertTrue(shown[0].startswith(f"{title}: not a verdict"))

        # 4: Rejected POST with runs/123 + bot comment 555 carrying runs/1234 -> zero PATCH/DELETE on 555; posts fallback note.
        with self.subTest("rejected POST ignores bot comment from prefix-colliding run URL"):
            self._fetch(changed_files=1, listed=1)
            self._stub_reset()
            (self.stub / "reject-next-post").write_text("", encoding="utf-8")
            (self.stub / "extra-comments.json").write_text(json.dumps([
                {"id": 555, "user": {"login": "github-actions[bot]", "type": "Bot"},
                 "body": rendered_body("APPROVE", "https://example.invalid/actions/runs/1234")},
            ]), encoding="utf-8")
            post = self._post_compact(approve, run_url="https://example.invalid/actions/runs/123")
            self.assertNotEqual(post.returncode, 0, "a rejected POST passed the run")
            log_lines = writes()
            self.assertFalse(any(" PATCH " in line or " DELETE " in line for line in log_lines),
                             f"prefix-colliding run URL mutated comment 555: {log_lines}")
            shown = list(self._left_on_the_pr().values())
            self.assertEqual(len(shown), 1, f"expected only the fallback note, got {shown}")
            self.assertTrue(shown[0].startswith(f"{title}: not a verdict"))
            self.assertIn("https://example.invalid/actions/runs/123", shown[0])

        # 5: Ambiguous POST where GET /comments returns bot comment 1 with CRLF line endings -> matches and PATCHes comment 1.
        with self.subTest("ambiguous POST recovers bot comment 1 with CRLF line endings"):
            self._fetch(changed_files=1, listed=1)
            self._stub_reset()
            (self.stub / "ambiguous-post").write_text("", encoding="utf-8")
            (self.stub / "crlf-comments").write_text("", encoding="utf-8")
            post = self._post_compact(approve)
            self.assertNotEqual(post.returncode, 0, "an ambiguous POST passed the run")
            log_lines = writes()
            self.assertTrue(any(" PATCH repos/example/repo/issues/comments/1" in line for line in log_lines),
                            f"CRLF comment 1 was not recovered and PATCHed: {log_lines}")
            shown = list(self._left_on_the_pr().values())
            self.assertEqual(len(shown), 1)
            self.assertTrue(shown[0].startswith(f"{title}: not a verdict"))
            self.assertTrue(all(": APPROVE" not in body for body in shown), "an APPROVE stayed on the PR")

    def test_ordinary_text_across_lines_still_passes(self) -> None:
        run = self._screen("Fine.\nThe gh CLI and an sk- prefix are named here,\n  across lines, with no credential.")
        self.assertEqual(run.returncode, 0, "ordinary multi-line review text was withheld")

    def test_literal_backslashes_are_not_falsely_withheld(self) -> None:
        # clean() doubles literal backslashes so GitHub shows them; the post screen unescapes clean()'s
        # escapes without dropping literal backslashes, so literal-backslash prose isn't falsely withheld.
        for label, text in (("backslash escapes", HIDDEN["backslash escapes"]),
                            ("windows path", r"C:\Users\ghs_short\very_long_folder_name_here")):
            with self.subTest(label):
                run = self._screen(text)
                self.assertEqual(run.returncode, 0, f"{label!r} was withheld by check: " + run.stdout + run.stderr)
                self._posted()

    def test_the_screen_and_the_oracle_match_the_same_shapes(self) -> None:
        # The check step screens with grep and with jq, and the post step screens again before each post; all three
        # must use the pattern these tests prove. (The gate names no path, so it has no screen of its own.)
        self.assertEqual(_workflow_text().count(CREDENTIAL), 3, "the workflow's screen patterns differ from CREDENTIAL")

    def test_text_hidden_by_invisible_characters_is_withheld(self) -> None:
        for label, text in INVISIBLE.items():
            with self.subTest(label):
                run = self._screen(text)
                self.assertNotEqual(run.returncode, 0, f"{label!r} passed the screen")
                self.assertIn("credential-shaped string", run.stdout + run.stderr)

    @unittest.skipUnless(shutil.which("node") and (COMMONMARK / "node_modules" / "commonmark").is_dir(),
                         "needs node and commonmark.js (set CLAUDE_REVIEW_COMMONMARK)")
    def test_what_is_posted_shows_as_written_and_never_as_a_credential(self) -> None:
        for label, text in {**HIDDEN, "plain review text": PLAIN, "indented review text": INDENTED, "review text that starts indented": STARTS_INDENTED}.items():
            with self.subTest(label):
                run = self._screen(text)
                if run.returncode != 0 and label not in ("plain review text", "indented review text", "review text that starts indented"):
                    self.assertIn("credential-shaped string", run.stdout + run.stderr)
                    continue  # withheld: nothing leaves the review job
                self.assertEqual(run.returncode, 0, f"{label!r} was withheld: " + run.stdout + run.stderr)
                shown = [self._render(body) for body in self._posted()]
                for one in shown:
                    self.assertIsNone(re.search(CREDENTIAL, one), f"{label!r} shows as a credential: {one!r}")
                    self.assertNotIn(TOKEN, one)
                # The summary shows the text exactly as written (spaces folded, a zero-width space after each @).
                summary = " ".join(shown[-1].replace("\u200b", "").split())
                self.assertIn(" ".join(_unseen(text).split()), summary, f"{label!r} doesn't show as written")
                if "\\" not in text:  # no escape may show: an indented line must not become a code block
                    self.assertNotIn("\\", shown[-1], f"{label!r} shows an escape")


@unittest.skipUnless(STEPS_RUN, STEPS_SKIP)
class ResolveTest(unittest.TestCase):
    """The resolve job pins the head and base every later step names, so it takes them only from one well-formed PR."""

    setUp = CoverageTest.setUp
    _env = CoverageTest._env
    _run = CoverageTest._run
    _fetch = CoverageTest._fetch

    def _resolve(self, event: str = "workflow_dispatch") -> tuple[subprocess.CompletedProcess[str], dict[str, str]]:
        run = self._run(_step(self.wf, "resolve", "pr"),
                        self._env(GH_TOKEN="dummy", EVENT=event, PR_INPUT="7", PR_TARGET="",
                                  RUN_TITLE="Claude Review Signal for PR 7", RUN_PRS='[{"number":7}]', GITHUB_SHA="5" * 40))
        lines = (self.tmp / "github_output").read_text(encoding="utf-8").splitlines()
        return run, dict(line.split("=", 1) for line in lines if "=" in line)

    def test_the_pin_takes_each_field_as_the_api_wrote_it(self) -> None:
        # Made-up PR records. The shell's read split the lookup's one line on spaces, which dropped a field's
        # surrounding spaces (and read only the first line), so a padded or extended field was pinned as a clean one.
        self._fetch(changed_files=1, listed=1, run_step=False)
        pr = json.loads((self.stub / "pr.json").read_text(encoding="utf-8"))
        run, out = self._resolve()
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertEqual((out.get("head"), out.get("base"), out.get("base_ref"), out.get("context")), (HEAD, BASE, "main", BASE))

        def edited(edit: Callable[[dict[str, Any]], None]) -> str:
            changed = copy.deepcopy(pr)
            edit(changed)
            return json.dumps(changed)

        one = json.dumps(pr)
        cases: dict[str, tuple[str, str | None]] = {
            "a head SHA padded with spaces": (edited(lambda p: p["head"].__setitem__("sha", f"  {HEAD}  ")), None),
            "a base SHA padded with spaces": (edited(lambda p: p["base"].__setitem__("sha", f" {BASE}")), None),
            "a base branch padded with spaces": (edited(lambda p: p["base"].__setitem__("ref", " main ")), None),
            "a base branch with a line break": (edited(lambda p: p["base"].__setitem__("ref", "main\nother")), None),
            "valid JSON and then garbage": (one + "\n{not json", None),
            "two PR records": (one + "\n" + one, None),
            "a nonzero exit after a good record": (one, "1"),
        }
        for label, (answer, code) in cases.items():
            with self.subTest(label):
                (self.stub / "pr.json").write_text(answer, encoding="utf-8")
                (self.stub / "pulls-exit").unlink(missing_ok=True)
                if code is not None:
                    (self.stub / "pulls-exit").write_text(code, encoding="utf-8")
                run, out = self._resolve()
                self.assertNotEqual(run.returncode, 0, f"{label}: the PR was pinned")
                self.assertIn("returned no usable head or base commit", run.stdout + run.stderr)
                self.assertEqual(out.get("head", ""), "", f"{label}: a head was pinned")

    def test_a_closed_or_non_open_pr_is_not_pinned(self) -> None:
        # On workflow_dispatch, a closed or merged PR must not be pinned: its historical base.sha can predate
        # .github/claude-review-config.json and reach Claude.
        self._fetch(changed_files=1, listed=1, run_step=False)
        pr = json.loads((self.stub / "pr.json").read_text(encoding="utf-8"))
        for label, edit in (
            ("closed", lambda p: p.__setitem__("state", "closed")),
            ("merged", lambda p: p.__setitem__("state", "merged")),
            ("null", lambda p: p.__setitem__("state", None)),
            ("missing", lambda p: p.pop("state", None)),
            ("padded open", lambda p: p.__setitem__("state", " open ")),
        ):
            with self.subTest(label):
                changed = copy.deepcopy(pr)
                edit(changed)
                (self.stub / "pr.json").write_text(json.dumps(changed), encoding="utf-8")
                (self.stub / "pulls-exit").unlink(missing_ok=True)
                run, out = self._resolve()
                self.assertNotEqual(run.returncode, 0, f"{label}: non-open PR was pinned")
                self.assertEqual(out, {}, f"{label}: resolve emitted outputs for a non-open PR")

    def test_raw_nul_bytes_in_pr_json_are_refused(self) -> None:
        # Bash command substitution drops raw NUL bytes before jq parses the PR JSON; resolve must read gh's stdout
        # through a file so literal NUL bytes inside head.sha or before the JSON fail validation.
        self._fetch(changed_files=1, listed=1, run_step=False)
        good_bytes = (self.stub / "pr.json").read_bytes()
        variants = {
            "raw NUL inside head.sha": good_bytes.replace(HEAD.encode("ascii"), HEAD[:20].encode("ascii") + b"\x00" + HEAD[20:].encode("ascii"), 1),
            "raw NUL before JSON": b"\x00" + good_bytes,
            "raw NUL after JSON": good_bytes + b"\x00",
            "invalid UTF-8": good_bytes.replace(b"someone", b"some\xffone"),
        }
        # This PR is ineligible for workflow_run, so only the first lookup can reject malformed bytes.
        for event in ("workflow_dispatch", "workflow_run"):
            for label, payload in variants.items():
                with self.subTest(event=event, case=label):
                    (self.stub / "pr.json").write_bytes(payload)
                    run, out = self._resolve(event)
                    self.assertNotEqual(run.returncode, 0, "resolve accepted malformed PR JSON")
                    self.assertEqual(out, {}, "resolve emitted outputs on malformed PR JSON")


# Files in the fixture base checkout, with made-up text; the config below excludes the first three.
CHECKOUT_FILES = ("docs/licensed-data/a.txt", "docs/licensed-data/sub/b.txt", "catalog/metrics.json", "catalog/other.json",
                  "docs/licensed-data-old/c.txt", "src/a.txt", ".github/claude-review-prompt.md")
EXCLUDED_GONE = ("docs/licensed-data", "catalog/metrics.json")
CONTEXT = "4" * 40
MERGE_BASE = "3" * 40


def _git_blob(data: bytes) -> str:
    """The git blob SHA of these bytes, as GitHub's compare and trees APIs report a file's sha."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data, usedforsecurity=False).hexdigest()


def _change(filename: str, status: str = "modified", previous: str | None = None) -> dict[str, Any]:
    entry = {"filename": filename, "status": status, "sha": "a" * 40, "additions": 1, "deletions": 0, "changes": 1}
    if previous is not None:
        entry["previous_filename"] = previous
    return entry


@unittest.skipUnless(STEPS_RUN, STEPS_SKIP)
class ExclusionTest(unittest.TestCase):
    """A repo's review config keeps its excluded paths from the session: they leave the base checkout, and when the
    config lists any excluded path, no change reaches Claude (every PR goes to a person)."""

    tmp: Path  # Initialized by CoverageTest.setUp.
    _env = CoverageTest._env
    _run = CoverageTest._run
    _fetch = CoverageTest._fetch
    _transcript = CoverageTest._transcript
    _check = CoverageTest._check

    def setUp(self) -> None:
        CoverageTest.setUp(self)  # type: ignore[arg-type]
        self.repo = self.tmp / "repo"
        self.paths_file = self.tmp / "claude-review-excluded.json"
        for rel in CHECKOUT_FILES:
            (self.repo / rel).parent.mkdir(parents=True, exist_ok=True)
            (self.repo / rel).write_text(f"made-up text for {rel}\n", encoding="utf-8")

    def _config(self, data: bytes | None) -> None:
        if data is not None:
            (self.repo / CONFIG).write_bytes(data)

    def _need_case_sensitive_scratch(self) -> None:
        # Case-variant tests put docs and Docs side by side, which a case-insensitive scratch folder merges.
        probe = self.tmp / "x"
        probe.write_bytes(b"")
        folded = (self.tmp / "X").exists()
        probe.unlink()
        if folded:
            self.fail("the scratch folder is on a case-insensitive filesystem: point TMPDIR at a case-sensitive volume")

    def _outputs(self) -> dict[str, str]:
        lines = (self.tmp / "github_output").read_text(encoding="utf-8").splitlines()
        return dict(line.split("=", 1) for line in lines if "=" in line and "<<" not in line)

    def _exclude(self) -> tuple[subprocess.CompletedProcess[str], dict[str, str]]:
        run = self._run(_step(self.wf, "review", "exclude"), self._env(PATHS_FILE=str(self.paths_file)), cwd=self.repo)
        return run, self._outputs()

    def _gate(self, paths: str | None = None, context: str = BASE, **extra: str) -> tuple[subprocess.CompletedProcess[str], dict[str, str]]:
        if paths is not None:
            self.paths_file.write_text(paths, encoding="utf-8")
        env = self._env(GH_TOKEN="dummy", PR="7", HEAD_SHA=HEAD, BASE_SHA=BASE, CONTEXT_SHA=context, PATHS_FILE=str(self.paths_file))
        env.update(extra)
        run = self._run(_step(self.wf, "review", "gate"), env)
        return run, self._outputs()

    def _job(self, config: bytes | None, changes: list[dict[str, Any]], changed_files: Any = "listed",
             head: str = HEAD, base_in_pr: str | None = None, listed: int = 1, committed: dict[str, bytes] | None = None,
             merge_base: dict[str, bytes] | None = None, context: dict[str, bytes] | None = None,
             tree_fault: tuple[str, str] | None = None) -> dict[str, Any]:
        """Run the review job's steps from the exclude step through the fetch, in order, matching GitHub Actions'
        contract: a failed job drops its job outputs, and a post-gate step runs unless its if guards on excluded.
        The base tree holds the checkout's files as committed (committed overrides a path's bytes); merge_base and
        context give a separate merge base or context commit whose tree differs from the base's at those paths, and
        tree_fault ("cut" or "missing", commit) leaves one tree truncated or unreadable."""
        self._config(config)
        self._fetch(changed_files=len(changes) + listed if changed_files == "listed" else changed_files,
                    listed=listed, head=head, extra=changes, run_step=False)
        compare = json.loads((self.stub / "compare.json").read_text(encoding="utf-8"))
        # GitHub gives every changed file a blob SHA (a removed file's old blob); the fixture's removed padding has none.
        for i, f in enumerate(compare["files"]):
            if f["filename"].startswith("gone/") and f.get("sha") is None:
                f["sha"] = f"{i + 1:040x}"
        entries = {rel.as_posix(): {"path": rel.as_posix(), "mode": "100644", "type": "blob", "sha": _git_blob((self.repo / rel).read_bytes())}
                   for rel in (p.relative_to(self.repo) for p in self.repo.rglob("*") if p.is_file())}
        for rel, data in (committed or {}).items():
            entries[rel] = {"path": rel, "mode": "100644", "type": "blob", "sha": _git_blob(data)}
        base_tree = json.loads((self.stub / "trees" / f"{BASE}.json").read_text(encoding="utf-8"))
        for e in base_tree["tree"]:
            entries[e["path"]] = {**e, "sha": entries.get(e["path"], {}).get("sha", "b" * 40)}
        base_tree["tree"] = list(entries.values())
        (self.stub / "trees" / f"{BASE}.json").write_text(json.dumps(base_tree), encoding="utf-8")
        for sha, changed in ((MERGE_BASE, merge_base), (CONTEXT, context)):
            if changed is not None:
                tree = {**entries, **{rel: {"path": rel, "mode": "100644", "type": "blob", "sha": _git_blob(data)} for rel, data in changed.items()}}
                (self.stub / "trees" / f"{sha}.json").write_text(json.dumps({"sha": sha, "tree": list(tree.values()), "truncated": False}), encoding="utf-8")
        if merge_base is not None:
            compare["merge_base_commit"]["sha"] = MERGE_BASE
        (self.stub / "compare.json").write_text(json.dumps(compare), encoding="utf-8")
        if tree_fault is not None:
            fault, sha = tree_fault
            target = self.stub / "trees" / f"{sha}.json"
            if fault == "missing":
                target.unlink()
            else:
                target.write_text(json.dumps({**json.loads(target.read_text(encoding="utf-8")), "truncated": True}), encoding="utf-8")
        if base_in_pr is not None:
            pr = json.loads((self.stub / "pr.json").read_text(encoding="utf-8"))
            pr["base"]["sha"] = base_in_pr
            (self.stub / "pr.json").write_text(json.dumps(pr), encoding="utf-8")
        for blob in {c["sha"] for c in changes if c.get("sha")}:
            (self.stub / "blobs" / blob).write_text("made-up text\n", encoding="utf-8")
        ran: dict[str, Any] = {"outputs": {}}
        run, out = self._exclude()
        ran["exclude"] = run
        ran["exclude_outputs"] = out
        if run.returncode != 0:
            return ran
        run, gate_out = self._gate(context=CONTEXT if context is not None else BASE)
        ran["gate"] = run
        if run.returncode != 0:
            # GitHub Actions drops a failed job's outputs, so downstream jobs see an empty string.
            return ran
        ran["outputs"] = gate_out
        cond, err = _fetch_step_if(self.wf)
        if err is not None or cond is None:
            self.fail(err)
        if cond == "${{ success() && steps.gate.outputs.excluded == '' }}" and gate_out.get("excluded", "") != "":
            return ran
        ran["fetch"] = self._run(_step(self.wf, "review", "Fetch the change"),
                                 self._env(GH_TOKEN="dummy", PR="7", HEAD_SHA=HEAD, BASE_SHA=BASE))
        return ran

    def _post(self, excluded: str, review_result: str = "success") -> tuple[subprocess.CompletedProcess[str], list[str]]:
        """The post job after a review job the gate stopped: no result, the review job's result, and the gate's output."""
        post = self._run(_step(self.wf, "post", "Post the review"),
                         self._env(GH_TOKEN="dummy", PR="7", HEAD_SHA=HEAD, BASE_REF="main", BASE_SHA=BASE,
                                   REVIEW_RESULT=review_result, RESULT="", EXCLUDED=excluded, RUN_URL="https://example.invalid/run"))
        bodies = [json.loads(f.read_text(encoding="utf-8")).get("body", "") for f in sorted((self.stub / "posted").glob("*.json"))]
        return post, bodies

    def test_no_config_reviews_as_today(self) -> None:
        ran = self._job(None, [_change("docs/licensed-data/a.txt")])
        self.assertEqual(ran["exclude"].returncode, 0, "the exclude step failed with no config")
        for rel in CHECKOUT_FILES:
            self.assertTrue((self.repo / rel).exists(), "a file left the checkout with no config")
        self.assertEqual(ran["gate"].returncode, 0, "the gate stopped a change with no config")
        self.assertNotIn("excluded", ran["outputs"])
        self.assertEqual(ran["fetch"].returncode, 0, "the fetch failed")
        self.assertTrue((self.ctx / "pr.diff").exists())
        self.assertEqual(self._check("APPROVE")["verdict"], "APPROVE")
        # With no config the gate makes no API call at all: it passes without the stub gh on PATH.
        run, out = self._gate("[]", PATH=f"{self.tools}:/usr/bin:/bin")
        self.assertEqual(run.returncode, 0, "the gate needed gh with no exclusions")
        self.assertNotIn("excluded", out)

    def test_excluded_files_and_folders_leave_the_checkout(self) -> None:
        self._config(CONFIG_OK)
        run, out = self._exclude()
        self.assertEqual(run.returncode, 0, "the exclude step failed on a valid config")
        for rel in EXCLUDED_GONE:
            self.assertFalse((self.repo / rel).exists() or (self.repo / rel).is_symlink(), "an excluded path is still in the checkout")
        self.assertFalse((self.repo / CONFIG).exists() or (self.repo / CONFIG).is_symlink(), "the raw review config stayed in the checkout")
        for rel in ("catalog/other.json", "docs/licensed-data-old/c.txt", "src/a.txt", ".github/claude-review-prompt.md"):
            self.assertTrue((self.repo / rel).exists(), "a path the config doesn't name left the checkout")
        self.assertNotIn("paths", out, "exclude must not write raw paths to step outputs")
        self.assertTrue(self.paths_file.is_file(), "exclude did not write PATHS_FILE")
        self.assertEqual(json.loads(self.paths_file.read_text(encoding="utf-8")), ["docs/licensed-data", "catalog/metrics.json"])

    def test_excluded_case_variants_leave_the_checkout(self) -> None:
        # The gate folds ASCII letter case, so checkout deletion must also remove case-variant files and folders on
        # case-sensitive Linux filesystems, including multiple case variants side by side.
        self._need_case_sensitive_scratch()
        (self.repo / "Docs" / "LICENSED-DATA").mkdir(parents=True)
        (self.repo / "Docs" / "LICENSED-DATA" / "extra.txt").write_text("made-up text\n", encoding="utf-8")
        (self.repo / "METRICS.JSON").write_text("made-up text\n", encoding="utf-8")
        cfg = _cfg([_entry("DOCS/Licensed-Data/"), _entry("CATALOG/METRICS.JSON", "generated"), _entry("metrics.json", "generated")])
        self._config(cfg)
        run, out = self._exclude()
        self.assertEqual(run.returncode, 0, "the exclude step failed on case-variant config entries: " + run.stdout + run.stderr)
        for gone in ("docs/licensed-data", "Docs/LICENSED-DATA", "catalog/metrics.json", "METRICS.JSON"):
            self.assertFalse((self.repo / gone).exists() or (self.repo / gone).is_symlink(), f"{gone} stayed in the checkout")
        for kept in ("catalog/other.json", "docs/licensed-data-old/c.txt", "src/a.txt"):
            self.assertTrue((self.repo / kept).exists(), f"{kept} left the checkout")
        self.assertNotIn("paths", out, "exclude must not write raw paths to step outputs")
        self.assertTrue(self.paths_file.is_file(), "exclude did not write PATHS_FILE")
        self.assertEqual(json.loads(self.paths_file.read_text(encoding="utf-8")), ["DOCS/Licensed-Data", "CATALOG/METRICS.JSON", "metrics.json"])

    def _assert_routed(self, ran: dict[str, Any], label: str) -> None:
        """With any excluded path in the config, the review never starts: the gate hands the post job its fixed
        value without matching anything, nothing is fetched, and the post job posts the fixed text that a person must
        review the PR, ending the run not reviewed (BLOCK, failed), never APPROVE."""
        self.assertEqual(ran["exclude"].returncode, 0, f"{label}: the exclude step failed: " + ran["exclude"].stdout + ran["exclude"].stderr)
        self.assertIn("gate", ran, f"{label}: the gate did not run")
        # The gate exits 0 so GitHub Actions keeps jobs.review.outputs.excluded for the post job, while every step
        # after the gate is skipped by its if condition.
        self.assertEqual(ran["gate"].returncode, 0, f"{label}: the gate failed instead of handing off to post: " + ran["gate"].stdout + ran["gate"].stderr)
        self.assertIn("A person must review", ran["gate"].stdout + ran["gate"].stderr)
        self.assertEqual(ran["outputs"].get("excluded"), "person", f"{label}: the gate did not route the PR to a person")
        self.assertNotIn("fetch", ran, f"{label}: the change was fetched")
        self.assertFalse((self.ctx / "head").exists() or (self.ctx / "pr.diff").exists(), f"{label}: head/ or pr.diff was written")
        self.assertFalse(self.paths_file.exists() or self.paths_file.is_symlink(), f"{label}: the gate left PATHS_FILE on disk")
        post, bodies = self._post(ran["outputs"]["excluded"], review_result="success")
        self.assertNotEqual(post.returncode, 0, f"{label}: the post job passed")
        self.assertEqual(len(bodies), 1, f"{label}: the post job did not post one comment")
        self.assertEqual(bodies[0], f"Claude review (Opus) at {HEAD}: BLOCK\n\n" + ROUTED_TEXT + " Run log: https://example.invalid/run",
                         f"{label}: the comment is not the fixed text")
        shutil.rmtree(self.stub / "posted", ignore_errors=True)

    def _gate_without_the_api(self, paths: str) -> tuple[subprocess.CompletedProcess[str], dict[str, str], bool]:
        """Run the gate with a gh first on PATH that records any call and fails, so a test can show the gate matched
        nothing and fetched nothing through the API."""
        poison = self.tmp / "poison"
        poison.mkdir(exist_ok=True)
        marker = self.tmp / "gh-called"
        marker.unlink(missing_ok=True)
        (poison / "gh").write_bytes(b'#!/bin/sh\necho called >> ' + _sh_quote_bytes(os.fsencode(str(marker))) + b'\nexit 99\n')
        (poison / "gh").chmod(0o755)
        run, out = self._gate(paths, PATH=f"{poison}:{self.tools}:/usr/bin:/bin")
        return run, out, marker.exists()

    def test_gate_refuses_raw_nul_and_invalid_utf8_paths_file(self) -> None:
        run, out = self._gate("[]")
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertNotIn("excluded", out)
        for data in (b"[]\x00", b'["a\xffb"]'):
            with self.subTest(data=data):
                self.paths_file.write_bytes(data)
                run, out = self._gate()
                self.assertNotEqual(run.returncode, 0, "the gate accepted malformed excluded-path bytes")
                self.assertIn("The excluded-path list could not be read, so this review does not run", run.stdout)
                self.assertNotIn("excluded", out)

    def test_with_any_excluded_path_every_change_goes_to_a_person(self) -> None:
        # No matching can catch every way excluded content can be changed and moved (#79's near-copies: re-encoded,
        # wrapped, one byte changed, under a new path), so a repo whose config lists any excluded path gets no
        # automated review at all: whatever the change, and whatever its file list, a person reviews it.
        metrics = b"made-up metrics, not real data\n"
        mb = _git_blob(metrics)
        long_dir = "/".join(["d" * 40] * 12)
        cases: dict[str, tuple[list[dict[str, Any]], dict[str, Any]]] = {
            # Names of excluded paths, in any spelling the old gate matched.
            "a file added in an excluded folder": ([_change("docs/licensed-data/new.txt", "added")], {}),
            "an excluded file changed": ([_change("catalog/metrics.json")], {}),
            "an excluded file renamed away": ([_change("catalog/moved.json", "renamed", previous="catalog/metrics.json")], {}),
            "an excluded path in another letter case": ([_change("DOCS/Licensed-Data/x.txt", "added")], {}),
            "a submodule gitlink ancestor of an excluded path": ([_change("modules/vendor")], {}),
            # Exact copies, which the old gate matched by blob SHA.
            "a copy added under a new name": ([{**_change("src/copy.json", "added"), "sha": mb}], {}),
            "a file whose old side is an excluded file's bytes": ([_change("src/b.txt")], {"committed": {"src/b.txt": metrics}}),
            # Near-copies, which no blob SHA matches (made-up bytes; their blobs differ from the excluded file's).
            "the excluded bytes re-encoded as base64": ([{**_change("src/data.b64", "added"), "sha": _git_blob(b"bWFkZS11cCBtZXRyaWNz\n")}], {}),
            "the excluded bytes wrapped in a prefix and suffix": ([{**_change("src/wrapped.txt", "added"),
                                                                   "sha": _git_blob(b"begin\n" + metrics + b"end\n")}], {}),
            "the excluded bytes with one byte changed": ([{**_change("src/near.json", "added"), "sha": _git_blob(metrics.replace(b"m", b"M", 1))}], {}),
            # Changes that touch nothing excluded at all.
            "a sibling whose name starts like an excluded folder": ([_change("docs/licensed-data-old/c.txt")], {}),
            "a file that copies nothing excluded": ([{**_change("src/new.json", "added"), "sha": _git_blob(b"other made-up bytes\n")}], {}),
            "a rename that touches nothing excluded": ([_change("src/new.txt", "renamed", previous="src/old.txt")], {}),
            "an empty file added": ([{**_change("src/empty.txt", "added"), "sha": _git_blob(b"")}], {}),
            # File lists the old gate couldn't check; the routing needs no list at all.
            "a changed file with a null sha": ([{**_change("src/c.txt", "added"), "sha": None}], {}),
            "a changed file with a malformed sha": ([{**_change("src/c.txt", "added"), "sha": "not-a-sha"}], {}),
            "a base tree cut short": ([_change("src/c.txt", "added")], {"tree_fault": ("cut", BASE)}),
            "a list short of the PR's count": ([_change("src/b.txt")], {"changed_files": 9}),
            "no usable count": ([_change("src/b.txt")], {"changed_files": None}),
            "300 files at the compare API cap": ([_change(f"src/f{i}.txt") for i in range(299)], {"changed_files": 300}),
            "291 changed files with long names": ([_change(f"{long_dir}/file-{i:03d}.txt") for i in range(291)], {}),
        }
        cfg = _cfg([_entry("docs/licensed-data/"), _entry("catalog/metrics.json", "generated"), _entry("modules/vendor/data.txt")])
        for label, (changes, kwargs) in cases.items():
            with self.subTest(label):
                self._reset()
                (self.repo / "catalog" / "metrics.json").write_bytes(metrics)
                self._assert_routed(self._job(cfg, changes, **kwargs), label)
        # The gate routes on the list alone: it makes no API call, so it matches nothing and fetches nothing.
        for label, paths in (("one excluded path", '["catalog/metrics.json"]'), ("64 excluded paths", json.dumps([f"p{i}" for i in range(64)]))):
            with self.subTest(f"no API call: {label}"):
                self._reset()
                run, out, called = self._gate_without_the_api(paths)
                self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
                self.assertEqual(out.get("excluded"), "person")
                self.assertFalse(called, "the gate called the API with exclusions configured")

    def test_a_same_bytes_copy_already_on_main_goes_to_a_person(self) -> None:
        # #79's 2-C-4: the exclude step removes only the listed paths, so a copy of an excluded file's bytes already
        # committed under an unlisted path (c11), or an older version of it under a new name, stays in the checkout
        # Claude reads, whatever the PR changes (g03: only README.md). The routing keeps the review from starting.
        licensed = b"made-up,licensed,rows\n1,2,3\n"
        cases = {
            "c11: an identical copy at an unlisted path, the PR changes another file": ({"mirror/copy.csv": licensed}, [_change("src/a.txt")]),
            "g03: an identical copy at an unlisted path, the PR changes only README.md": ({"mirror/copy.csv": licensed}, [_change("README.md")]),
            "an older version committed under a new name": ({"archive/licensed-v1.csv": b"made-up,licensed,rows\n0,0,0\n"}, [_change("README.md")]),
        }
        for label, (files, changes) in cases.items():
            with self.subTest(label):
                self._reset()
                for rel, data in {"data/licensed.csv": licensed, **files}.items():
                    (self.repo / rel).parent.mkdir(parents=True, exist_ok=True)
                    (self.repo / rel).write_bytes(data)
                ran = self._job(_cfg([_entry("data/licensed.csv")]), changes)
                self.assertFalse((self.repo / "data" / "licensed.csv").exists(), f"{label}: the excluded file stayed in the checkout")
                self._assert_routed(ran, label)
                for rel in files:
                    (self.repo / rel).unlink()

    def test_excluded_path_names_never_leave_the_job(self) -> None:
        # The routing text is fixed, so no excluded path name reaches a job output, a log, or the PR, even one shaped
        # like a credential (made up), alone or split across two entries.
        cred_token = "ghs_1234567_" + FAKE_JWT[:24]
        head_part, tail_part = "ghs_1234567_", FAKE_JWT[:24]
        cases = {
            "a credential-shaped path the change touches": ([_entry(f"docs/{cred_token}/a.txt")], [_change(f"docs/{cred_token}/a.txt")], cred_token),
            "a credential split across two excluded paths": ([_entry(f"docs/{head_part}"), _entry(tail_part)],
                                                             [_change(f"docs/{head_part}/a.txt"), _change(f"{tail_part}/b.txt")], tail_part),
            "a credential-shaped path the change doesn't touch": ([_entry(f"docs/{cred_token}/a.txt")], [_change("src/other.txt")], cred_token),
        }
        for label, entries, changes, secret in ((k, *v) for k, v in cases.items()):
            with self.subTest(label):
                self._reset()
                ran = self._job(_cfg(entries), changes)
                self.assertNotIn("paths", ran["exclude_outputs"], f"{label}: exclude wrote raw paths to step outputs")
                self.assertFalse((self.repo / CONFIG).exists() or (self.repo / CONFIG).is_symlink(), f"{label}: the raw config stayed in the checkout")
                self.assertNotIn(secret, ran["exclude"].stdout + ran["exclude"].stderr + ran["gate"].stdout + ran["gate"].stderr
                                 + json.dumps(ran["outputs"]))
                self._assert_routed(ran, label)
        # Whatever reaches the post job as EXCLUDED, it posts only the fixed text.
        self._reset()
        self._fetch(changed_files=1, listed=1, run_step=False)
        for excluded in (json.dumps([f"docs/{cred_token}"]), "withheld", "person"):
            with self.subTest(excluded=excluded[:10]):
                post, bodies = self._post(excluded, review_result="success")
                self.assertNotEqual(post.returncode, 0)
                self.assertEqual(bodies, [f"Claude review (Opus) at {HEAD}: BLOCK\n\n" + ROUTED_TEXT + " Run log: https://example.invalid/run"])
                shutil.rmtree(self.stub / "posted", ignore_errors=True)

    def test_an_empty_excluded_list_reviews_as_today(self) -> None:
        # A config that lists no path excludes nothing, so the review runs as with no config (the config file itself
        # still leaves the checkout).
        ran = self._job(_cfg([]), [_change("docs/licensed-data/a.txt"), _change("catalog/metrics.json")])
        self.assertEqual(ran["exclude"].returncode, 0, ran["exclude"].stdout + ran["exclude"].stderr)
        self.assertEqual(ran["gate"].returncode, 0, ran["gate"].stdout + ran["gate"].stderr)
        self.assertNotIn("excluded", ran["outputs"])
        self.assertFalse((self.repo / CONFIG).exists())
        self.assertEqual(ran["fetch"].returncode, 0, "the fetch failed")
        self.assertEqual(self._check("APPROVE")["verdict"], "APPROVE")

    def test_an_unreadable_excluded_list_stops_the_review(self) -> None:
        # The handoff from the exclude step is the gate's only input; one it can't read is neither "no exclusions"
        # nor a list, so the review stops (made-up contents).
        for label, paths in (("not JSON", "{oops"), ("an object", '{"a": 1}'), ("a list holding a number", "[1]"), ("empty", "")):
            with self.subTest(label):
                self._reset()
                run, out, called = self._gate_without_the_api(paths)
                self.assertNotEqual(run.returncode, 0, f"{label}: the gate went on")
                self.assertIn("could not be read", run.stdout + run.stderr)
                self.assertNotIn("excluded", out)
                self.assertFalse(called)

    def _reset(self) -> None:
        shutil.rmtree(self.ctx, ignore_errors=True)
        shutil.rmtree(self.stub / "posted", ignore_errors=True)
        self.paths_file.unlink(missing_ok=True)
        (self.repo / CONFIG).unlink(missing_ok=True)
        for rel in CHECKOUT_FILES:
            (self.repo / rel).parent.mkdir(parents=True, exist_ok=True)
            (self.repo / rel).write_text(f"made-up text for {rel}\n", encoding="utf-8")

    def test_each_invalid_config_stops_the_review_with_fixed_text(self) -> None:
        for label, (data, _phrase) in CONFIGS_REFUSED.items():
            with self.subTest(label):
                self._reset()
                self._config(data)
                run, out = self._exclude()
                self.assertNotEqual(run.returncode, 0, f"{label}: the workflow accepted an invalid config")
                self.assertIn("is not a valid review config", run.stdout + run.stderr)
                self.assertNotIn(CONFIG_SENTINEL, (run.stdout + run.stderr).lower(), f"{label}: the step printed part of the config")
                self.assertNotIn("paths", out, f"{label}: the step passed a path list on")
                self.assertFalse(self.paths_file.exists(), f"{label}: the step wrote PATHS_FILE on invalid config")

    def test_a_malformed_64kib_quote_config_fails_quickly(self) -> None:
        # Running --stream before the strict-1 string-stripping regex avoids quadratic regex time on malformed configs.
        self._reset()
        self._config(b'"' * 65536)
        run = self._run(_step(self.wf, "review", "exclude"), self._env(PATHS_FILE=str(self.paths_file)),
                        timeout=5, cwd=self.repo)
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("is not a valid review config", run.stdout + run.stderr)
        self.assertFalse(self.paths_file.exists())

    def test_a_link_is_refused_not_followed(self) -> None:
        self._need_case_sensitive_scratch()  # one case plants Docs beside docs
        outside = self.tmp / "outside"
        (outside / "licensed-data").mkdir(parents=True)
        (outside / "licensed-data" / "a.txt").write_text("made-up text\n", encoding="utf-8")
        (outside / "config.json").write_bytes(CONFIG_OK)
        (outside / "claude-review-config.json").write_bytes(CONFIG_OK)

        def cleanup_links() -> None:
            if self.paths_file.is_symlink():
                self.paths_file.unlink()
            for name in ("docs", "Docs", ".github"):
                p = self.repo / name
                if p.is_symlink():
                    p.unlink()
            for p in (self.repo / "catalog" / "metrics.json", self.repo / "docs" / "licensed-data",
                      self.repo / "docs" / "licensed-data" / "sub" / "link"):
                if p.is_symlink():
                    p.unlink()
            shutil.rmtree(self.repo / "vendor", ignore_errors=True)

        def plant_leaf_file_link() -> None:
            (self.repo / "catalog" / "metrics.json").unlink()
            (self.repo / "catalog" / "metrics.json").symlink_to("../src/a.txt")
            self._config(CONFIG_OK)

        def plant_leaf_dir_link() -> None:
            (self.repo / "vendor" / "raw").mkdir(parents=True)
            (self.repo / "vendor" / "raw" / "secret.txt").write_text("made-up text\n", encoding="utf-8")
            shutil.rmtree(self.repo / "docs" / "licensed-data")
            (self.repo / "docs" / "licensed-data").symlink_to("../vendor/raw")
            self._config(CONFIG_OK)

        def plant_nested_link(entries: list[dict[str, Any]]) -> None:
            (self.repo / "vendor" / "raw").mkdir(parents=True)
            (self.repo / "vendor" / "raw" / "secret.txt").write_text("made-up text\n", encoding="utf-8")
            (self.repo / "docs" / "licensed-data" / "sub" / "link").symlink_to("../../../vendor/raw/secret.txt")
            self._config(_cfg(entries))

        cases = {
            "a parent folder that is a link": lambda: (shutil.rmtree(self.repo / "docs"), (self.repo / "docs").symlink_to(outside), self._config(CONFIG_OK)),
            "a parent folder in another case that is a link": lambda: ((self.repo / "Docs").symlink_to(outside), self._config(CONFIG_OK)),
            "an excluded leaf file that is a link": plant_leaf_file_link,
            "an excluded leaf folder that is a link": plant_leaf_dir_link,
            "a link inside an excluded folder": lambda: plant_nested_link([_entry("docs/licensed-data/")]),
            "overlapping excluded folder then nested link": lambda: plant_nested_link([_entry("docs/licensed-data/"), _entry("docs/licensed-data/sub/link")]),
            "overlapping nested link then excluded folder": lambda: plant_nested_link([_entry("docs/licensed-data/sub/link"), _entry("docs/licensed-data/")]),
            "a config that is a link": lambda: (self.repo / CONFIG).symlink_to(outside / "config.json"),
            "the .github folder as a link": lambda: (shutil.rmtree(self.repo / ".github"), (self.repo / ".github").symlink_to(outside)),
            "the excluded-path handoff is a link": lambda: (self._config(CONFIG_OK), self.paths_file.symlink_to(outside / "config.json")),
        }
        for label, plant in cases.items():
            with self.subTest(label):
                cleanup_links()
                self._reset()
                plant()
                run, out = self._exclude()
                self.assertNotEqual(run.returncode, 0, f"{label}: accepted")
                self.assertTrue((outside / "licensed-data" / "a.txt").exists(), f"{label}: a file outside the checkout was deleted")
                self.assertTrue((outside / "config.json").exists(), f"{label}: linked handoff target was deleted")
                self.assertTrue((self.repo / "src" / "a.txt").exists(), f"{label}: a linked in-repo file was deleted")
                if (self.repo / "vendor" / "raw").exists():
                    self.assertTrue((self.repo / "vendor" / "raw" / "secret.txt").exists(), f"{label}: a linked in-repo folder target was deleted")
                if "nested" in label or "inside" in label:
                    self.assertTrue((self.repo / "docs" / "licensed-data" / "a.txt").exists(), f"{label}: deletion ran before link preflight finished")
                self.assertNotIn("paths", out)
                if label == "the excluded-path handoff is a link":
                    self.assertTrue(self.paths_file.is_symlink(), f"{label}: exclude unlinked the handoff symlink instead of refusing it")
                    self.assertTrue((self.repo / "docs" / "licensed-data" / "a.txt").exists(), f"{label}: deletion ran despite handoff symlink")
                else:
                    self.assertFalse(self.paths_file.exists(), f"{label}: PATHS_FILE was written on failure")

    def test_step_tests_use_jq_outside_system_path(self) -> None:
        # When bash or jq lives outside /usr/bin and /bin on the caller's PATH (for example ~/.local/bin/jq on WSL,
        # shell launchers that resolve sibling helpers via $0, or PATH entries traversing a symlink and ".."),
        # STEPS_RUN sees them, so the step tests must run with those tools without exposing unrelated binaries from
        # the same folder.
        if BASH is None or JQ is None:
            self.skipTest(STEPS_SKIP)
        facts = _jq_outside_system_path_facts(self.tmp)
        if facts is None:
            self.fail("the child step test could not be set up, could not start, or timed out with jq outside /usr/bin and /bin")
        self.assertTrue(facts.exited_ok, "the step test failed with jq outside /usr/bin and /bin")
        self.assertFalse(facts.skipped, "the child step test was skipped unexpectedly")
        self.assertTrue(facts.ran_one, "the child step test did not run the targeted test")
        self.assertTrue(facts.passed, "the child step test did not record a passing run")
        self.assertTrue(facts.tools_used, "the step tests did not use the bash launcher and jq found on caller PATH, with and without stub gh")
        self.assertFalse(facts.leaked, "caller tool directory leaked onto step PATH")
        self.assertFalse(facts.foreign, "something other than the fixture's stubs wrote to the jq-path test's marker")

    def test_step_tests_use_jq_outside_system_path_does_not_leak_env_in_locals(self) -> None:
        # #77: when test_step_tests_use_jq_outside_system_path fails and unittest displays locals,
        # the formatted failure must not expose caller environment values from the failing frame: not the
        # environment itself, not paths built under the caller's TMPDIR, not child output that echoes a value, and
        # nothing a caller jq picks, in each of the _LOCALS_CASES.
        if BASH is None or JQ is None:
            self.skipTest(STEPS_SKIP)
        for case in _LOCALS_CASES:
            with self.subTest(case=case):
                facts = _jq_locals_check_facts(self.tmp, case)
                if facts is None:
                    self.fail(f"the --locals check with {case} could not be set up, could not start, or timed out")
                self.assertFalse(facts.exited_ok, f"the controlled child failure with {case} unexpectedly passed")
                self.assertTrue(facts.failed, f"the controlled child failure with {case} did not record a unittest FAIL")
                self.assertFalse(facts.errored, f"the controlled child failure with {case} crashed instead of failing cleanly")
                for what in facts.exposed:
                    self.fail(f"unittest --locals exposed {what} from test_step_tests_use_jq_outside_system_path with {case}")
                self.assertTrue(facts.expected_reason, f"the controlled child failure with {case} did not fail for the expected reason")

    def test_jq_locals_check_passes_the_stat_override(self) -> None:
        # Where /usr/bin's stat isn't GNU stat, the step tests run only with CLAUDE_REVIEW_STAT set (#86). The #77
        # check builds its child's environment from scratch, so it must carry that setting into the jq-path test.
        if BASH is None or JQ is None:
            self.skipTest(STEPS_SKIP)
        seen: list[bool] = []

        def record(*_args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
            seen.append(kwargs.get("env", {}).get("CLAUDE_REVIEW_STAT") == "/made-up/stat")
            return subprocess.CompletedProcess(args=[], returncode=1, stdout="", stderr="")

        with unittest.mock.patch.dict(globals(), {"STAT": "/made-up/stat"}), \
                unittest.mock.patch.object(subprocess, "run", side_effect=record):
            _jq_locals_check_facts(self.tmp, next(iter(_LOCALS_CASES)))
        self.assertEqual(seen, [True], "the --locals check's child did not get CLAUDE_REVIEW_STAT")

    def test_jq_locals_helpers_keep_unexpected_errors_inside(self) -> None:
        # #77: the helpers above hold caller paths, child output and (in _run_child_with_path_prefix) the environment.
        # An error other than the expected OSError or timeout, such as MemoryError from a marker a caller jq inflated,
        # must not escape with those frames for unittest --locals to print; each helper returns None instead.
        if BASH is None or JQ is None:
            self.skipTest(STEPS_SKIP)
        # Each raise is a new MemoryError (the class, not one instance), and a failure is raised outside the except
        # block, so an error that did escape can't carry a helper's frames into this test's own failure report.
        def escaped(call: Callable[[], object]) -> tuple[bool, object]:
            try:
                return False, call()
            except MemoryError:
                return True, None

        class FailingEnviron(Mapping[str, str]):
            def __getitem__(self, key: str) -> str:
                raise MemoryError

            def __iter__(self) -> Iterator[str]:
                raise MemoryError

            def __len__(self) -> int:
                return 1

        class FailingPlanted(dict[str, str]):
            def __getitem__(self, key: str) -> str:
                if key == "echoed child output":  # read only for the child's environment, after the case is set up
                    raise MemoryError
                return super().__getitem__(key)

        def ran(_cmd: list[str], _prefix: str) -> tuple[int, str]:
            return 0, ""

        # Errors from the lines around each helper's subprocess call too: building the environment, the child's
        # environment, and the facts (SX's injection points).
        for name, patch, call in (
            ("the environment copy", unittest.mock.patch.object(os, "environ", FailingEnviron()),
             lambda: _run_child_with_path_prefix(["true"], str(self.tmp))),
            ("the jq-path facts", unittest.mock.patch.dict(globals(), {
                "_run_child_with_path_prefix": ran, "_JqPathFacts": unittest.mock.Mock(side_effect=MemoryError)}),
             lambda: _jq_outside_system_path_facts(self.tmp / "facts")),
            ("the --locals child's environment",
             unittest.mock.patch.dict(globals(), {"_LOCALS_PLANTED": FailingPlanted(_LOCALS_PLANTED)}),
             lambda: _jq_locals_check_facts(self.tmp / "env", next(iter(_LOCALS_CASES)))),
        ):
            with self.subTest(error_in=name):
                with patch:
                    escape, result = escaped(call)
                self.assertFalse(escape, f"an unexpected error in {name} escaped its helper")
                self.assertIsNone(result, f"a helper returned facts after an unexpected error in {name}")
        with unittest.mock.patch.object(subprocess, "run", side_effect=MemoryError):
            for name, call in (
                ("_run_child_with_path_prefix", lambda: _run_child_with_path_prefix(["true"], str(self.tmp))),
                ("_jq_locals_check_facts", lambda: _jq_locals_check_facts(self.tmp / "run", next(iter(_LOCALS_CASES)))),
            ):
                with self.subTest(helper=name):
                    escape, result = escaped(call)
                    self.assertFalse(escape, f"{name} let an unexpected error escape")
                    self.assertIsNone(result, f"{name} returned facts after an unexpected error")
        finished = subprocess.CompletedProcess(args=[], returncode=0, stdout=b"", stderr=b"")
        with unittest.mock.patch.object(subprocess, "run", return_value=finished), \
                unittest.mock.patch.object(Path, "is_file", side_effect=MemoryError):
            escape, result = escaped(lambda: _jq_outside_system_path_facts(self.tmp / "read"))
        self.assertFalse(escape, "_jq_outside_system_path_facts let an unexpected error from the marker read escape")
        self.assertIsNone(result, "the marker read returned facts after an unexpected error")


if __name__ == "__main__":
    unittest.main()
