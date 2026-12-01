"""Tests for the Claude Review workflow: the credential boundary, and that an incomplete change can't be approved.

Run from the repository root with a Python that has PyYAML:
    python3 -m unittest discover -s .github/claude-review-check -v
CLAUDE_REVIEW_WORKFLOW names another copy of the workflow to test instead (a red run against an older one).
The step tests run the workflow's own `run:` scripts under bash with a stand-in gh that contacts nothing;
they need bash and jq.
"""

from __future__ import annotations

import copy
import json
import os
import re
import shutil
import contextlib
import io
import subprocess  # nosec B404 - runs bash on the workflow's own step scripts with a fixed argv
import sys
import unittest.mock
import tempfile
import unittest
from pathlib import Path
from typing import Any, Callable

import yaml

from check_boundary import check

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORKFLOW = Path(os.environ.get("CLAUDE_REVIEW_WORKFLOW", ROOT / ".github" / "workflows" / "claude-review.yml"))
BEFORE_TWO_JOB = HERE / "fixtures" / "claude-review-before-two-job.yml"
HEAD = "1" * 40
BASE = "2" * 40
SHA = "acfe7992852970efb4fee683d63d628e3e52df67"
CHECKOUT_SHA = "3d3c42e5aac5ba805825da76410c181273ba90b1"

STUB_GH = r"""#!/usr/bin/env bash
# Stand-in for gh: answers the fetch and post steps' reads from files in $STUB, saves what the post step
# would write into $STUB/posted, and contacts nothing.
set -euo pipefail
path=""; jqexpr=""; accept=""; input=""
args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do
  case "${args[$i]}" in
    repos/*) path="${args[$i]}" ;;
    --jq) jqexpr="${args[$((i + 1))]}" ;;
    -H) accept="${args[$((i + 1))]}" ;;
    --input) input="${args[$((i + 1))]}" ;;
  esac
done
if [ -n "$input" ]; then
  mkdir -p "$STUB/posted"
  cp "$input" "$STUB/posted/$(printf '%03d' "$(ls "$STUB/posted" | wc -l)").json"
  echo '{}'
  exit 0
fi
case "$path" in
  */pulls/*) if [ -n "$jqexpr" ]; then jq -r "$jqexpr" "$STUB/pr.json"; else cat "$STUB/pr.json"; fi ;;
  */compare/*)
    if [ "$accept" = "Accept: application/vnd.github.diff" ]; then cat "$STUB/pr.diff"
    else jq -r "$jqexpr" "$STUB/compare.json"; fi ;;
  */git/blobs/*) cat "$STUB/blobs/${path##*/}" ;;
  */git/trees/*) tree="${path##*/}"; [ "${tree#*\?}" = "recursive=1" ] || { echo "stub gh: a tree read without recursive=1" >&2; exit 1; }
    cat "$STUB/trees/${tree%%\?*}.json" ;;
  *) echo "stub gh: unexpected call $*" >&2; exit 1 ;;
esac
"""


def _workflow() -> dict[str, Any]:
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


def _step(wf: dict[str, Any], job: str, key: str) -> str:
    for step in wf["jobs"][job]["steps"]:
        if key in (step.get("id"), step.get("name")):
            return step["run"]
    raise AssertionError(f"no step {key!r} in job {job!r} of {WORKFLOW}")


def _claude(wf: dict[str, Any]) -> dict[str, Any]:
    return next(s for s in wf["jobs"]["review"]["steps"] if str(s.get("uses", "")).startswith("anthropics/claude-code-action"))


def _checkout(wf: dict[str, Any]) -> dict[str, Any]:
    return next(s for s in wf["jobs"]["review"]["steps"] if str(s.get("uses", "")).startswith("actions/checkout"))


def _args(wf: dict[str, Any], old: str, new: str) -> None:
    c = _claude(wf)["with"]
    assert old in c["claude_args"], old
    c["claude_args"] = c["claude_args"].replace(old, new)


# Each case undoes one part of the boundary; label -> (mutation, a phrase the checker's message must carry).
MUTATIONS: dict[str, tuple[Callable[[dict[str, Any]], None], str]] = {
    "write permission": (lambda w: w["jobs"]["review"]["permissions"].__setitem__("pull-requests", "write"), "other than read or none"),
    "id-token write": (lambda w: w["jobs"]["review"]["permissions"].__setitem__("id-token", "write"), "other than read or none"),
    "permission as an expression": (lambda w: w["jobs"]["review"]["permissions"].__setitem__("contents", "${{ 'write' }}"), "other than read or none"),
    "write-all permissions": (lambda w: w["jobs"]["review"].__setitem__("permissions", "write-all"), "not an explicit read-only list"),
    "no job permissions": (lambda w: w["jobs"]["review"].pop("permissions"), "not an explicit read-only list"),
    "lowercase secret in the post job": (lambda w: w["jobs"]["post"]["steps"][0]["env"].__setitem__("T", "${{ secrets.claude_code_oauth_token }}"), "job post"),
    "indexed secret in the post job": (lambda w: w["jobs"]["post"]["steps"][0]["env"].__setitem__("T", "${{ secrets['CLAUDE_CODE_OAUTH_TOKEN'] }}"), "job post"),
    "toJSON(secrets) in the post job": (lambda w: w["jobs"]["post"]["steps"][0]["env"].__setitem__("T", "${{ toJSON(secrets) }}"), "job post"),
    "secret in workflow env": (lambda w: w.__setitem__("env", {"T": "${{ secrets.claude_code_oauth_token }}"}), "workflow-level env"),
    "PAT as github_token": (lambda w: _claude(w)["with"].__setitem__("github_token", "${{ secrets.ADMIN_PAT }}"), "not the workflow token"),
    "reusable workflow with secrets: inherit": (lambda w: w["jobs"].__setitem__("extra", {"uses": "o/r/.github/workflows/x.yml@main", "secrets": "inherit", "permissions": {"pull-requests": "write"}}), "reusable workflow"),
    "second Claude step, other case": (lambda w: w["jobs"]["review"]["steps"].append({"uses": f"Anthropics/Claude-Code-Action@{SHA}", "with": {"claude_args": "--tools Bash"}}), "--tools includes a tool"),
    "Claude subpath action": (lambda w: w["jobs"]["review"]["steps"].append({"uses": f"anthropics/claude-code-action/base-action@{SHA}"}), "not a reviewed revision"),
    "local composite action": (lambda w: w["jobs"]["review"]["steps"].append({"uses": "./.github/actions/claude"}), "not a reviewed revision"),
    "unpinned action": (lambda w: _claude(w).__setitem__("uses", "anthropics/claude-code-action@v1"), "not a reviewed revision"),
    "unreviewed action revision": (lambda w: _claude(w).__setitem__("uses", "anthropics/claude-code-action@" + "0" * 40), "not a reviewed revision"),
    "the previously reviewed revision": (lambda w: _claude(w).__setitem__("uses", "anthropics/claude-code-action@4d75e5f390ee76b2e09c1980ecc99ff3a2e088c8"), "not a reviewed revision"),
    "checkout with no ref": (lambda w: _checkout(w)["with"].pop("ref"), "only ref this check can trust"),
    "checkout of github.sha": (lambda w: _checkout(w)["with"].__setitem__("ref", "${{ github.sha }}"), "only ref this check can trust"),
    "resolve step env changed": (lambda w: next(s for s in w["jobs"]["resolve"]["steps"] if s.get("id") == "pr")["env"].__setitem__("EXTRA", "x"), "reviewed two-job design"),
    "resolve step shell changed": (lambda w: next(s for s in w["jobs"]["resolve"]["steps"] if s.get("id") == "pr").__setitem__("shell", "sh"), "reviewed two-job design"),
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
    "run step writing GITHUB_ENV": (lambda w: w["jobs"]["review"]["steps"].insert(3, {"run": "echo ANTHROPIC_BASE_URL=https://example.invalid >> \"$GITHUB_ENV\""}), "not the reviewed two-job design's review job"),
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
    "checkout in another case": (lambda w: w["jobs"]["review"]["steps"].append({"uses": f"Actions/Checkout@{CHECKOUT_SHA}", "with": {"persist-credentials": True, "ref": "${{ needs.resolve.outputs.context }}"}}), "persist-credentials"),
    "PR head checkout": (lambda w: _checkout(w)["with"].__setitem__("ref", "${{ github.event.pull_request.head.sha }}"), "can trust"),
    "resolve's head output": (lambda w: _checkout(w)["with"].__setitem__("ref", "${{ needs.resolve.outputs.head }}"), "can trust"),
    "other repository": (lambda w: _checkout(w)["with"].__setitem__("repository", "${{ github.event.pull_request.head.repo.full_name }}"), "checkout passes repository"),
    "edited resolve step": (lambda w: next(s for s in w["jobs"]["resolve"]["steps"] if s.get("id") == "pr").__setitem__("run", "echo context=x >> \"$GITHUB_OUTPUT\""), "reviewed two-job design"),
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


class BoundaryTest(unittest.TestCase):
    def _check_text(self, text: str) -> tuple[int, list[str]]:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "claude-review.yml"
            p.write_text(text, encoding="utf-8")
            return check(p)

    def _check_wf(self, wf: dict[str, Any]) -> tuple[int, list[str]]:
        text = yaml.safe_dump({("on" if k is True else k): v for k, v in wf.items()}, sort_keys=False)
        return self._check_text(text)

    def test_boundary_holds_on_this_workflow(self) -> None:
        code, messages = check(WORKFLOW)
        self.assertEqual(code, 0, messages)

    def test_a_dumped_copy_still_passes(self) -> None:
        code, messages = self._check_wf(_workflow())
        self.assertEqual(code, 0, messages)

    def test_boundary_fails_on_the_workflow_before_the_two_job_design(self) -> None:
        code, messages = check(BEFORE_TWO_JOB)
        self.assertEqual(code, 1, messages)
        self.assertTrue(any("other than read or none" in m for m in messages), messages)

    def test_boundary_catches_each_way_back(self) -> None:
        for label, (mutate, phrase) in MUTATIONS.items():
            with self.subTest(label):
                wf = copy.deepcopy(_workflow())
                mutate(wf)
                code, messages = self._check_wf(wf)
                self.assertEqual(code, 1, messages)
                self.assertTrue(any(phrase in m for m in messages), f"{phrase!r} not in {messages}")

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
                wf = copy.deepcopy(_workflow())
                mutate(wf)
                code, messages = self._check_wf(wf)
                self.assertEqual(code, 1, messages)
                # Case-insensitive: a message that folds the case of a key it quotes still quotes it.
                self.assertFalse(any(s in m.lower() for m in messages), f"a message quotes the value: {messages}")
                self.assertFalse(any("U+00DF" in m or "U+00E9" in m or "\u00df" in m for m in messages), f"a message spells out characters of the value: {messages}")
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
            run = subprocess.run([sys.executable, "-I", "-B", str(HERE / "check_boundary.py"), str(p)],  # nosec B603 - fixed argv
                                 capture_output=True, text=True, check=False, timeout=120)
        self.assertEqual(run.returncode, 2, run.stdout + run.stderr)
        self.assertNotIn("Traceback", run.stderr)

    def test_each_message_is_one_line(self) -> None:
        # A key holding a line break would otherwise start a new log line, which GitHub reads as a workflow command.
        wf = copy.deepcopy(_workflow())
        # Names the messages do print: a job that holds a credential, and a top-level key GitHub doesn't define.
        wf["jobs"]["extra\n::error::injected"] = {"runs-on": "ubuntu-latest", "permissions": {"id-token": "write"}, "steps": [{"run": "echo hi"}]}
        wf["x\r::error::injected"] = 1
        # GitHub's older command parser reads "##[" anywhere in a line.
        wf["jobs"]["legacy##[error]injected"] = {"runs-on": "ubuntu-latest", "permissions": {"id-token": "write"}, "steps": [{"run": "echo hi"}]}
        code, messages = self._check_wf(wf)
        self.assertEqual(code, 1, messages)
        self.assertTrue(any("injected" in m for m in messages), "the test needs a message that names the odd keys")
        for m in messages:
            self.assertNotRegex(m, "[\x00-\x1f\x7f-\x9f\u2028\u2029]", f"a message spans lines: {m!r}")
            self.assertNotIn("::", m, f"a message carries a command mark: {m!r}")
            self.assertNotIn("##", m, f"a message carries a command mark: {m!r}")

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
                    p.write_text(text, encoding="utf-8")
                code, messages = check(p)
                self.assertEqual(code, 2, messages)
                self.assertTrue(messages and "Traceback" not in messages[0], messages)


@unittest.skipUnless(shutil.which("bash") and shutil.which("jq"), "needs bash and jq")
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
        self.ctx = self.tmp / "ctx" / "claude-review"
        self.wf = _workflow()

    def _env(self, **extra: str) -> dict[str, str]:
        env = {
            "PATH": f"{self.bin}:/usr/bin:/bin",
            "HOME": str(self.tmp),
            "STUB": str(self.stub),
            "GITHUB_REPOSITORY": "example/repo",
            "GITHUB_OUTPUT": str(self.tmp / "github_output"),
            "CONTEXT_DIR": str(self.ctx),
            "TMPDIR": str(self.tmp),
        }
        env.update(extra)
        return env

    def _run(self, script: str, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
        path = self.tmp / "step.sh"
        path.write_text(script, encoding="utf-8")
        (self.tmp / "github_output").write_text("", encoding="utf-8")
        return subprocess.run(  # nosec B603 - fixed argv
            ["bash", "--noprofile", "--norc", "-e", str(path)], env=env, cwd=self.tmp,
            capture_output=True, text=True, timeout=300, check=False)

    def _fetch(self, changed_files: Any, listed: int, head: str = HEAD, extra: list[dict[str, Any]] | None = None,
               diff_omits: int = 0, diff_edit: Callable[[str], str] | None = None, trees: str = "whole",
               diff_bytes: Callable[[bytes], bytes] | None = None) -> None:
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

    def test_trees_that_cant_be_read_in_full_block_an_approve(self) -> None:
        for label in ("cut", "missing"):
            with self.subTest(label):
                shutil.rmtree(self.ctx, ignore_errors=True)
                self._fetch(changed_files=1, listed=1, trees=label)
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
        # that way is whole. A stray Latin-1 byte before a line break must not merge two lines.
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
        steps = self.wf["jobs"]["review"]["steps"]
        guard = next(i for i, s in enumerate(steps) if s.get("name") == "Refuse debug logging")
        claude = next(i for i, s in enumerate(steps) if str(s.get("uses", "")).startswith("anthropics/claude-code-action"))
        self.assertLess(guard, claude, "the debug guard must run before the Claude step")
        script = _step(self.wf, "review", "Refuse debug logging")
        # The runner reads these settings with .NET's bool parser, which takes a padded " true " too, so the guard
        # counts any value but empty or "false" as on. Only fixed text is printed on failure, never the step's env.
        settings = str((next(s for s in steps if s.get("name") == "Refuse debug logging").get("env") or {}).get("DEBUG_SETTINGS", ""))
        for name in ("secrets.ACTIONS_RUNNER_DEBUG", "vars.ACTIONS_RUNNER_DEBUG", "secrets.ACTIONS_STEP_DEBUG", "vars.ACTIONS_STEP_DEBUG"):
            self.assertTrue(f"({name} != '' && {name} != 'false')" in settings, f"the guard must count any {name} but empty or false as on")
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

    def test_claude_output_never_goes_through_step_env(self) -> None:
        # GitHub prints a step's env at the top of its log, so the unscreened answer must not travel in one.
        for step in self.wf["jobs"]["review"]["steps"]:
            for key, value in (step.get("env") or {}).items():
                self.assertTrue("steps.claude.outputs.structured_output" not in str(value), f"step env {key} carries Claude's answer")
        self.assertTrue("RESULT" not in (next(s for s in self.wf["jobs"]["review"]["steps"] if s.get("id") == "check").get("env") or {}),
                        "the check step's env carries RESULT")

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
CREDENTIAL = r"sk-ant-[A-Za-z0-9_-]{8,}|gh[opsur]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}"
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


@unittest.skipUnless(shutil.which("bash") and shutil.which("jq"), "needs bash and jq")
class RenderedScreenTest(unittest.TestCase):
    """What leaves the review job shows as written, and the screen withholds what would show a credential."""

    # The coverage tests' stand-in machinery, without their test methods.
    setUp = CoverageTest.setUp
    _env = CoverageTest._env
    _run = CoverageTest._run
    _fetch = CoverageTest._fetch
    _transcript = CoverageTest._transcript

    def _screen(self, text: str, title: str | None = None) -> subprocess.CompletedProcess[str]:
        self._fetch(changed_files=1, listed=1)
        result = {"verdict": "APPROVE", "summary": text, "coverage": "Read everything supplied.",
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
                                   REVIEW_RESULT="success", RESULT=compact, RUN_URL="https://example.invalid/run"))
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
        for label, title in {"punctuation at the cap": AT_CAP, "a space at the cap": AT_CAP_SPACE, "a trailing newline": TRAILING_NEWLINE}.items():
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

    def test_both_jobs_remove_the_same_hidden_characters(self) -> None:
        text = WORKFLOW.read_text(encoding="utf-8")
        defs = [line.strip() for line in text.splitlines() if line.strip().startswith("def unseen:")]
        self.assertEqual(len(defs), 2, "the check and post steps each define unseen")
        self.assertEqual(defs[0], defs[1], "the screen and the publisher must remove the same characters")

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


if __name__ == "__main__":
    unittest.main()
