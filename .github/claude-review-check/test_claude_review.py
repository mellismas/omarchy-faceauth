"""Tests for the Claude Review workflow: the credential boundary, and that an incomplete change can't be approved.

Run from the repository root with a Python that has PyYAML:
    python3 -m unittest discover -s .github/claude-review-check -v
CLAUDE_REVIEW_WORKFLOW names another copy of the workflow to test instead (a red run against an older one).
The step tests run the workflow's own `run:` scripts under bash with a stand-in gh that contacts nothing;
they need a POSIX system with bash and jq, as on the workflow's ubuntu-latest runner, and skip elsewhere.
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
SHA = "8691f69327002595490e21392d8cf8d0308763df"
CHECKOUT_SHA = "3d3c42e5aac5ba805825da76410c181273ba90b1"
# The workflow's steps run on ubuntu-latest, so the tests that run them need a POSIX system as well as bash and jq.
# Git Bash and a WinGet jq pass a bash-and-jq check on Windows, but the steps' environment and paths are POSIX, so
# there every step test failed; off POSIX the three step classes are skipped, with this reason, rather than run. Tests
# that only read the workflow file live in BoundaryTest, which runs everywhere.
STEPS_RUN = os.name == "posix" and bool(shutil.which("bash")) and bool(shutil.which("jq"))
STEPS_SKIP = "the workflow's steps run on ubuntu-latest: needs a POSIX system with bash and jq"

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


def _workflow_text() -> str:
    # CLAUDE_REVIEW_WORKFLOW can name any file, so a read or decode failure fails with fixed text. `from None`
    # keeps the original error out of the log: chained, it would print part of the file or its path.
    try:
        return WORKFLOW.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        raise AssertionError("the workflow file could not be read as UTF-8 text") from None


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
        return next(i for i, s in enumerate(w["jobs"]["review"]["steps"]) if key in (s.get("id"), s.get("name")))

    def move(w: dict[str, Any], key: str, before: str) -> None:
        st = w["jobs"]["review"]["steps"]
        step = st.pop(index(w, key))
        st.insert(index(w, before), step)

    cases: dict[str, tuple[Callable[[dict[str, Any]], None], str]] = {
        "no exclude step": (lambda w: w["jobs"]["review"]["steps"].pop(index(w, "exclude")), "no single run step with id exclude"),
        "no gate step": (lambda w: w["jobs"]["review"]["steps"].pop(index(w, "gate")), "no single run step with id gate"),
        "two gate steps": (lambda w: w["jobs"]["review"]["steps"].insert(index(w, "gate"), copy.deepcopy(w["jobs"]["review"]["steps"][index(w, "gate")])), "no single run step with id gate"),
        "two gate steps, other case": (lambda w: w["jobs"]["review"]["steps"].insert(index(w, "gate"), {"id": "GATE", "run": "true"}), "no single run step with id gate"),
        "the exclude step before the checkout": (lambda w: move(w, "exclude", "Refuse debug logging"), "a checkout comes after the exclude step"),
        "a second checkout after the exclude step": (lambda w: w["jobs"]["review"]["steps"].insert(index(w, "gate"), copy.deepcopy(_checkout(w))), "a checkout comes after the exclude step"),
        "the gate before the exclude step": (lambda w: move(w, "gate", "exclude"), "the gate step comes before the exclude step"),
        "the fetch before the gate": (lambda w: move(w, "Fetch the change", "gate"), "before the gate step"),
        "the Claude step before the gate": (lambda w: move(w, "claude", "gate"), "before the gate step"),
        "the fetch after the Claude step": (lambda w: move(w, "claude", "Fetch the change"), "fetched after the Claude step"),
        "the gate may fail and go on": (lambda w: w["jobs"]["review"]["steps"][index(w, "gate")].__setitem__("continue-on-error", True), "sets if or continue-on-error"),
        "the exclude step may fail and go on": (lambda w: w["jobs"]["review"]["steps"][index(w, "exclude")].__setitem__("continue-on-error", True), "sets if or continue-on-error"),
        "a step between exclude and gate sets continue-on-error": (lambda w: w["jobs"]["review"]["steps"].insert(index(w, "gate"), {"run": "true", "continue-on-error": True}), "sets if or continue-on-error"),
        "a step between exclude and gate sets if": (lambda w: w["jobs"]["review"]["steps"].insert(index(w, "gate"), {"run": "true", "if": "${{ always() }}"}), "sets if or continue-on-error"),
        "the fetch runs after a stop": (lambda w: w["jobs"]["review"]["steps"][index(w, "Fetch the change")].__setitem__("if", "${{ always() }}"), "does not guard against steps.gate.outputs.excluded"),
        "the prompt runs after a stop": (lambda w: w["jobs"]["review"]["steps"][index(w, "prompt")].__setitem__("if", "${{ !cancelled() }}"), "does not guard against steps.gate.outputs.excluded"),
        "the fetch drops its gate guard": (lambda w: w["jobs"]["review"]["steps"][index(w, "Fetch the change")].pop("if", None), "does not guard against steps.gate.outputs.excluded"),
        "the Claude step drops its gate guard": (lambda w: w["jobs"]["review"]["steps"][index(w, "claude")].pop("if", None), "does not guard against steps.gate.outputs.excluded"),
        "the check step drops its gate guard": (lambda w: w["jobs"]["review"]["steps"][index(w, "check")].pop("if", None), "does not guard against steps.gate.outputs.excluded"),
        "the check step may fail and go on": (lambda w: w["jobs"]["review"]["steps"][index(w, "check")].__setitem__("continue-on-error", True), "sets continue-on-error after the gate step"),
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
    "the retired v1.0.286 pin": (lambda w: _claude(w).__setitem__("uses", "anthropics/claude-code-action@acfe7992852970efb4fee683d63d628e3e52df67"), "not a reviewed revision"),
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
    "two documents": (CONFIG_OK + b"\n" + CONFIG_OK, "not valid JSON"),
    "over 64 KiB": (_cfg([_entry("docs/x")], pad=S59 * 4000), "larger than 64 KiB"),
}


class BoundaryTest(unittest.TestCase):
    def test_the_deny_list_keeps_every_read_tool_off_each_protected_path(self) -> None:
        # Grep and Glob read files as Read does, and Claude Code applies a Read deny to them only best-effort, so
        # each read tool is denied on each path. Dropping any one rule is refused by name, not only by the fingerprint.
        args = _claude(_workflow())["with"]["claude_args"]
        for tool in READS:
            for path in PROTECTED:
                rule = f'"{tool}({path})"'
                with self.subTest(rule):
                    # A Boolean check: assertIn would print the whole claude_args string on a failure.
                    self.assertTrue(rule in args, "the workflow's --disallowedTools leaves this rule out")
                    wf = copy.deepcopy(_workflow())
                    _args(wf, rule, "")
                    code, messages = self._check_wf(wf)
                    self.assertEqual(code, 1, messages)
                    self.assertTrue(_deny_gap(messages, tool, path), messages)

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
                wf = copy.deepcopy(_workflow())
                _args(wf, rule, spelling)
                code, messages = self._check_wf(wf)
                self.assertEqual(code, 1, messages)
                self.assertTrue(_deny_gap(messages, "Grep", "./.git/**"), messages)
        covered = {
            "the tool denied outright": lambda w: _args(w, rule, '"Grep"'),
            "the path without ./": lambda w: _args(w, rule, '"Grep(.git/**)"'),
            "the working directory as a whole": lambda w: _args(w, rule, '"Grep(./**)"'),
            "the whole disk": lambda w: _args(w, rule, '"Grep(//**)"'),
            "the alias flag": lambda w: (_args(w, rule, ""), _args(w, "--strict-mcp-config", '--strict-mcp-config\n--disallowed-tools "Grep(./.git/**)"')),
        }
        for label, mutate in covered.items():
            with self.subTest(label):
                wf = copy.deepcopy(_workflow())
                mutate(wf)
                code, messages = self._check_wf(wf)
                self.assertEqual(code, 1, "the fingerprint still pins the reviewed spelling")
                self.assertFalse(_deny_gap(messages, "Grep", "./.git/**"), messages)
                self.assertTrue(any("workflow as a whole" in m for m in messages), messages)

    def test_a_missing_deny_list_names_every_gap(self) -> None:
        problem = _missing_deny_list_error(self._check_wf)
        if problem is not None:
            self.fail(problem)

    def _check_text(self, text: str) -> tuple[int, list[str]]:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "claude-review.yml"
            p.write_text(text, encoding="utf-8")
            return check(p)

    def _check_wf(self, wf: dict[str, Any]) -> tuple[int, list[str]]:
        text, err = _dump_workflow(wf)
        if err is not None or text is None:
            del wf, text
            raise AssertionError(err) from None
        return self._check_text(text)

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
        missing_deny = f"{stem}.BoundaryTest.test_a_missing_deny_list_names_every_gap"
        debug = f"{stem}.CoverageTest.test_debug_logging_stops_the_review_before_claude_starts"
        deep_chain = "\n".join(
            [f"x-deep: &n0 {{{sentinel}: {sentinel}}}"]
            + [f"x-deep: &n{i} {{k: *n{i - 1}}}" for i in range(1, 601)]
        ) + "\n"
        cases: dict[str, tuple[str, bytes | None, str]] = {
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
        if STEPS_RUN:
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
            with self.subTest(label), tempfile.TemporaryDirectory() as tmp:
                planted = Path(tmp) / f"{sentinel}.yml"
                if raw is not None:
                    planted.write_bytes(raw)
                try:
                    run = subprocess.run([sys.executable, "-B", "-m", "unittest", "--locals", target], cwd=HERE,  # nosec B603 - fixed argv
                                         env={**os.environ, "CLAUDE_REVIEW_WORKFLOW": str(planted), "PYTHONIOENCODING": "utf-8"},
                                         capture_output=True, text=True, encoding="utf-8", timeout=20, check=False)
                except subprocess.TimeoutExpired:
                    self.fail(f"{label}: the workflow loader check did not finish within 20 seconds")
                out = run.stdout + run.stderr
                self.assertNotEqual(run.returncode, 0, f"{label}: accepted malformed workflow")
                self.assertTrue("FAIL: " in out, f"{label}: the workflow loader did not record a unittest FAIL")
                self.assertTrue("ERROR: " not in out, f"{label}: the workflow loader crashed instead of failing cleanly")
                self.assertTrue("During handling of" not in out and "direct cause" not in out,
                                f"{label}: the workflow loader chained the underlying exception")
                self.assertTrue(sentinel not in out, f"{label}: the workflow loader leaked file content, keys, or path")
                self.assertTrue(phrase in out, f"{label}: the workflow loader failed without its fixed message")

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
                    try:
                        run = subprocess.run([sys.executable, "-B", "-m", "unittest", target], cwd=HERE,  # nosec B603 - fixed argv
                                             env={**os.environ, "CLAUDE_REVIEW_WORKFLOW": str(planted), "PYTHONIOENCODING": "utf-8"},
                                             preexec_fn=limit, capture_output=True, text=True, encoding="utf-8", timeout=20)
                    except subprocess.TimeoutExpired:
                        self.fail("the env check did not finish within 20 seconds")
                    out = run.stdout + run.stderr
                    self.assertEqual(run.returncode, code, "the env check ended with an unexpected result")
                    # unittest heads a crash "ERROR:" and a failed assertion "FAIL:".
                    self.assertTrue("ERROR: " not in out, "the env check crashed instead of failing with its own message")
                    if message:
                        self.assertTrue("FAIL: " in out, "the env check did not record a unittest FAIL")
                        self.assertIn(message, out, "the env check failed without its fixed message")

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

    def _run(self, script: str, env: dict[str, str], timeout: int = 300, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
        path = self.tmp / "step.sh"
        path.write_text(script, encoding="utf-8")
        (self.tmp / "github_output").write_text("", encoding="utf-8")
        return subprocess.run(  # nosec B603 - fixed argv
            ["bash", "--noprofile", "--norc", "-e", str(path)], env=env, cwd=cwd or self.tmp,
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

    def _post_compact(self, compact: str, timeout: int = 300) -> subprocess.CompletedProcess[str]:
        shutil.rmtree(self.stub / "posted", ignore_errors=True)
        return self._run(_step(self.wf, "post", "Post the review"),
                         self._env(GH_TOKEN="dummy", PR="7", HEAD_SHA=HEAD, BASE_REF="main", BASE_SHA=BASE,
                                   REVIEW_RESULT="success", RESULT=compact, EXCLUDED="", RUN_URL="https://example.invalid/run"), timeout=timeout)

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
        try:
            run = subprocess.run(  # nosec B603 B607 - fixed argv: jq on the workflow's own program
                ["jq", "--arg", "title", "T", "--arg", "run", "R", "--arg", "base", "B", "--slurpfile", "anchored",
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
        # The check step screens with grep and with jq, the gate screens excluded paths before setting its output, and
        # the post step screens again before each post; all four must use the pattern these tests prove.
        self.assertEqual(_workflow_text().count(CREDENTIAL), 4, "the workflow's screen patterns differ from CREDENTIAL")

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


# Files in the fixture base checkout, with made-up text; the config below excludes the first three.
CHECKOUT_FILES = ("docs/licensed-data/a.txt", "docs/licensed-data/sub/b.txt", "catalog/metrics.json", "catalog/other.json",
                  "docs/licensed-data-old/c.txt", "src/a.txt", ".github/claude-review-prompt.md")
EXCLUDED_GONE = ("docs/licensed-data", "catalog/metrics.json")


def _change(filename: str, status: str = "modified", previous: str | None = None) -> dict[str, Any]:
    entry = {"filename": filename, "status": status, "sha": "a" * 40, "additions": 1, "deletions": 0, "changes": 1}
    if previous is not None:
        entry["previous_filename"] = previous
    return entry


@unittest.skipUnless(STEPS_RUN, STEPS_SKIP)
class ExclusionTest(unittest.TestCase):
    """A repo's review config keeps its excluded paths from the session: they leave the base checkout, and a change
    that touches one never reaches Claude."""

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
            (self.repo / rel).write_text("made-up text\n", encoding="utf-8")

    def _config(self, data: bytes | None) -> None:
        if data is not None:
            (self.repo / CONFIG).write_bytes(data)

    def _outputs(self) -> dict[str, str]:
        lines = (self.tmp / "github_output").read_text(encoding="utf-8").splitlines()
        return dict(line.split("=", 1) for line in lines if "=" in line and "<<" not in line)

    def _exclude(self) -> tuple[subprocess.CompletedProcess[str], dict[str, str]]:
        run = self._run(_step(self.wf, "review", "exclude"), self._env(PATHS_FILE=str(self.paths_file)), cwd=self.repo)
        return run, self._outputs()

    def _gate(self, paths: str | None = None, **extra: str) -> tuple[subprocess.CompletedProcess[str], dict[str, str]]:
        if paths is not None:
            self.paths_file.write_text(paths, encoding="utf-8")
        env = self._env(GH_TOKEN="dummy", PR="7", HEAD_SHA=HEAD, BASE_SHA=BASE, PATHS_FILE=str(self.paths_file))
        env.update(extra)
        run = self._run(_step(self.wf, "review", "gate"), env)
        return run, self._outputs()

    def _job(self, config: bytes | None, changes: list[dict[str, Any]], changed_files: Any = "listed",
             head: str = HEAD, base_in_pr: str | None = None, listed: int = 1) -> dict[str, Any]:
        """Run the review job's steps from the exclude step through the fetch, in order, matching GitHub Actions'
        contract: a failed job drops its job outputs, and a post-gate step runs unless its if guards on excluded."""
        self._config(config)
        self._fetch(changed_files=len(changes) + listed if changed_files == "listed" else changed_files,
                    listed=listed, head=head, extra=changes, run_step=False)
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
        run, gate_out = self._gate()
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
        # With no config the gate makes no API call at all: it passes with no gh on the PATH.
        run, out = self._gate("[]", PATH="/usr/bin:/bin")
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

    def test_a_change_touching_an_excluded_path_never_reaches_claude(self) -> None:
        config_with_sub = _cfg([
            _entry("docs/licensed-data/"),
            _entry("catalog/metrics.json", "generated"),
            _entry("metrics.json", "generated"),
            _entry("modules/vendor/data.txt"),
        ])
        cases = {
            "a file added in an excluded folder": ([_change("docs/licensed-data/new.txt", "added")], "docs/licensed-data"),
            "an excluded file changed": ([_change("catalog/metrics.json")], "catalog/metrics.json"),
            "a single-segment excluded file changed": ([_change("metrics.json")], "metrics.json"),
            "an excluded file renamed away": ([_change("catalog/moved.json", "renamed", previous="catalog/metrics.json")], "catalog/metrics.json"),
            "a file renamed into an excluded folder": ([_change("docs/licensed-data/b.txt", "renamed", previous="src/b.txt")], "docs/licensed-data"),
            "an excluded path in another letter case": ([_change("DOCS/Licensed-Data/x.txt", "added")], "docs/licensed-data"),
            "an excluded folder named as a file": ([_change("docs/licensed-data", "added")], "docs/licensed-data"),
            "an excluded file removed": ([{**_change("catalog/metrics.json", "removed"), "sha": None}], "catalog/metrics.json"),
            "a submodule gitlink ancestor of an excluded path": ([_change("modules/vendor")], "modules/vendor/data.txt"),
        }
        for label, (changes, hit) in cases.items():
            with self.subTest(label):
                self._reset()
                ran = self._job(config_with_sub, changes)
                self.assertEqual(ran["exclude"].returncode, 0, f"{label}: the exclude step failed")
                self.assertIn("gate", ran, f"{label}: the gate did not run")
                # The gate exits 0 so GitHub Actions preserves jobs.review.outputs.excluded for the post job, while
                # every step after the gate is skipped by its if condition.
                self.assertEqual(ran["gate"].returncode, 0, f"{label}: the gate failed instead of handing off to post")
                self.assertIn("A person must review it", ran["gate"].stdout + ran["gate"].stderr)
                self.assertNotIn("fetch", ran, f"{label}: the change was fetched")
                self.assertFalse((self.ctx / "head").exists() or (self.ctx / "pr.diff").exists(), f"{label}: head/ or pr.diff was written")
                excluded = ran["outputs"].get("excluded", "")
                self.assertEqual(json.loads(excluded or "null"), [hit], f"{label}: the gate's output doesn't name the excluded path")
                post, bodies = self._post(excluded, review_result="success")
                self.assertNotEqual(post.returncode, 0, f"{label}: the post job passed")
                self.assertTrue(len(bodies) == 1, f"{label}: the post job did not post one comment")
                self.assertTrue(bodies[0].startswith(f"Claude review (Opus) at {HEAD}: BLOCK"), f"{label}: not a BLOCK")
                self.assertIn(f"`{hit}`", bodies[0])
                self.assertIn("A person must review it", bodies[0])

    def test_a_credential_shaped_excluded_path_is_withheld(self) -> None:
        # Excluded path names travel through job outputs and the post job's comment, so credential-shaped entries
        # (alone or joined across entries) must be withheld in the gate and again in the post job.
        cred_token = "ghs_1234567_" + FAKE_JWT[:24]
        head_part, tail_part = "ghs_1234567_", FAKE_JWT[:24]
        cases = {
            "single credential-shaped path": ([_entry(f"docs/{cred_token}/a.txt")], [_change(f"docs/{cred_token}/a.txt")], cred_token),
            "credential split across two excluded paths": ([_entry(f"docs/{head_part}"), _entry(tail_part)],
                                                           [_change(f"docs/{head_part}/a.txt"), _change(f"{tail_part}/b.txt")], tail_part),
        }
        for label, entries, changes, secret in ((k, *v) for k, v in cases.items()):
            with self.subTest(label):
                self._reset()
                ran = self._job(_cfg(entries), changes)
                self.assertEqual(ran["exclude"].returncode, 0, f"{label}: exclude failed")
                self.assertNotIn("paths", ran["exclude_outputs"], f"{label}: exclude wrote raw paths to step outputs")
                self.assertNotIn(secret, ran["exclude"].stdout + ran["exclude"].stderr)
                self.assertEqual(ran["gate"].returncode, 0, f"{label}: gate failed")
                self.assertFalse(self.paths_file.exists(), f"{label}: gate left PATHS_FILE on disk")
                self.assertNotIn("fetch", ran, f"{label}: fetch ran")
                excluded = ran["outputs"].get("excluded", "")
                self.assertEqual(excluded, "withheld", f"{label}: gate did not withhold credential-shaped path")
                self.assertNotIn(secret, ran["gate"].stdout + ran["gate"].stderr + excluded)
                post, bodies = self._post(excluded, review_result="success")
                self.assertNotEqual(post.returncode, 0, f"{label}: post job passed")
                self.assertEqual(len(bodies), 1)
                self.assertIn("(path names withheld)", bodies[0])
                self.assertNotIn(secret, bodies[0])
        # Even when a PR does not touch a credential-shaped excluded path, exclude writes no raw step output, removes
        # the raw base config from the checkout, and gate removes PATHS_FILE before Claude can start.
        self._reset()
        ran = self._job(_cfg([_entry(f"docs/{cred_token}/a.txt")]), [_change("src/other.txt")])
        self.assertEqual(ran["exclude"].returncode, 0)
        self.assertEqual(ran["gate"].returncode, 0)
        self.assertNotIn("paths", ran["exclude_outputs"])
        self.assertFalse((self.repo / CONFIG).exists() or (self.repo / CONFIG).is_symlink(), "raw review config stayed in checkout before Claude starts")
        self.assertFalse(self.paths_file.exists() or self.paths_file.is_symlink(), "gate left PATHS_FILE on disk before Claude starts")
        self.assertNotIn(cred_token, ran["exclude"].stdout + ran["exclude"].stderr + ran["gate"].stdout + ran["gate"].stderr)
        # Defense-in-depth: even if a credential-shaped JSON array reached post directly, post withholds its names.
        self._reset()
        self._fetch(changed_files=1, listed=1, run_step=False)
        post, bodies = self._post(json.dumps([f"docs/{cred_token}"]), review_result="success")
        self.assertNotEqual(post.returncode, 0)
        self.assertEqual(len(bodies), 1)
        self.assertIn("(path names withheld)", bodies[0])
        self.assertNotIn(cred_token, bodies[0])

    def test_a_large_manifest_does_not_hit_argv_limits(self) -> None:
        # 291 changed files with ~520-byte names exceed Linux's 128 KiB single-argument limit if passed via --argjson.
        long_dir = "/".join(["d" * 40] * 12)
        changes = [_change(f"{long_dir}/file-{i:03d}.txt") for i in range(291)]
        ran = self._job(CONFIG_OK, changes)
        self.assertEqual(ran["exclude"].returncode, 0)
        self.assertEqual(ran["gate"].returncode, 0, "gate failed on a 291-file long-path manifest: " + ran["gate"].stdout + ran["gate"].stderr)
        self.assertNotIn("excluded", ran["outputs"])
        self.assertIn("fetch", ran)

    def _reset(self) -> None:
        shutil.rmtree(self.ctx, ignore_errors=True)
        shutil.rmtree(self.stub / "posted", ignore_errors=True)
        self.paths_file.unlink(missing_ok=True)
        (self.repo / CONFIG).unlink(missing_ok=True)
        for rel in CHECKOUT_FILES:
            (self.repo / rel).parent.mkdir(parents=True, exist_ok=True)
            (self.repo / rel).write_text("made-up text\n", encoding="utf-8")

    def test_a_change_touching_no_excluded_path_reviews_as_today(self) -> None:
        # A sibling whose name starts like an excluded folder's (or a sibling submodule) is not inside it.
        cfg = _cfg([_entry("docs/licensed-data/"), _entry("catalog/metrics.json", "generated"), _entry("modules/vendor/data.txt")])
        ran = self._job(cfg, [_change("catalog/other.json"), _change("docs/licensed-data-old/c.txt"),
                              _change("modules/vendor-other/x.txt"), _change("src/new.txt", "renamed", previous="src/old.txt")])
        self.assertEqual(ran["exclude"].returncode, 0, "the exclude step failed")
        self.assertEqual(ran["gate"].returncode, 0, "the gate stopped a change that touches no excluded path")
        self.assertNotIn("excluded", ran["outputs"])
        self.assertFalse((self.repo / CONFIG).exists() or (self.repo / CONFIG).is_symlink(), "raw review config stayed in checkout before Claude starts")
        self.assertFalse(self.paths_file.exists() or self.paths_file.is_symlink(), "gate left PATHS_FILE on disk before Claude starts")
        self.assertEqual(ran["fetch"].returncode, 0, "the fetch failed")
        self.assertEqual(self._check("APPROVE")["verdict"], "APPROVE")

    def test_a_change_list_that_may_be_incomplete_stops_the_gate(self) -> None:
        # The compare API lists at most 300 files; a list that falls short of the PR's count, hits the 300 cap, or
        # describes a moved head or base could leave out the very file the config names, so the gate fails closed.
        cases: dict[str, dict[str, Any]] = {
            "the count differs": {"changes": [_change("src/b.txt")], "changed_files": 9},
            "no usable count": {"changes": [_change("src/b.txt")], "changed_files": None},
            "300 files at the compare API cap": {"changes": [_change(f"src/f{i}.txt") for i in range(299)], "changed_files": 300},
            "the PR head moved": {"changes": [_change("src/b.txt")], "head": "9" * 40},
            "the PR base moved": {"changes": [_change("src/b.txt")], "base_in_pr": "9" * 40},
        }
        for label, kwargs in cases.items():
            with self.subTest(label):
                self._reset()
                ran = self._job(CONFIG_OK, **kwargs)
                self.assertNotEqual(ran["gate"].returncode, 0, f"{label}: the gate let the change through")
                self.assertIn("could not be read", ran["gate"].stdout + ran["gate"].stderr)
                self.assertNotIn("excluded", ran["outputs"])
                self.assertNotIn("fetch", ran)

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


if __name__ == "__main__":
    unittest.main()
