"""Check a Claude Review workflow file for the credential boundary of the two-job design.

Usage: python3 check_boundary.py <path to claude-review.yml>      (needs PyYAML)
       python3 check_boundary.py --config <path to claude-review-config.json>

Exit 0: the boundary holds. Exit 1: it doesn't, or the file uses a form this check can't verify, with one
line per problem (a file with no Claude step is not the reviewed design, so it is exit 1). Exit 2: the file
can't be read as a workflow.

It fails closed: it passes only the reviewed two-job design, and for anything else it reports which rule
the file breaks, rather than looking for known-bad spellings. Fingerprints pin the design as parsed
(canonical JSON, so comments and formatting don't matter): the workflow's triggers (TRIGGERS_SHA256), the
resolve job (RESOLVE_JOB_SHA256), the job that holds the credential (REVIEW_JOB_SHA256, which covers its
runner, environment, condition, and every run step, since a run step can reach the Claude step through
$GITHUB_ENV or files), and, last, the whole workflow (WORKFLOW_SHA256, so no job can be added, removed, or
changed). The part fingerprints stay so a failure names the part that changed. Changing anything, or
bumping an action (REVIEWED_ACTIONS), means reviewing the change and updating the pins here. Each repo's
copy of the workflow must therefore be the reviewed file, apart from comments and formatting.

PyYAML reads YAML 1.1 and GitHub reads YAML 1.2, which differ on some unquoted values (`off`, `yes`, `0b1`,
`0777`, `1_000`, `1e3`, dates) and on what counts as a line break (NEL, LS, PS, and lone CR when a reader splits
lines only at LF). An unquoted value the two read differently, a number with a leading zero, any explicit YAML tag
(`!!bool`, `!!int`, `!!pairs`), a bare CR (not followed by LF), or a NEL, LS, or PS character anywhere is exit 2,
and the whole-workflow fingerprint takes the top-level keys as written, so the fingerprints don't rest on a reading
where the two parsers are known to differ. Both the workflow and `--config` are opened as raw bytes and must be
plain regular files reached through no symlink, junction, reparse point, or nested `.git` entry in the checked path
(exit 1 otherwise).

A job holds the credential if anything in it names `secrets` in any form (a dotted or indexed name in any
case, toJSON(secrets), `secrets: inherit`) apart from secrets.GITHUB_TOKEN, runs the Claude action, or can
mint an OIDC token (id-token permission). For every such job, besides its fingerprint:
  - the workflow's top-level permissions are `{}`, and its triggers are the reviewed design's
    (TRIGGERS_SHA256), so no event the design doesn't expect can start the credential job;
  - the job runs steps (a reusable workflow at job level can't be checked here) and declares its own
    permissions, each `read` or `none`;
  - the job sets only the keys in JOB_KEYS (no container, services, defaults, or env), each action step
    only id, name, uses, and with, and the workflow sets no env or defaults;
  - every `uses:` step is one of the reviewed action revisions in REVIEWED_ACTIONS (actions/checkout and
    anthropics/claude-code-action at the pinned commits); any other action, revision, subpath, local or
    composite action fails, so bumping an action means reviewing it and adding its pin here;
  - every checkout passes only ref, fetch-depth, and persist-credentials, with persist-credentials false,
    and ref set to the resolve job's `context` output; that counts only when the job needs resolve, and the
    resolve job holds no secret, reads only, and is, as parsed, the reviewed design's (RESOLVE_JOB_SHA256,
    covering its steps, env, shell, and conditions), and the credential job needs exactly resolve and runs
    only when resolve found a PR. No ref, or github.sha, depends on the event, so fails;
  - every Claude step passes only claude_code_oauth_token, github_token (the workflow token), prompt, and
    claude_args, sets no env, and its claude_args use only --model, --effort, --permission-mode,
    --tools, --strict-mcp-config, --setting-sources, --allowedTools, --disallowedTools, and --json-schema,
    with --tools limited to Read, Grep, and Glob, --permission-mode default, --strict-mcp-config given bare,
    --setting-sources user (so no .claude/settings.json in the checkout can add a hook, a statusLine or
    apiKeyHelper command, or an env value, which Claude Code runs whatever --tools says), each
    allow rule a Read, Grep, or Glob of ./** or the review context folder, each of Read, Grep, and Glob
    denied on every path in PROTECTED_PATHS (.git, where the action writes the job's token, the process and
    device trees, and Claude's and the CLI's configuration), judged by what each deny rule matches in Claude
    Code's rule syntax (its root, its literal folders, and whether it takes the whole tree), so another
    spelling, a wildcard, a . or .. part, or a rule for one tool standing in for another doesn't count, and
    every deny rule one Read, Grep, or Glob rule per word, and no #, backslash, $, or
    backtick beyond ${{ runner.temp }}, no shell operator, and nothing outside printable ASCII, spaces,
    and newlines (the action's parser and Python's disagree on each; the shell operators are ; | & < >),
    and no empty value.
Input names and action references compare case-insensitively, and keys that differ only in case are
refused. A file with YAML aliases is refused (exit 2), since aliases can expand without limit. A job that
holds a write permission therefore never holds the Claude credential, and the job that holds it can't write
to the repository, give Claude a shell, or load commands from the checkout's settings.

The credential job must also keep a repo's excluded paths from the session: a run step with id exclude, after
every checkout, deletes them from the working tree, and a run step with id gate, after it and before the change is
fetched or any Claude step runs, stops every change when the repo's config lists any excluded path, so a person
reviews it (no matching can show a change keeps clear of excluded content under another name or encoding). Neither
step (nor anything between them) may set if or continue-on-error, and every step after the gate must guard on
steps.gate.outputs.excluded == '' with no continue-on-error so a stop at the gate skips them all while preserving
jobs.review.outputs.excluded.

--config validates a repo's .github/claude-review-config.json, the list of paths the review keeps from the
session, by the rules the workflow applies to it (exit 0 valid, 1 invalid, 2 can't be read); see check_config.

Messages name the key, the line, and the rule broken, never a value from the file: a workflow can hold
configuration that shouldn't be printed, and these messages go to logs.

The run scripts' content is checked only by the fingerprint: they are this workflow's code, reviewed with
it, and the tests beside this file run this repo's copy of them. It reads the file as data and runs nothing.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import shlex
import stat
import sys
import tempfile
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError:  # pragma: no cover - exercised only without PyYAML
    yaml = None  # type: ignore[assignment]

TRIGGERS_SHA256 = "522a7ad662ed9cda3beae1de8bba47bf29dbb53d6df6801a961a2dcf6fbfe332"
WORKFLOW_SHA256 = "b9759d6415dd2cbf8d89734732db2011b24b41480366ab1bc9a5230237e4a2a9"
REVIEW_JOB_SHA256 = "a2b6e943d9f1e6439886d56785121175ffd0a150184320f61794cba5d30cc57a"
RESOLVE_JOB_SHA256 = "b2df4e9fe75557d43583bc4968ce87f22576433284db100b943d3b7289aa9c3b"
SECRETS = re.compile(r"\bsecrets\b", re.IGNORECASE)
WORKFLOW_TOKEN = re.compile(r"\bsecrets\s*\.\s*github_token\b", re.IGNORECASE)
# The action revisions reviewed for this boundary. Bumping either means reviewing the new revision and adding
# its pin here; until then this check fails, which is the point.
REVIEWED_ACTIONS = frozenset(
    {
        "actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1",
        "anthropics/claude-code-action@bbf0250c9672175517039bce8e01e0ec1dfc7b23",
    }
)
READ_TOOLS = frozenset({"Read", "Grep", "Glob"})
# Keys a credential job, and a step that uses an action in it, may set. Anything else (container, services,
# defaults, a step's shell or working-directory on an action) could change what reaches the Claude step.
JOB_KEYS = frozenset({"name", "needs", "if", "concurrency", "runs-on", "timeout-minutes", "environment", "permissions", "outputs", "steps"})
ACTION_STEP_KEYS = frozenset({"id", "name", "uses", "with"})
CLAUDE_INPUTS = frozenset({"claude_code_oauth_token", "github_token", "prompt", "claude_args"})
CHECKOUT_INPUTS = frozenset({"ref", "fetch-depth", "persist-credentials"})
WORKFLOW_TOKENS = frozenset({"${{ github.token }}", "${{ secrets.github_token }}"})
RESOLVE_REF = "${{ needs.resolve.outputs.context }}"
SINGLE_FLAGS = frozenset({"model", "effort", "permission-mode", "setting-sources", "tools", "json-schema"})
LIST_FLAGS = frozenset({"allowedTools", "allowed-tools", "disallowedTools", "disallowed-tools"})
BARE_FLAGS = frozenset({"strict-mcp-config"})
# Flags the pinned action reads out of claude_args by exact name (base-action/src/parse-sdk-options.ts at bbf0250, v1.0.298).
SEPARATE_WORD_FLAGS = frozenset({"model", "setting-sources", "allowedTools", "allowed-tools", "disallowedTools", "disallowed-tools"})
ALLOW_RULE = re.compile(r"(Read|Grep|Glob)\((\./\*\*|/\$\{\{ runner\.temp \}\}/claude-review/\*\*)\)")
# Paths every read tool must be denied: the process and device trees, the checkout's .git (the pinned action writes
# the job's GitHub token into .git/config), and Claude's and the CLI's configuration. Claude Code applies a Read deny
# to Grep and Glob only best-effort, so each tool needs its own rule, or a rule that means at least as much.
# Each protected folder is listed both as itself and as its tree: dir/** matches what is inside dir, not dir, and Grep
# and Glob take a folder as their path, so a search rooted at the folder itself needs its own deny.
PROTECTED_PATHS = ("//proc", "//proc/**", "//sys", "//sys/**", "//dev", "//dev/**", "./.git", "./.git/**", "~/.claude.json", "~/.claude", "~/.claude/**", "~/.config", "~/.config/**", "~/.ssh", "~/.ssh/**")
# One deny rule per word: a read tool alone (denied everywhere) or with one path. Anything else (another case, a
# space, a comma, a nested parenthesis) is a rule this check can't read, and refused.
DENY_RULE = re.compile(r"(Read|Grep|Glob)(?:\(([^()\s,]+)\))?")
_GLOB_CHARS = frozenset("*?[]{}!\\")
# The review config (.github/claude-review-config.json). A path is plain: parts of letters, digits, '.', '_', and '-'
# joined by '/', with an optional trailing '/' for a folder (both forms name the path and anything under it). That
# leaves out wildcards, backslashes, spaces, control and format characters, and anything outside ASCII, so the exclude
# step can walk and remove each path unambiguously (no path name ever leaves the review job or reaches a comment).
CONFIG_PATH = re.compile(r"[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)*/?")
CONFIG_WHY = ("licensed", "capture", "generated")
CONFIG_MAX_ENTRIES = 64
CONFIG_MAX_BYTES = 65536
_SYMLINK_ERRNOS = frozenset(
    err for name in ("ELOOP", "EMLINK", "EFTYPE") if (err := getattr(errno, name, None)) is not None
)
_NON_PLAIN_ERRNOS = frozenset(
    err for name in ("EISDIR", "ENXIO", "EOPNOTSUPP") if (err := getattr(errno, name, None)) is not None
)
_USE_DIR_FD = (
    os.name == "posix"
    and os.open in getattr(os, "supports_dir_fd", set())
    and os.lstat in getattr(os, "supports_dir_fd", set())
)
_LEAF_FLAGS = (
    os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_BINARY", 0)
)
_LONE_CR = re.compile(r"\r(?!\n)")


class Malformed(Exception):
    """The file is not a workflow this check can read."""


if yaml is not None:

    class _StrictLoader(yaml.SafeLoader):
        """SafeLoader that refuses a mapping with the same key twice (PyYAML would keep the last silently)."""

        def construct_mapping(self, node: Any, deep: bool = False) -> dict[Any, Any]:
            keys = [self.construct_object(k, deep=deep) for k, _ in node.value]
            # Only string keys, plus YAML 1.1's bare `on:` read as true; a date, number, or other key type
            # can't be compared or fingerprinted, and a workflow never needs one.
            for key in keys:
                if not isinstance(key, str) and key is not True:
                    raise Malformed(f"a mapping at line {node.start_mark.line + 1} has a key that is not a string ({type(key).__name__})")
            if len(keys) != len(set(keys)):
                raise Malformed(f"a mapping at line {node.start_mark.line + 1} has the same key twice")
            return super().construct_mapping(node, deep=deep)


class CaseCollision(Exception):
    """Two keys differ only in case: GitHub folds them, so which one wins can't be read from the file."""


def _flat(node: Any, seen: frozenset[int] = frozenset()) -> str:
    """Every key and string in a YAML subtree, joined; refuses a cycle (a recursive YAML alias)."""
    if isinstance(node, (dict, list)):
        if id(node) in seen:
            raise Malformed("the YAML refers to itself (a recursive alias)")
        seen = seen | {id(node)}
        items = node.items() if isinstance(node, dict) else enumerate(node)
        return "\n".join(_flat(k, seen) + "\n" + _flat(v, seen) for k, v in items)
    return "" if node is None else str(node)


# YAML 1.2 core schema, which GitHub reads: an unquoted scalar matching one of these is that type, and
# anything else is a string.
_YAML12 = (
    ("bool", re.compile(r"true|True|TRUE|false|False|FALSE")),
    ("int", re.compile(r"[-+]?[0-9]+|0o[0-7]+|0x[0-9a-fA-F]+")),
    ("float", re.compile(r"[-+]?(?:\.[0-9]+|[0-9]+(?:\.[0-9]*)?)(?:[eE][-+]?[0-9]+)?|[-+]?\.(?:inf|Inf|INF)|\.(?:nan|NaN|NAN)")),
    ("null", re.compile(r"~|null|Null|NULL|")),
)


def _same_in_yaml12(node: Any, root: bool = True) -> None:
    """Raise Malformed for an unquoted scalar that PyYAML (YAML 1.1) and GitHub (YAML 1.2) read differently."""
    if isinstance(node, yaml.ScalarNode):
        if node.style is None:  # plain, unquoted
            kind = next((k for k, rx in _YAML12 if rx.fullmatch(node.value)), "str")
            read = node.tag.rsplit(":", 1)[-1]
            if read != kind:
                raise Malformed(
                    f"an unquoted value at line {node.start_mark.line + 1} is {read} to this check's YAML 1.1 parser but {kind} "
                    f"under YAML 1.2, which GitHub reads; write it so both read it as the same type"
                )
            if read == "int" and re.fullmatch(r"[-+]?0[0-9]+", node.value):
                raise Malformed(
                    f"an unquoted number at line {node.start_mark.line + 1} has a leading zero, which YAML 1.1 reads as "
                    f"octal and YAML 1.2 as decimal; drop the leading zero"
                )
    elif isinstance(node, yaml.SequenceNode):
        for item in node.value:
            _same_in_yaml12(item, False)
    elif isinstance(node, yaml.MappingNode):
        for key, value in node.value:
            if not (root and isinstance(key, yaml.ScalarNode) and key.style is None and key.value == "on"):
                _same_in_yaml12(key, False)
            _same_in_yaml12(value, False)


def _string_keys_below_top(wf: dict[Any, Any]) -> None:
    """Below the top level every key must be a string (a bare `on:` deeper down reads as true)."""
    stack: list[Any] = list(wf.values())
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            for key, value in node.items():
                if not isinstance(key, str):
                    raise Malformed(f"a mapping below the top level has a key that is not a string ({type(key).__name__})")
                stack.append(value)
        elif isinstance(node, tuple):  # one (key, value) pair of a !!pairs or !!omap
            if not isinstance(node[0], str):
                raise Malformed(f"a mapping below the top level has a key that is not a string ({type(node[0]).__name__})")
            stack.extend(node[1:])
        elif isinstance(node, list):
            stack.extend(node)


def _holds_credential(job: dict[str, Any]) -> bool:
    """A job holds the credential if it names a secret, runs the Claude action, or can mint an OIDC token."""
    if _holds_secret(job):
        return True
    # Keys are compared in any case, as GitHub reads them.
    for step in job.get("steps") or []:
        if isinstance(step, dict) and any(
            str(k).lower() == "uses" and "claude-code-action" in str(v).lower() for k, v in step.items()
        ):
            return True
    perms = next((v for k, v in job.items() if str(k).lower() == "permissions"), None)
    if isinstance(perms, str):
        return _norm(perms) != "read-all"
    if isinstance(perms, dict):
        return any(
            str(k).lower() == "id-token" and not (isinstance(v, str) and _norm(v) == "none") for k, v in perms.items()
        )
    return False


def _holds_secret(node: Any) -> bool:
    return bool(SECRETS.search(WORKFLOW_TOKEN.sub("", _flat(node))))


def _norm(value: Any) -> str:
    """Lowercase, single-spaced, with ${{ and }} spaced one way, so equal expressions compare equal."""
    text = re.sub(r"\s+", " ", str(value)).strip().lower()
    return re.sub(r"\s*\}\}", " }}", re.sub(r"\$\{\{\s*", "${{ ", text))


def _mapping(value: Any, what: str) -> dict[str, Any]:
    """A mapping with string keys, folded to lowercase; None reads as empty."""
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise Malformed(f"{what} is not a mapping")
    out: dict[str, Any] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            raise Malformed(f"{what} has a key that is not a string ({type(key).__name__})")
        low = key.lower()
        if low in out:
            raise CaseCollision(f"{what} has two keys that differ only in case")
        out[low] = item
    return out


def _claude_args(text: str, where: str, problems: list[str]) -> None:
    """Check a claude_args string against the allowed flags, their arity, and their values."""
    # The action's parser (whole-line # removal, shell-metacharacter escaping, then shell-quote) and Python's
    # shlex disagree on #, \\, $, backticks, and ; | & < >, so any of them could make claude_args read one way
    # here and run another way there. The design uses none of them; they are refused rather than imitated.
    # Only the literal ${{ runner.temp }}, which GitHub substitutes before the action sees it, may carry a $.
    # Characters outside printable ASCII (a non-breaking space, a tab, other Unicode whitespace) split
    # tokens differently in shlex and shell-quote, so only printable ASCII, spaces, and newlines pass.
    if any(not (" " <= c <= "~" or c == "\n") for c in text):
        problems.append(f"{where}: claude_args holds characters outside printable ASCII, spaces, and newlines, which the two parsers split differently")
    bare = text.replace("${{ runner.temp }}", "")
    for ch, why in (("#", "starts a comment the action drops, even mid-word"), ("\\", "joins or escapes differently in the action"),
                    ("$", "is a variable the action would expand"), ("`", "is a command substitution")):
        if ch in bare:
            problems.append(f"{where}: claude_args holds {ch!r}, which {why}")
    for ch in ";|&<>":
        if ch in bare:
            problems.append(f"{where}: claude_args holds {ch!r}, a shell operator the action's parser splits on")
    try:
        tokens = shlex.split(text, comments=False, posix=True)
    except ValueError:
        problems.append(f"{where}: claude_args can't be parsed (an unclosed quote)")
        return
    # Flag names match exactly, as the CLI matches them; each occurrence is counted with its own values.
    occurrences: list[tuple[str, list[str]]] = []
    for tok in tokens:
        if tok == "":
            problems.append(f"{where}: claude_args has an empty value, which the action reads as no value at all")
            continue
        if tok.startswith("--"):
            name, eq, value = tok[2:].partition("=")
            if name not in SINGLE_FLAGS | LIST_FLAGS | BARE_FLAGS:
                problems.append(f"{where}: claude_args passes a flag this check doesn't allow (flag names match exactly, case included)")
                occurrences.append(("", []))
                continue
            if eq and not value:
                problems.append(f"{where}: claude_args has --{name}= with an empty value, which the action reads as no value at all")
            occurrences.append((name, [value] if eq and value else []))
            if eq and name in BARE_FLAGS:
                problems.append(f"{where}: --{name} takes no value")
            # The action reads these flags itself, but only when the value is a separate word; the = form passes it
            # by unread (for --setting-sources it then loads every settings source and passes both forms on).
            if eq and name in SEPARATE_WORD_FLAGS:
                problems.append(f"{where}: --{name} must be given as a separate word (--{name} <value>); the action reads the = form as another flag")
        elif tok.startswith("-"):
            problems.append(f"{where}: claude_args passes a short option, which the CLI would read as a flag")
        elif not occurrences or not occurrences[-1][0]:
            problems.append(f"{where}: claude_args has a value with no flag before it")
        else:
            name, values = occurrences[-1]
            if name in BARE_FLAGS:
                problems.append(f"{where}: --{name} takes no value, but a value follows it")
            elif name in SINGLE_FLAGS and values:
                problems.append(f"{where}: --{name} takes one value, but another follows it")
            else:
                values.append(tok)
    seen: dict[str, list[str]] = {}
    for name, values in occurrences:
        if not name:
            continue
        if name in SINGLE_FLAGS | LIST_FLAGS and not values:
            problems.append(f"{where}: --{name} is given with no value")
        if name in SINGLE_FLAGS and name in seen:
            problems.append(f"{where}: --{name} must be given once")
        seen.setdefault(name, []).extend(values)
    tools = [t.strip() for v in seen.get("tools", []) for t in re.split(r"[,\s]+", v) if t.strip()]
    if not tools:
        problems.append(f"{where}: no --tools list, so the session keeps the default tools (a shell among them)")
    elif not set(tools) <= READ_TOOLS:
        problems.append(f"{where}: --tools includes a tool other than Read, Grep, and Glob")
    if seen.get("permission-mode") != ["default"]:
        problems.append(f"{where}: --permission-mode is not default")
    if "strict-mcp-config" not in seen:
        problems.append(f"{where}: no --strict-mcp-config, so MCP servers from settings or the login can load")
    if seen.get("setting-sources") != ["user"]:
        problems.append(f"{where}: --setting-sources is not exactly user, so the checkout's .claude/settings.json can add hooks or commands that run with the token")
    for name in ("allowedTools", "allowed-tools"):
        for rule in seen.get(name, []):
            if not ALLOW_RULE.fullmatch(rule):
                problems.append(f"{where}: --{name} allows a rule that is not a Read, Grep, or Glob of ./** or the review context")
    _deny_list(seen, where, problems)


Target = tuple[str, tuple[str, ...], bool]


def _deny_target(path: str) -> Target | None:
    """What a rule's path means in Claude Code's rule syntax: (root, literal parts, whole tree below them), or None
    when it isn't one fixed file or one whole folder tree. Roots: // is the filesystem root, ~/ the home folder, and
    ./ or no prefix the working directory. A single leading / is relative to the settings file and ~name another
    user's home, so neither pins a path here. A part that is empty, . or .., or holds a wildcard or escape is None:
    the rule would match a different set of paths from the one its spelling suggests."""
    if path.startswith("//"):
        root, rest = "/", path[2:]
    elif path.startswith("~/"):
        root, rest = "~", path[2:]
    elif path.startswith("./"):
        root, rest = ".", path[2:]
    elif path.startswith(("/", "~")):
        return None
    else:
        root, rest = ".", path
    parts = rest.split("/")
    tree = parts[-1] == "**"
    if tree:
        parts = parts[:-1]
    if any(not p or p in (".", "..") or _GLOB_CHARS & set(p) for p in parts):
        return None
    if not tree and not parts:
        return None
    return root, tuple(parts), tree


def _covers(rule: Target, protected: Target) -> bool:
    """A deny rule covers a protected path when it matches every path the protected one does."""
    root, parts, tree = rule
    if root == "/" and not parts and tree:
        return True  # the whole filesystem
    p_root, p_parts, p_tree = protected
    if root != p_root:
        return False
    if not tree:
        return not p_tree and parts == p_parts
    # dir/** matches what is inside dir, not dir itself.
    return p_parts[: len(parts)] == parts and (len(p_parts) >= len(parts) if p_tree else len(p_parts) > len(parts))


def _deny_list(seen: dict[str, list[str]], where: str, problems: list[str]) -> None:
    """Every read tool must be denied on every protected path, by what each rule means rather than how it is spelled."""
    denied: list[tuple[str, Target | None]] = []  # (tool, target); a None target is the tool denied everywhere
    for name in ("disallowedTools", "disallowed-tools"):
        for rule in seen.get(name, []):
            match = DENY_RULE.fullmatch(rule)
            if not match:
                problems.append(f"{where}: --{name} has a rule this check can't read (one Read, Grep, or Glob rule per word, with no space or comma)")
                continue
            if match.group(2) is None:
                denied.append((match.group(1), None))
            else:
                target = _deny_target(match.group(2))
                if target is not None:
                    denied.append((match.group(1), target))
    for tool in ("Read", "Grep", "Glob"):
        for path in PROTECTED_PATHS:
            protected = _deny_target(path)
            if protected is None or not any(t == tool and (target is None or _covers(target, protected)) for t, target in denied):
                problems.append(f"{where}: --disallowedTools leaves {tool} allowed on {path}, which holds a token or the session's configuration")


def _exclusion_order(steps: list[dict[str, Any]], where: str, problems: list[str]) -> None:
    """The excluded paths leave the checkout (step exclude), and any repo whose config lists an excluded path routes
    every PR to a person (step gate), before the change is fetched or the session starts; every step after the gate
    must guard on steps.gate.outputs.excluded == '' so a stop at the gate skips them all while keeping job outputs intact."""
    def by_id(key: str) -> list[int]:
        low = key.lower()
        return [i for i, s in enumerate(steps) if isinstance(s.get("id"), str) and s["id"].lower() == low]

    def uses(prefix: str) -> list[int]:
        return [i for i, s in enumerate(steps) if str(s.get("uses", "")).strip().lower().startswith(prefix)]

    exclude, gate = by_id("exclude"), by_id("gate")
    if len(exclude) != 1 or "run" not in steps[exclude[0]] or "uses" in steps[exclude[0]]:
        problems.append(f"{where}: has no single run step with id exclude, which deletes the excluded paths before the session")
    if len(gate) != 1 or "run" not in steps[gate[0]] or "uses" in steps[gate[0]]:
        problems.append(f"{where}: has no single run step with id gate, which routes repos with excluded paths to a person before the session")
    if (
        len(exclude) != 1 or "run" not in steps[exclude[0]] or "uses" in steps[exclude[0]]
        or len(gate) != 1 or "run" not in steps[gate[0]] or "uses" in steps[gate[0]]
    ):
        return
    claude = uses("anthropics/claude-code-action")
    fetch = [i for i, s in enumerate(steps) if s.get("name") == "Fetch the change"]
    if any(i > exclude[0] for i in uses("actions/checkout")):
        problems.append(f"{where}: a checkout comes after the exclude step, which would put the excluded paths back")
    if gate[0] < exclude[0]:
        problems.append(f"{where}: the gate step comes before the exclude step")
    if not claude or not fetch or any(i < gate[0] for i in claude + fetch):
        problems.append(f"{where}: the change is fetched, or the Claude step runs, before the gate step (or there is no such step)")
    if claude and fetch and max(fetch) >= min(claude):
        problems.append(f"{where}: the change is fetched after the Claude step")
    for i in range(exclude[0], gate[0] + 1):
        if "if" in steps[i] or "continue-on-error" in steps[i]:
            problems.append(f"{where}, step {i + 1}: sets if or continue-on-error, so a stop at the exclude or gate step might not stop it")
    for i in range(gate[0] + 1, len(steps)):
        if "continue-on-error" in steps[i]:
            problems.append(f"{where}, step {i + 1}: sets continue-on-error after the gate step")
        cond = re.sub(r"^\$\{\{ (.*) \}\}$", r"\1", _norm(steps[i].get("if", "")))
        if cond != "success() && steps.gate.outputs.excluded == ''":
            problems.append(f"{where}, step {i + 1}: does not guard against steps.gate.outputs.excluded, so a stop at the gate step might not stop it")


class _DuplicateKey(Exception):
    """A JSON object gives the same key twice."""


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    keys = [k for k, _ in pairs]
    if len(keys) != len(set(keys)):
        raise _DuplicateKey
    return dict(pairs)


def _refuse_constant(_: str) -> Any:
    raise ValueError("not JSON")  # NaN and Infinity, which Python reads and JSON doesn't define


def _is_link(path: Path, st: os.stat_result) -> bool:
    """True when st or path is a symlink, junction, or Windows reparse point (checked by type, never by name)."""
    isjunction = getattr(os.path, "isjunction", None)
    return bool(
        stat.S_ISLNK(st.st_mode)
        or (getattr(st, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0))
        or (isjunction is not None and isjunction(path))
    )


def _is_bad_part(part: str) -> bool:
    return part == ".." or (os.name == "nt" and ":" in part)


def _git_entry_state(directory: Path) -> str:
    """Return 'dir' or 'file' for a non-link .git entry, 'none' if absent, 'non_plain' for a link/special, or 'error'."""
    git_path = directory / ".git"
    try:
        git_st = os.lstat(git_path)
    except OSError as err:
        return "none" if err.errno in (errno.ENOENT, errno.ENOTDIR) else "error"
    if _is_link(git_path, git_st):
        return "non_plain"
    return "dir" if stat.S_ISDIR(git_st.st_mode) else "file" if stat.S_ISREG(git_st.st_mode) else "non_plain"


def _find_git_root_from(start: Path, tail: tuple[str, ...]) -> tuple[Path, tuple[str, ...]] | None:
    """Stop at the first .git below start. Accept a plain .git directory or a verified linked worktree."""
    cur = start
    for i, part in enumerate(tail[:-1]):
        if _is_bad_part(part):
            break
        cur = cur / part
        try:
            st = os.lstat(cur)
        except OSError:
            break
        if _is_link(cur, st) or not stat.S_ISDIR(st.st_mode):
            break
        state = _git_entry_state(cur)
        if state == "dir" or (state == "file" and _is_linked_worktree(cur)):
            return cur, tail[i + 1 :]
        if state != "none":
            break
    return None


def _prefix_match_len(parts: tuple[str, ...], anchor_parts: tuple[str, ...]) -> int:
    """Length of a non-root anchor_parts prefix strictly above parts (with no '..'), else 0."""
    n = len(anchor_parts)
    if n <= 1 or n >= len(parts) or ".." in anchor_parts:
        return 0
    if os.name == "nt":
        match = tuple(p.casefold() for p in parts[:n]) == tuple(p.casefold() for p in anchor_parts)
    else:
        match = parts[:n] == anchor_parts
    return n if match else 0


def _is_plain_dir(path: Path) -> bool:
    try:
        st = os.lstat(path)
    except OSError:
        return False
    return stat.S_ISDIR(st.st_mode) and not _is_link(path, st)


def _same_dir(cur: Path, st: os.stat_result, cwd: Path, cwd_st: os.stat_result) -> bool:
    if st.st_ino and cwd_st.st_ino:
        return (st.st_dev, st.st_ino) == (cwd_st.st_dev, cwd_st.st_ino)
    try:
        return os.path.samefile(cur, cwd)
    except OSError:
        return False


def _join_posix_target(parent: Path, target: str) -> Path | None:
    """Resolve a POSIX symlink target against a verified symlink-free parent without lexical '..' collapse."""
    if not target or "\x00" in target or (target.startswith("//") and not target.startswith("///")):
        return None
    segs = [s for s in target.split("/") if s and s != "."]
    if target.startswith("/"):
        return None if ".." in segs else Path("/", *segs)
    lead_up = 0
    while lead_up < len(segs) and segs[lead_up] == "..":
        lead_up += 1
    rest = segs[lead_up:]
    if ".." in rest or lead_up >= len(parent.parts):
        return None
    return Path(*parent.parts[: len(parent.parts) - lead_up], *rest)


def _resolve_posix_link_to_cwd(
    cur: Path,
    resolved_parent: Path,
    cwd: Path,
    hops: list[int],
) -> Path | None:
    """Resolve a POSIX symlink strictly toward a canonical ancestor of cwd without entering unrelated dirs."""
    if hops[0] >= 40:
        return None
    visited: set[Path] = {cur, resolved_parent / cur.name}
    hops[0] += 1
    try:
        target = os.readlink(cur)
    except OSError:
        return None
    cand = _join_posix_target(resolved_parent, target)
    if cand is None:
        return None
    while True:
        if len(cand.parts) < len(cwd.parts) and cand.parts == cwd.parts[: len(cand.parts)]:
            return cand
        if hops[0] >= 40:
            return None
        next_cand: Path | None = None
        base = Path("/")
        for idx, seg in enumerate(cand.parts[1:]):
            step = base / seg
            on_cwd = len(step.parts) < len(cwd.parts) and step.parts == cwd.parts[: len(step.parts)]
            on_parent = (
                len(step.parts) <= len(resolved_parent.parts)
                and step.parts == resolved_parent.parts[: len(step.parts)]
            )
            if on_cwd or (on_parent and idx < len(cand.parts) - 2):
                base = step
                continue
            try:
                st = os.lstat(step)
            except OSError:
                return None
            if not stat.S_ISLNK(st.st_mode) or step in visited:
                return None
            visited.add(step)
            hops[0] += 1
            try:
                sub_target = os.readlink(step)
            except OSError:
                return None
            resolved_step = _join_posix_target(base, sub_target)
            if resolved_step is None:
                return None
            next_cand = Path(*resolved_step.parts, *cand.parts[idx + 2 :])
            break
        if next_cand is None:
            return None
        cand = next_cand


def _link_prefixes_cwd(
    cur: Path,
    resolved_parent: Path,
    cwd: Path,
    remaining_dirs: tuple[str, ...],
    hops: list[int] | None = None,
) -> Path | None:
    """On POSIX, return cur's canonical target only if it sits strictly above cwd and any .git root."""
    if os.name == "nt" or resolved_parent.parts[0] != "/" or cwd.parts[0] != "/":
        return None
    if not remaining_dirs or cwd.parts[-1] not in remaining_dirs:
        return None
    hop_count = [0] if hops is None else hops
    cand = _resolve_posix_link_to_cwd(cur, resolved_parent, cwd, hop_count)
    if cand is None:
        return None
    if not (
        1 < len(cand.parts) < len(cwd.parts)
        and cand != resolved_parent
        and cand not in resolved_parent.parents
        and cand.parts == cwd.parts[: len(cand.parts)]
        and _chain_git_status(cand)[0] == "none"
    ):
        return None
    if len(remaining_dirs) == 1 and (len(cwd.parts) - len(cand.parts) != 1 or remaining_dirs[0] != cwd.parts[-1]):
        return None
    return cand


def _match_cwd_after_posix_link(
    cur: Path,
    resolved_parent: Path,
    parts: tuple[str, ...],
    link_index: int,
    cwd: Path,
    cwd_st: os.stat_result,
) -> int:
    """Walk canonical cwd-prefix directories after a POSIX symlink without calling os.lstat under cur."""
    hops = [0]
    phys = _link_prefixes_cwd(cur, resolved_parent, cwd, parts[link_index:-1], hops)
    if phys is None:
        return 0
    for j, seg in enumerate(parts[link_index:-1], start=link_index + 1):
        if _is_bad_part(seg):
            return 0
        expected = cwd.parts[len(phys.parts)]
        if seg == expected:
            next_phys = phys / seg
            try:
                st = os.lstat(next_phys)
            except OSError:
                return 0
            if _is_link(next_phys, st) or not stat.S_ISDIR(st.st_mode):
                return 0
            if _same_dir(next_phys, st, cwd, cwd_st):
                return j
            if _git_entry_state(next_phys) != "none":
                return 0
            phys = next_phys
            continue
        if len(phys.parts) >= len(cwd.parts) - 1 or j >= len(parts) - 1 or cwd.parts[-1] not in parts[j:-1]:
            return 0
        cand_link = phys / seg
        try:
            st = os.lstat(cand_link)
        except OSError:
            return 0
        if not _is_link(cand_link, st):
            return 0
        next_phys = _link_prefixes_cwd(cand_link, phys, cwd, parts[j:-1], hops)
        if next_phys is None or len(next_phys.parts) <= len(phys.parts):
            return 0
        phys = next_phys
    return 0


def _find_cwd_ancestor(parts: tuple[str, ...], cwd: Path, cwd_st: os.stat_result) -> int:
    cur = Path(parts[0])
    for i, part in enumerate(parts[1:-1], start=2):
        if _is_bad_part(part):
            break
        cur = cur / part
        try:
            st = os.lstat(cur)
        except OSError:
            break
        if _is_link(cur, st):
            return _match_cwd_after_posix_link(cur, cur.parent, parts, i, cwd, cwd_st)
        if not stat.S_ISDIR(st.st_mode):
            break
        if _same_dir(cur, st, cwd, cwd_st):
            return i
        if _git_entry_state(cur) != "none":
            break
    return 0


def _cwd_match_len(parts: tuple[str, ...]) -> int:
    """Length of the outermost non-root, non-link prefix strictly above parts matching CWD, else 0."""
    try:
        cwd = Path.cwd()
        cwd_st = os.stat(cwd)
    except OSError:
        return 0
    if len(cwd.parts) <= 1:
        return 0
    lex = _prefix_match_len(parts, cwd.parts)
    if lex:
        return lex if _is_plain_dir(Path(*parts[:lex])) else 0
    return _find_cwd_ancestor(parts, cwd, cwd_st)


def _temp_match_len(parts: tuple[str, ...]) -> int:
    try:
        return _prefix_match_len(parts, Path(tempfile.gettempdir()).parts)
    except OSError:
        return 0


def _resolve_git_path(base: Path, raw: str) -> Path | None:
    target = Path(raw)
    if os.name == "nt" and (bool(target.drive) != bool(target.root) or target.drive.startswith("\\\\") or ":" in raw[len(target.drive) :]):
        return None
    if not target.is_absolute():
        try:
            target = Path(os.path.realpath(base)) / target
        except OSError:
            return None
    return target if _valid_fs_path(target) else None


def _parse_git_target(base: Path, raw: bytes | None, prefix: str) -> Path | None:
    line = b"" if raw is None else raw[:-2] if raw.endswith(b"\r\n") else raw.removesuffix(b"\n")
    if not line or set(line) & {0, 10, 13}:
        return None
    try:
        text = os.fsdecode(line)
    except UnicodeError:
        return None
    return _resolve_git_path(base, rest) if text.startswith(prefix) and (rest := text[len(prefix) :]) else None


def _read_git_target(base: Path, name: str, prefix: str = "", want_dir: bool = False) -> tuple[Path, os.stat_result] | None:
    fd, _ = _open_leaf_path(base, name, "", 4096, "") if _valid_fs_path(base / name) else (None, None)
    if fd is None:
        return None
    try:
        fst = os.fstat(fd)
    except OSError:
        os.close(fd)
        return None
    raw, _ = _read_fd(fd, "", 4096, "")
    target = _parse_git_target(base, raw, prefix)
    return (target, fst) if target is not None and (not want_dir or _is_plain_dir(target)) else None


def _is_linked_worktree(worktree: Path) -> bool:
    """True only when worktree/.git names an admin dir holding commondir and a gitdir back-pointer to worktree/.git."""
    first = _read_git_target(worktree, ".git", "gitdir: ", want_dir=True)
    if first is None or _read_git_target(first[0], "commondir", want_dir=True) is None:
        return False
    back = _read_git_target(first[0], "gitdir")
    if back is None:
        return False
    try:
        back_st = os.lstat(back[0])
    except OSError:
        return False
    return not _is_link(back[0], back_st) and stat.S_ISREG(back_st.st_mode) and _same_dir(back[0], back_st, worktree / ".git", first[1])


def _chain_git_status(path: Path) -> tuple[str, Path | None, str]:
    chain = (path, *path.parents)
    for i, anc in enumerate(chain):
        state = _git_entry_state(anc)
        if state == "none":
            continue
        outer = next((j for j in range(len(chain) - 1, i, -1) if _git_entry_state(chain[j]) != "none"), None)
        if outer is not None and any(not _is_plain_dir(mid) for mid in chain[i:outer]):
            continue
        if state != "dir" and outer is not None:
            return ("ancestor", anc, state) if state == "file" and _is_linked_worktree(anc) else ("refuse", None, state)
        return "ancestor", anc, state
    return "none", None, "none"


def _anchor_from(start: Path, tail: tuple[str, ...]) -> tuple[Path | None, tuple[str, ...]]:
    """Anchor at start (or its repo ancestor) if an ancestor holds/errors on .git, else look below it."""
    try:
        abs_start = Path(os.path.abspath(start))
    except OSError:
        return start, tail
    abs_state, abs_anc, abs_anc_state = _chain_git_status(abs_start)
    if abs_state == "refuse":
        return None, ()
    if abs_state == "ancestor" and abs_anc is not None and not _is_plain_dir(abs_anc):
        return Path(abs_start.anchor), abs_start.parts[1:] + tail
    if abs_state == "ancestor" and abs_anc is not None and abs_anc != abs_start and abs_anc_state == "dir":
        return abs_anc, abs_start.relative_to(abs_anc).parts + tail
    try:
        real_start = Path(os.path.realpath(start))
    except OSError:
        real_start = abs_start
    real_state = _chain_git_status(real_start)[0] if real_start != abs_start else "none"
    if real_state == "refuse":
        return None, ()
    if abs_state == "none" and real_state == "ancestor":
        return Path(abs_start.anchor), abs_start.parts[1:] + tail
    if abs_state == "ancestor" and abs_anc is not None and abs_anc != abs_start:
        return abs_anc, abs_start.relative_to(abs_anc).parts + tail
    if abs_state == "ancestor" or real_state == "ancestor" or _git_entry_state(start) != "none":
        return start, tail
    return _find_git_root_from(start, tail) or (start, tail)


def _check_rooted(path: Path, parts: tuple[str, ...]) -> tuple[Path | None, tuple[str, ...]]:
    cwd_len = _cwd_match_len(parts)
    tmp_len = _temp_match_len(parts)
    if cwd_len and cwd_len >= tmp_len:
        start, tail = Path(*parts[:cwd_len]), parts[cwd_len:]
    elif tmp_len:
        start, tail = Path(*parts[:tmp_len]), parts[tmp_len:]
    else:
        start, tail = Path(path.anchor), parts[1:]
    return _anchor_from(start, tail)


# Anchor and walk design:
# - Pick start: CWD (or drive CWD) for relative paths, or for rooted paths the deeper of a non-link CWD prefix and
#   tempfile.gettempdir() (else the filesystem root). If start or an ancestor of abspath(start)/realpath(start) holds
#   or can't lstat .git, anchor at that repo ancestor when abspath(start) sits strictly below it (so links strictly
#   below repo root are still checked even when CWD preserves them) or at start — refusing a nested non-dir .git unless
#   verified as a linked worktree via its admin folder's commondir and gitdir stat back-pointer. Otherwise use the first
#   plain repo or verified worktree below start.
# - Folders below anchor refuse links/junctions and any .git; links above repo root / CWD, or at/above temp, are not walked.
def _check_root(path: Path) -> tuple[Path | None, tuple[str, ...]] | None:
    """Split path into (anchor, checked_parts) so every repo-controlled component is checked for links and nested .git."""
    parts = path.parts
    if not parts:
        return None
    if not path.root:
        if path.drive:
            return _anchor_from(Path(path.drive), parts[1:]) if len(parts) > 1 else None
        return _anchor_from(Path("."), parts)
    if len(parts) <= 1:
        return None
    return _check_rooted(path, parts)


def _verify_fd(fd: int, expected: os.stat_result | None, label: str, max_bytes: int | None, size_msg: str) -> tuple[int | None, tuple[int, list[str]] | None]:
    try:
        fst = os.fstat(fd)
    except OSError:
        os.close(fd)
        return None, (2, [f"{label} can't be read"])
    if not stat.S_ISREG(fst.st_mode):
        os.close(fd)
        return None, (1, [f"{label} is not a plain file"])
    if expected is not None and expected.st_ino and (fst.st_dev, fst.st_ino) != (expected.st_dev, expected.st_ino):
        os.close(fd)
        return None, (1, [f"{label} changed while being opened"])
    if max_bytes is not None and fst.st_size > max_bytes:
        os.close(fd)
        return None, (1, [size_msg])
    return fd, None


def _check_no_nested_git(target: Path | str, label: str, dir_fd: int | None = None) -> tuple[int, list[str]] | None:
    try:
        os.lstat(target, dir_fd=dir_fd)
    except OSError as err:
        return None if err.errno in (errno.ENOENT, errno.ENOTDIR) else (2, [f"{label} can't be read"])
    return 1, [f"a git repository or submodule is on the way to {label}, not a plain folder"]


def _step_dir_posix(dir_fd: int, part: str, step_flags: int, label: str) -> tuple[int | None, tuple[int, list[str]] | None]:
    try:
        st = os.lstat(part, dir_fd=dir_fd)
    except OSError:
        return None, (2, [f"{label} can't be read"])
    if stat.S_ISLNK(st.st_mode):
        return None, (1, [f"a link is on the way to {label}, not a plain folder"])
    if not stat.S_ISDIR(st.st_mode):
        return None, (1, [f"a path component on the way to {label} is not a plain folder"])
    try:
        next_fd = os.open(part, step_flags, dir_fd=dir_fd)
    except OSError as err:
        if err.errno in _SYMLINK_ERRNOS:
            return None, (1, [f"a link is on the way to {label}, not a plain folder"])
        if err.errno == errno.ENOTDIR:
            return None, (1, [f"a path component on the way to {label} is not a plain folder"])
        return None, (2, [f"{label} can't be read"])
    git_err = _check_no_nested_git(".git", label, dir_fd=next_fd)
    if git_err is not None:
        os.close(next_fd)
        return None, git_err
    return next_fd, None


def _walk_dir_posix(anchor: Path, parents: tuple[str, ...], label: str) -> tuple[int | None, tuple[int, list[str]] | None]:
    dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        dir_fd = os.open(anchor, dir_flags)
    except OSError as err:
        if err.errno == errno.ENOTDIR:
            return None, (1, [f"a path component on the way to {label} is not a plain folder"])
        return None, (2, [f"{label} can't be read"])
    step_flags = dir_flags | getattr(os, "O_NOFOLLOW", 0)
    for part in parents:
        try:
            next_fd, err = _step_dir_posix(dir_fd, part, step_flags, label)
        finally:
            os.close(dir_fd)
        if next_fd is None:
            return None, err
        dir_fd = next_fd
    return dir_fd, None


def _open_leaf_posix(dir_fd: int, leaf: str, label: str, max_bytes: int | None, size_msg: str) -> tuple[int | None, tuple[int, list[str]] | None]:
    try:
        st = os.lstat(leaf, dir_fd=dir_fd)
    except OSError:
        return None, (2, [f"{label} can't be read"])
    if stat.S_ISLNK(st.st_mode):
        return None, (1, [f"{label} is a symlink, not a plain file"])
    if not stat.S_ISREG(st.st_mode):
        return None, (1, [f"{label} is not a plain file"])
    try:
        fd = os.open(leaf, _LEAF_FLAGS, dir_fd=dir_fd)
    except OSError as err:
        if err.errno in _SYMLINK_ERRNOS:
            return None, (1, [f"{label} is a symlink, not a plain file"])
        if err.errno in _NON_PLAIN_ERRNOS:
            return None, (1, [f"{label} is not a plain file"])
        return None, (2, [f"{label} can't be read"])
    return _verify_fd(fd, None, label, max_bytes, size_msg)


def _walk_dir_path(anchor: Path, parents: tuple[str, ...], label: str) -> tuple[Path | None, tuple[int, list[str]] | None]:
    cur = anchor
    for part in parents:
        if os.name == "nt" and ":" in part:
            return None, (1, [f"a path component on the way to {label} is not a plain folder"])
        cur = cur / part
        try:
            st = os.lstat(cur)
        except OSError:
            return None, (2, [f"{label} can't be read"])
        if _is_link(cur, st):
            return None, (1, [f"a link is on the way to {label}, not a plain folder"])
        if not stat.S_ISDIR(st.st_mode):
            return None, (1, [f"a path component on the way to {label} is not a plain folder"])
        git_err = _check_no_nested_git(cur / ".git", label)
        if git_err is not None:
            return None, git_err
    return cur, None


def _open_leaf_path(parent: Path, leaf: str, label: str, max_bytes: int | None, size_msg: str) -> tuple[int | None, tuple[int, list[str]] | None]:
    if os.name == "nt" and ":" in leaf:
        return None, (1, [f"{label} is not a plain file"])
    target = parent / leaf
    try:
        st = os.lstat(target)
    except OSError:
        return None, (2, [f"{label} can't be read"])
    if _is_link(target, st):
        return None, (1, [f"{label} is a symlink, not a plain file"])
    if not stat.S_ISREG(st.st_mode):
        return None, (1, [f"{label} is not a plain file"])
    try:
        fd = os.open(target, _LEAF_FLAGS)
    except OSError as err:
        if err.errno in _SYMLINK_ERRNOS:
            return None, (1, [f"{label} is a symlink, not a plain file"])
        return None, (2, [f"{label} can't be read"])
    return _verify_fd(fd, st, label, max_bytes, size_msg)


def _read_fd(fd: int, label: str, max_bytes: int | None, size_msg: str) -> tuple[bytes | None, tuple[int, list[str]] | None]:
    chunks: list[bytes] = []
    total = 0
    try:
        while max_bytes is None or total <= max_bytes:
            want = 65536 if max_bytes is None else max_bytes + 1 - total
            chunk = os.read(fd, want)
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
    except OSError:
        return None, (2, [f"{label} can't be read"])
    finally:
        os.close(fd)
    raw = b"".join(chunks)
    if max_bytes is not None and len(raw) > max_bytes:
        return None, (1, [size_msg])
    return raw, None


def _is_windows_unc_or_device_path(raw: str) -> bool:
    """True on Windows when raw starts with a UNC, Win32 device/pipe, or NT object-namespace prefix."""
    if os.name != "nt":
        return False
    norm = raw.replace("/", "\\")
    return norm.startswith("\\\\") or norm == "\\??" or norm.startswith("\\??\\")


def _has_windows_non_drive_colon(raw: str) -> bool:
    """True on Windows when raw holds a colon outside an optional ASCII drive-letter prefix (e.g. an ADS path)."""
    if os.name != "nt":
        return False
    rest = raw[2:] if len(raw) >= 2 and raw[0].isascii() and raw[0].isalpha() and raw[1] == ":" else raw
    return ":" in rest


def _valid_fs_path(path: Path) -> bool:
    raw = os.fspath(path)
    if "\x00" in raw or _is_windows_unc_or_device_path(raw) or _has_windows_non_drive_colon(raw):
        return False
    try:
        os.fsencode(raw)
    except UnicodeEncodeError:
        return False
    return True


def _read_plain_file(path: Path, label: str, max_bytes: int | None = None, size_msg: str = "") -> tuple[bytes | None, tuple[int, list[str]] | None]:
    """Read a plain regular file as raw bytes, refusing links, junctions, nested .git, and non-regular files."""
    if not _valid_fs_path(path):
        return None, (2, [f"{label} can't be read"])
    checked = _check_root(path)
    if checked is None:
        return None, (1, [f"{label} is not a plain file"])
    anchor, parts = checked
    if anchor is None:
        return None, (1, [f"a git repository or submodule is on the way to {label}, not a plain folder"])
    if _USE_DIR_FD:
        dir_fd, err = _walk_dir_posix(anchor, parts[:-1], label)
        if dir_fd is None:
            return None, err
        try:
            fd, err = _open_leaf_posix(dir_fd, parts[-1], label, max_bytes, size_msg)
        finally:
            os.close(dir_fd)
    else:
        parent, err = _walk_dir_path(anchor, parts[:-1], label)
        if parent is None:
            return None, err
        fd, err = _open_leaf_path(parent, parts[-1], label, max_bytes, size_msg)
    if fd is None:
        return None, err
    return _read_fd(fd, label, max_bytes, size_msg)


def check_config(path: Path) -> tuple[int, list[str]]:
    """Validate a review config, as the workflow's exclude step does: exit 0 valid, 1 invalid, 2 can't be read.
    Messages name the rule broken and the entry's number, never a value from the file."""
    raw, err = _read_plain_file(path, "the review config", CONFIG_MAX_BYTES, "the review config is larger than 64 KiB")
    if raw is None:
        return err if err is not None else (2, ["the review config can't be read"])
    if not raw.strip():
        return 1, ["the review config is empty"]
    if raw.startswith(b"\xef\xbb\xbf"):
        return 1, ["the review config starts with a byte-order mark"]
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return 1, ["the review config is not valid UTF-8"]
    try:
        doc = json.loads(text, object_pairs_hook=_no_duplicate_keys, parse_constant=_refuse_constant)
    except _DuplicateKey:
        return 1, ["the review config gives the same key twice in one object"]
    except (ValueError, RecursionError):
        return 1, ["the review config is not valid JSON (one object)"]
    if not isinstance(doc, dict) or sorted(doc) != ["excluded", "version"]:
        return 1, ["the review config must be an object with exactly version and excluded"]
    problems: list[str] = []
    version = doc["version"]
    if type(version) is not int or version != 1:
        problems.append("version must be the number 1")
    entries = doc["excluded"]
    if not isinstance(entries, list) or len(entries) > CONFIG_MAX_ENTRIES:
        return 1, problems + ["excluded must be a list of at most 64 entries"]
    seen: set[str] = set()
    for n, entry in enumerate(entries, start=1):
        where = f"excluded entry {n}"
        if not isinstance(entry, dict) or sorted(entry) != ["path", "why"]:
            problems.append(f"{where} must be an object with exactly path and why")
            continue
        if entry["why"] not in CONFIG_WHY or not isinstance(entry["why"], str):
            problems.append(f"{where}: why must be licensed, capture, or generated")
        p = entry["path"]
        if not isinstance(p, str) or not CONFIG_PATH.fullmatch(p):
            problems.append(f"{where}: path must be a plain relative path: parts of letters, digits, '.', '_', and '-' joined by '/', "
                            "with an optional trailing '/' for a folder (both forms protect the path and anything under it), "
                            "and no leading '/', wildcard, backslash, space, or empty part")
            continue
        parts = p.rstrip("/").split("/")
        if any(part in (".", "..") for part in parts):
            problems.append(f"{where}: path has a . or .. part")
        if any(part.lower() == ".git" for part in parts):
            problems.append(f"{where}: path has a .git part")
        if parts[0].lower() == ".github":
            problems.append(f"{where}: path is under .github, which holds the review's own files")
        key = p.rstrip("/").lower()
        if key in seen:
            problems.append(f"{where}: path repeats an earlier entry")
        seen.add(key)
    return (1, problems) if problems else (0, [])


def workflow_digest(node: Any) -> str:
    """SHA-256 of a parsed workflow node (a job, or the triggers) in canonical JSON."""
    return hashlib.sha256(json.dumps(node, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")).hexdigest()


def resolve_job_digest(job: Any) -> str:
    """SHA-256 of the resolve job as parsed (every key, script, env, and condition)."""
    return workflow_digest(job)


def _resolve_ref_ok(jobs: dict[str, Any], job: dict[str, Any], where: str, problems: list[str]) -> None:
    """The resolve job's context output is a trusted ref only from the reviewed design's own job, and only when
    the credential job can't run without it: needs exactly resolve, and runs only when resolve found a PR."""
    cond = re.sub(r"^\$\{\{ (.*) \}\}$", r"\1", _norm(job.get("if", "")))
    if cond != "needs.resolve.outputs.number != ''":
        problems.append(f"{where}: the job's condition is not the reviewed one, so it could run without the resolve job's ref")
    needs = job.get("needs")
    needs_list = [needs] if isinstance(needs, str) else needs if isinstance(needs, list) else []
    if [str(n).lower() for n in needs_list] != ["resolve"]:
        problems.append(f"{where}: checks out needs.resolve.outputs.context but doesn't need exactly the resolve job")
        return
    resolve = _mapping(jobs.get("resolve"), "job resolve")
    if not resolve or _holds_secret(resolve):
        problems.append(f"{where}: the resolve job is missing or holds a secret, so its context output can't be trusted")
        return
    raw_perms = resolve.get("permissions")
    perms = _mapping(raw_perms, "job resolve: permissions") if isinstance(raw_perms, dict) else {}
    if not perms or any(not isinstance(v, str) or _norm(v) not in ("read", "none") for v in perms.values()):
        problems.append(f"{where}: the resolve job doesn't declare read-only permissions")
    outputs = _mapping(resolve.get("outputs"), "job resolve: outputs")
    if _norm(outputs.get("context", "")) != "${{ steps.pr.outputs.context }}":
        problems.append(f"{where}: the resolve job's context output doesn't come from its pr step")
        return
    if resolve_job_digest(jobs.get("resolve")) != RESOLVE_JOB_SHA256:
        problems.append(f"{where}: the resolve job is not the reviewed two-job design's (its steps, env, shell, or conditions differ), so its context output can't be trusted")


def _check(path: Path) -> tuple[int, list[str]]:
    if yaml is None:
        return 2, ["PyYAML is not installed for this Python (pip install pyyaml, or run it with a Python that has it)"]
    raw, read_err = _read_plain_file(path, "the workflow")
    if raw is None:
        return read_err if read_err is not None else (2, ["the workflow can't be read"])
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return 2, ["the workflow is not valid UTF-8"]
    # A bare CR (not followed by LF) is normalized to LF by universal newlines, while readers that split lines only
    # at LF merge the surrounding lines; CRLF stays allowed.
    if _LONE_CR.search(text):
        return 2, ["the workflow contains U+000D without U+000A, a line break readers disagree on, which this check doesn't read"]
    try:
        # Aliases can make a small file expand into a huge tree; a workflow has no need for them.
        # YAML 1.1 (PyYAML) reads NEL, LS, and PS as line breaks and YAML 1.2 doesn't, so text after one can be
        # a comment to this check and part of a run script to another reader; a workflow has no need for them.
        odd = next((ch for ch in "\u0085\u2028\u2029" if ch in text), None)
        if odd is not None:
            return 2, [f"{path} contains U+{ord(odd):04X}, a line break in YAML 1.1 but not in YAML 1.2, which this check doesn't read"]
        events = list(yaml.parse(text, Loader=yaml.SafeLoader))
        if any(isinstance(event, yaml.AliasEvent) for event in events):
            return 2, [f"{path} uses YAML aliases, which this check doesn't read"]
        # An explicit tag (!!bool on, !!int '5', !!pairs) changes how a value is typed, and GitHub's reader
        # handles tags differently from PyYAML; a workflow has no need for them.
        tagged = next((e for e in events if getattr(e, "tag", None) is not None), None)
        if tagged is not None:
            return 2, [f"{path} uses an explicit YAML tag at line {tagged.start_mark.line + 1}, which this check doesn't read"]
        wf = yaml.load(text, Loader=_StrictLoader)  # nosec B506 - a SafeLoader subclass
    except Malformed:
        raise
    except Exception as err:  # noqa: BLE001 - any failure to read or construct the YAML is "can't read", exit 2
        # The type and line only: PyYAML's message quotes the text around the error, which can be a value.
        mark = getattr(err, "problem_mark", None) or getattr(err, "context_mark", None)
        where = f" at line {mark.line + 1}" if mark is not None else ""
        return 2, [f"cannot read {path} as YAML{where}: {type(err).__name__}"]
    if not isinstance(wf, dict):
        return 2, [f"{path} is not a workflow"]
    # An escaped surrogate (\ud800 to \udfff), alone or as a pair, reads as a character no text encoding can write.
    if re.search("[\ud800-\udfff]", _flat(wf)):
        return 2, [f"{path} holds an escaped surrogate (U+D800 to U+DFFF), which is not a Unicode character"]
    _string_keys_below_top(wf)
    # YAML 1.1 reads bare on, yes, and true alike as the boolean true; only the spelling `on` is GitHub's.
    root = yaml.compose(text, Loader=yaml.SafeLoader)
    for key_node, _ in getattr(root, "value", []):
        if key_node.tag == "tag:yaml.org,2002:bool" and key_node.value != "on":
            return 2, [f"{path} has a top-level key at line {key_node.start_mark.line + 1} that YAML reads as true; the trigger key must be spelled on"]
    _same_in_yaml12(root)
    # YAML 1.1 reads a bare `on:` key as the boolean true; at the top level that key is the trigger list.
    if True in wf and "on" in wf:
        return 2, [f"{path} has both on: and 'on':, which YAML reads as two keys"]
    top = _mapping({("on" if k is True else k): v for k, v in wf.items()}, "the workflow")
    jobs = _mapping(top.get("jobs"), "jobs")
    if not jobs:
        return 2, [f"{path} is not a workflow with jobs"]

    problems: list[str] = []
    if top.get("permissions") != {}:
        problems.append("top-level permissions are not {}")
    _mapping(top.get("env"), "workflow-level env")
    if _holds_secret(top.get("env")):
        problems.append("workflow-level env names a secret, so every job holds it")
    elif top.get("env"):
        problems.append("workflow-level env is set, and it reaches every step, the Claude step included")
    if workflow_digest(top.get("on")) != TRIGGERS_SHA256:
        problems.append("the workflow's triggers are not the reviewed two-job design's, so its jobs' conditions can't be trusted")
    if "defaults" in top:
        problems.append("workflow-level defaults are set, and they change how every job's steps run")

    # Every job's shape is checked first, so a malformed job can't hide behind not holding a secret.
    extra_top = sorted(set(top) - {"name", "run-name", "on", "permissions", "env", "defaults", "concurrency", "jobs"})
    if extra_top:
        problems.append(f"the workflow sets top-level keys GitHub doesn't define: {', '.join(extra_top)}")
    for name, raw in jobs.items():
        if not isinstance(raw, dict) or not raw:
            raise Malformed(f"job {name} is empty or not a mapping")
        job = _mapping(raw, f"job {name}")
        if "permissions" in job and not isinstance(job["permissions"], (dict, str)):
            raise Malformed(f"job {name}: permissions is neither a mapping nor a string")
        if "steps" in job:
            if not isinstance(job["steps"], list):
                raise Malformed(f"job {name}: steps is not a list")
            for i, raw_step in enumerate(job["steps"]):
                step = _mapping(raw_step, f"job {name}, step {i + 1}")
                if not step:
                    raise Malformed(f"job {name}, step {i + 1} is empty")
                _mapping(step.get("with"), f"job {name}, step {i + 1}: with")
                _mapping(step.get("env"), f"job {name}, step {i + 1}: env")
        _mapping(job.get("env"), f"job {name}: env")

    for name, raw in jobs.items():
        job = _mapping(raw, f"job {name}")
        if not _holds_credential(job):
            continue
        # The job as a whole (its runner, environment, condition, and every run step, which can reach the
        # Claude step through $GITHUB_ENV or files) must be the reviewed design's; the rules below say why not.
        if workflow_digest(raw) != REVIEW_JOB_SHA256:
            problems.append(f"job {name}: holds the credential and is not the reviewed two-job design's review job (its runner, environment, condition, or steps differ)")
        if "uses" in job:
            problems.append(f"job {name}: a reusable workflow that is handed secrets can't be checked here")
            continue
        extra_keys = sorted(set(job) - JOB_KEYS)
        if extra_keys:
            problems.append(f"job {name}: holds a credential and sets {', '.join(extra_keys)}, which this check doesn't allow")
        perms = job.get("permissions")
        if not isinstance(perms, dict):
            problems.append(f"job {name}: holds a credential but its permissions are not an explicit read-only list")
        else:
            bad = sorted(k for k, v in _mapping(perms, f"job {name}: permissions").items() if not isinstance(v, str) or _norm(v) not in ("read", "none"))
            if bad:
                problems.append(f"job {name}: holds a credential and permissions other than read or none ({', '.join(bad)})")
        for key in _mapping(job.get("env"), f"job {name}: env"):
            problems.append(f"job {name}: env sets {key.upper()}, which reaches the Claude step")
        steps = job.get("steps")
        if not isinstance(steps, list):
            raise Malformed(f"job {name}: steps is not a list")
        _exclusion_order([_mapping(s, f"job {name}, step {i + 1}") for i, s in enumerate(steps)], f"job {name}", problems)
        for i, raw_step in enumerate(steps):
            step = _mapping(raw_step, f"job {name}, step {i + 1}")
            if not step:
                raise Malformed(f"job {name}, step {i + 1} is empty")
            label = f"job {name}, step {i + 1}"
            if "uses" not in step:
                continue
            uses = str(step["uses"]).strip().lower()
            if uses not in REVIEWED_ACTIONS:
                problems.append(f"{label}: uses is not a reviewed revision of actions/checkout or anthropics/claude-code-action")
                continue
            extra_keys = sorted(set(step) - ACTION_STEP_KEYS - ({"env", "if"} if uses.startswith("anthropics/") else set()))
            if extra_keys:
                problems.append(f"{label}: an action step sets {', '.join(extra_keys)}, which this check doesn't allow")
            with_ = _mapping(step.get("with"), f"{label}: with")
            if uses.startswith("actions/checkout@"):
                extra = sorted(set(with_) - CHECKOUT_INPUTS)
                if extra:
                    problems.append(f"{label}: checkout passes {', '.join(extra)}")
                persist = with_.get("persist-credentials")
                if not (persist is False or _norm(persist) == "false"):
                    problems.append(f"{label}: checkout keeps the token in .git/config (persist-credentials is not false)")
                # Without a ref, or with github.sha, the commit depends on the event: on a pull_request run it
                # is the PR's own merge commit. Only the resolve job's pinned base commit is trusted.
                if _norm(with_.get("ref", "")) == RESOLVE_REF:
                    _resolve_ref_ok(jobs, job, label, problems)
                else:
                    problems.append(f"{label}: the checkout ref is not the resolve job's context output, the only ref this check can trust")
                continue
            extra = sorted(set(with_) - CLAUDE_INPUTS)
            if extra:
                problems.append(f"{label}: passes inputs this check doesn't allow: {', '.join(extra)}")
            if "env" in step:
                problems.append(f"{label}: sets env on the Claude step")
            if "github_token" in with_ and _norm(with_["github_token"]) not in WORKFLOW_TOKENS:
                problems.append(f"{label}: github_token is not the workflow token")
            args = with_.get("claude_args", "")
            if not isinstance(args, str):
                problems.append(f"{label}: claude_args is not a string")
                continue
            _claude_args(args, label, problems)
    # Last, the workflow as a whole: the parts above can all hold and the design still be changed around them
    # (the post job, which turns a BLOCK into a failed run, removed; a job added or altered).
    # Keys as written: GitHub doesn't fold the case of a workflow's top-level keys (Jobs: is not jobs:).
    if workflow_digest({("on" if k is True else k): v for k, v in wf.items()}) != WORKFLOW_SHA256:
        problems.append("the workflow as a whole is not the reviewed two-job design (a job was added, removed, or changed; the post job turns a BLOCK into a failed run)")
    if problems:
        return 1, problems
    return 0, []


_ONE_LINE = re.compile("[\u0000-\u001f\u007f-\u009f\u2028\u2029\ud800-\udfff]")
# GitHub's runner reads "::" at the start of a line, and its older parser reads "##[" anywhere in a line, as a
# workflow command; a key name could carry either, so both are broken up wherever they appear.
_COMMAND_MARKS = re.compile(r"::|##")


def check(path: Path) -> tuple[int, list[str]]:
    """Return (exit code, messages), each message one line with no workflow-command marks: a key holding a line
    break, a control character, "::", or "##" could otherwise make GitHub read a log line as a command."""
    code, messages = _check_any(path)
    return code, [_clean_message(m) for m in messages]


def _clean_message(message: str) -> str:
    """One line, no lone surrogates, and no workflow-command marks."""
    return _COMMAND_MARKS.sub(lambda mark: mark.group(0)[0] + "?", _ONE_LINE.sub("?", message))


def _check_any(path: Path) -> tuple[int, list[str]]:
    try:
        return _check(path)
    except CaseCollision as err:
        return 1, [f"{path}: {err}"]
    except Malformed as err:
        return 2, [f"{path}: {err}"]
    except RecursionError:
        return 2, [f"{path}: the YAML nests too deeply to check"]
    except (ValueError, TypeError, AttributeError, OverflowError) as err:
        # A value the check can't convert or compare (a number too long to print, keys of mixed types).
        return 2, [f"{path}: a value in the file can't be read ({type(err).__name__})"]


def _is_dir_spelling(raw: str) -> bool:
    """True when a CLI path ends with a separator or '.' segment, which Path() silently strips."""
    seps = ("/", "\\") if os.name == "nt" else ("/",)
    return raw in (".", "..") or raw.endswith(seps) or any(raw.endswith(sep + ".") for sep in seps)


def _check_cli_target(raw: str, is_config: bool) -> tuple[int, list[str]]:
    label = "the review config" if is_config else "the workflow"
    if "\x00" in raw or _is_windows_unc_or_device_path(raw):
        return 2, [f"{label} can't be read"]
    if _is_dir_spelling(raw):
        return 1, [f"{label} is not a plain file"]
    return check_config(Path(raw)) if is_config else check(Path(raw))


def main(argv: list[str]) -> int:
    # A captured or piped stdout on Windows writes cp1252, which can't hold most non-Latin characters; a key or path
    # holding one would otherwise end the run with a traceback. They're written as backslash escapes instead.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="backslashreplace")  # type: ignore[union-attr]
        except (AttributeError, ValueError):
            pass
    if len(argv) >= 2 and argv[1] == "--config":
        if len(argv) != 3:
            print("usage: check_boundary.py <path to claude-review.yml>\n       check_boundary.py --config <path to claude-review-config.json>", file=sys.stderr)
            return 2
        code, messages = _check_cli_target(argv[2], True)
        for line in messages:
            print(("CONFIG: " if code == 1 else "ERROR: ") + _clean_message(line))
        if code == 0:
            print("OK: " + _clean_message(f"{argv[2]} is a valid review config"))
        return code
    if len(argv) != 2:
        print("usage: check_boundary.py <path to claude-review.yml>\n       check_boundary.py --config <path to claude-review-config.json>", file=sys.stderr)
        return 2
    code, messages = _check_cli_target(argv[1], False)
    for line in messages:
        print(("BOUNDARY: " if code == 1 else "ERROR: ") + line)
    if code == 0:
        # The path is the caller's text, so it goes through the same cleaning as every message.
        print("OK: " + _clean_message(f"{argv[1]} keeps the Claude credential in a read-only job with read-only tools"))
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv))
