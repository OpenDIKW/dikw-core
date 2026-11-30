"""Verification gate engine, trigger evaluator, and CI integrity checker.

Implements the ``off`` / ``observe`` / ``enforce`` verification gates across
Claude Code, Codex, and Antigravity:

  * ``tools/check.py`` captures a working-tree fingerprint before running its
    stages and verifies the tree did not change while checks ran, then writes a
    gitignored stamp (``.verify/.verify-stamp.json``).
  * ``triggers`` evaluates base-merged ``.harness/verify/checks.json`` rules,
    detects locked gate-machinery touches (including ``pyproject.toml``
    ``[tool.pytest.ini_options]``), and performs AST-based incremental test
    integrity scanning.
  * ``evidence-check`` verifies ``.verify/evidence.md`` (``VERDICT: PASS``,
    matching ``HEAD-SHA`` and ``TREE-FINGERPRINT``, passing triggered checks,
    fresh ``.verify/proof/<fp12>/`` artifacts, and ``VERIFIED-BY`` trailer).
  * ``*-session-start``, ``*-pretool``, and ``*-stop`` manage per-session
    baselines under ``.verify/sessions/<sid_hash>.json``, block unauthorized
    ``gh`` ``gate-change`` self-labeling, enforce target-worktree commit gates
    (stamp + ``evidence.md`` + ``Verified-by`` trailer), and guard turn-end
    unverified edits with cross-session/human-edit attribution and a 3-round
    circuit breaker.
  * ``ci-gate-check`` provides the base-branch PR speed bump invoked by
    ``.github/workflows/gate-integrity.yml``.

Stdlib-only Python 3.12+ so hooks execute in milliseconds without third-party
dependencies.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import hashlib
import io
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import tokenize
import tomllib
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Literal

GateMode = Literal["off", "observe", "enforce"]

VERIFY_DIR_REL = Path(".verify")
STAMP_REL = VERIFY_DIR_REL / ".verify-stamp.json"
SESSIONS_DIR_REL = VERIFY_DIR_REL / "sessions"
GATE_LOG_REL = VERIFY_DIR_REL / "gate.log"
EVIDENCE_REL = VERIFY_DIR_REL / "evidence.md"
PROOF_DIR_REL = VERIFY_DIR_REL / "proof"
NEEDS_HUMAN_REL = VERIFY_DIR_REL / "NEEDS-HUMAN.md"
CHECKS_CONFIG_REL = ".harness/verify/checks.json"

ENV_MODE_VAR = "DIKW_VERIFY_GATE_MODE"
DEFAULT_MODE: GateMode = "enforce"
MAX_SESSION_BLOCKS = 2
MAX_STOP_BLOCKS = 3
_ACTIVE_SESSION_MAX_AGE_SECONDS = 7200

# Clients whose file-edit tools are exhaustively covered by PreToolUse hooks.
# Codex is intentionally omitted so an unhooked `apply_patch` still falls back
# to SessionStart baseline `raw_delta`.
_VERIFIED_EDIT_HOOK_CLIENTS = frozenset({"claude", "antigravity"})

LOCKED_GATE_PATTERNS: tuple[str, ...] = (
    "AGENTS.md",
    ".harness/manifest.json",
    ".harness/verify/**",
    ".harness/policies/**",
    ".harness/skills/dikw-core-verify/**",
    ".harness/rules/verification-tools.md",
    ".agents/skills/dikw-core-verify/**",
    ".claude/skills/dikw-core-verify/**",
    ".agents/rules/verification-tools.md",
    ".claude/rules/verification-tools.md",
    ".codex/rules/areas/verification-tools.md",
    ".codex/rules/default.rules",
    ".agents/hooks.json",
    ".claude/settings.json",
    ".codex/hooks.json",
    "scripts/harness-doctor",
    "tools/verify_hook.py",
    "tools/check.py",
    "tests/conftest.py",
    "tests/test_verify_hook.py",
    "tests/test_harness_doctor.py",
    ".github/workflows/**",
    ".pre-commit-config.yaml",
)

_DOCKER_RELEASE_BRANCH_RE = re.compile(r"^chore/docker-version-v[0-9]+\.[0-9]+\.[0-9]+$")
_CHECK_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]*$")
_ALLOW_SKIP_COMMENT_RE = re.compile(r"#\s*verify:\s*allow-skip\s*-\s*(.+?)\s*$", re.IGNORECASE)
_CAT_HEREDOC_RE = re.compile(
    r"^\$\(\s*cat\s+<<-?\s*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\1[ \t]*\r?\n(.*?)\r?\n[ \t]*\2[ \t]*\r?\n?\)$",
    re.DOTALL,
)
_VERIFIED_BY_NONE_RE = re.compile(r"^none\s*-\s*(\S.*)$", re.IGNORECASE)
_EVIDENCE_KEY_RE = re.compile(
    r"^(?:#{1,6}\s+|[-*]\s+)?(?:\*\*)?([A-Z][A-Z0-9-]*)(?:\*\*)?(?:\s*:\s*(.*)|\s*)$"
)
_EVIDENCE_KNOWN_KEYS = frozenset(
    {
        "VERDICT",
        "HEAD-SHA",
        "TREE-FINGERPRINT",
        "TESTS",
        "TRIGGERED",
        "GATE-CHANGE",
        "E2E",
        "NOT-CHECKED",
        "VERIFIED-BY",
    }
)
_TRIGGER_ENTRY_RE = re.compile(
    r"(?<![A-Za-z0-9_-])([a-z0-9][a-z0-9-]*)\s*:\s*(PASS|FAIL|BLOCKED|SKIP(?:PED)?)\b",
    re.IGNORECASE,
)
_TEST_FAILURE_PATTERNS = (
    re.compile(r"\b[1-9]\d*\s+(?:failed|errors?)\b", re.IGNORECASE),
    re.compile(r"\b(?:failed|errors?)\s*[:=]\s*[1-9]\d*\b", re.IGNORECASE),
)
_PROOF_PATH_RE = re.compile(r"(?:\./)?\.verify/proof/[^\s`'\"<>)\],;]+")
_BACKTICK_TOKEN_RE = re.compile(r"`([^`\r\n]+)`")

_SEPARATOR_CHARS = frozenset(";&|\n")
_ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_SKIP_REASON_RE = re.compile(r"\[skip-verify:\s*([^\]\r\n]+?)\s*\]", re.IGNORECASE)
_GIT_FLAGS_WITH_ARG = frozenset(
    {"-C", "-c", "--git-dir", "--work-tree", "--namespace", "--super-prefix", "--config-env"}
)
_COMMIT_SHORT_VALUE_FLAGS = frozenset("mFCct")
_COMMIT_SHORT_OPTIONAL_VALUE_FLAGS = frozenset("Su")
_COMMIT_SHORT_KNOWN_BOOL_FLAGS = frozenset("qvsenzohai" + "p")
_COMMIT_LONG_VALUE_FLAGS = frozenset(
    {
        "--message",
        "--file",
        "--reuse-message",
        "--reedit-message",
        "--fixup",
        "--squash",
        "--template",
        "--author",
        "--date",
        "--cleanup",
        "--trailer",
        "--pathspec-from-file",
    }
)
_COMMIT_LONG_OPTIONAL_VALUE_FLAGS = frozenset({"--gpg-sign", "--untracked-files"})
_COMMIT_LONG_KNOWN_BOOL_FLAGS = frozenset(
    {
        "--quiet",
        "--no-quiet",
        "--verbose",
        "--no-verbose",
        "--reset-author",
        "--no-reset-author",
        "--signoff",
        "--no-signoff",
        "--edit",
        "--no-edit",
        "--status",
        "--no-status",
        "--only",
        "--no-only",
        "--no-verify",
        "--verify",
        "--branch",
        "--no-branch",
        "--ahead-behind",
        "--no-ahead-behind",
        "--amend",
        "--no-amend",
        "--no-post-rewrite",
        "--post-rewrite",
        "--allow-empty",
        "--allow-empty-message",
        "--no-gpg-sign",
        "--no-untracked-files",
        "--pathspec-file-nul",
        "--no-pathspec-file-nul",
    }
)
_ADD_SAFE_LONG_FLAGS = frozenset(
    {"--all", "--update", "--verbose", "--no-dry-run", "--no-ignore-removal"}
)
_ADD_SAFE_SHORT_FLAGS = frozenset("Auv")
_SHELL_EXPANSION_CHARS = frozenset("$`*?[]{}~")
_GIT_LOCAL_ENV_VARS = frozenset(
    {
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_OBJECT_DIRECTORY",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_COMMON_DIR",
        "GIT_PREFIX",
    }
)
_BENIGN_PRE_COMMIT_GIT = frozenset({"add", "stage", "status", "diff", "log", "branch", "rev-parse"})
_BENIGN_PRE_COMMIT_CMDS = frozenset({"cd", "echo", "printf", "pwd", "true"})
_READONLY_SHELL_CMDS = frozenset(
    {
        "pwd",
        "ls",
        "cat",
        "head",
        "tail",
        "wc",
        "grep",
        "rg",
        "which",
        "echo",
        "printf",
        "true",
        "false",
        "cd",
        "test",
        "[",
        "stat",
        "file",
    }
)
_READONLY_GIT_SUBCMDS = frozenset(
    {
        "status",
        "diff",
        "log",
        "show",
        "grep",
        "rev-parse",
        "ls-files",
        "merge-base",
        "cat-file",
        "rev-list",
        "describe",
        "symbolic-ref",
    }
)
_READONLY_VERIFY_HOOK_SUBCMDS = frozenset(
    {"fingerprint", "triggers", "check", "evidence-check", "ci-gate-check"}
)
_UV_RUN_FLAGS_WITH_ARG = frozenset(
    {
        "--directory",
        "-C",
        "--project",
        "--python",
        "-p",
        "--with",
        "--with-editable",
        "--with-requirements",
        "--extra",
        "--group",
        "--only-group",
        "--no-group",
        "--env-file",
        "--config-file",
        "--index-url",
        "--extra-index-url",
        "--cache-dir",
        "--find-links",
    }
)
_FIND_MUTATING_FLAGS = frozenset(
    {"-delete", "-exec", "-execdir", "-ok", "-okdir", "-fprint", "-fprint0", "-fprintf", "-fls"}
)
_RUFF_MUTATING_FLAGS = frozenset({"--fix", "--fix-only", "--unsafe-fixes", "--add-noqa"})
_PYTEST_MUTATING_FLAGS = frozenset({"--junitxml", "--junit-xml"})
_PATCH_FILE_HEADER_RE = re.compile(
    r"^(?:\*\*\*\s+(?:Add|Update|Delete)\s+File:\s+|\*\*\*\s+Move to:\s+)(.+?)\s*$",
    re.MULTILINE,
)
_UNIFIED_DIFF_HEADER_RE = re.compile(r"^\+\+\+\s+(?:b/)?([^\t\r\n]+)", re.MULTILINE)


@dataclass(frozen=True)
class GateDecision:
    allowed: bool
    exit_code: int
    message: str


@dataclass(frozen=True)
class CommitInvocation:
    """Parsed target worktree and flags for a ``git commit`` shell segment."""

    target_dir: Path
    commit_all: bool
    preceded_by_mutator: bool
    preceded_by_full_stage: bool = False
    preceded_by_selective_stage: bool = False
    sub_args: tuple[str, ...] = ()
    heredoc_stdin: str | None = None
    command_cwd: Path | None = None


@dataclass
class SessionState:
    session_id: str
    client: str = "unknown"
    has_baseline: bool = False
    baseline_head_sha: str = ""
    baseline_digests: dict[str, str] = field(default_factory=dict)
    baseline_created_at: str = ""
    touched_paths: list[str] = field(default_factory=list)
    ran_shell_mutator: bool = False
    commit_blocks: int = 0
    stop_blocks: int = 0
    updated_at: str = ""


@dataclass(frozen=True)
class CheckSpec:
    id: str
    when: tuple[str, ...]
    check: str
    why: str


@dataclass(frozen=True)
class TriggeredCheck:
    id: str
    check: str
    why: str
    matched_paths: tuple[str, ...]


@dataclass(frozen=True)
class SkipFinding:
    path: str
    line: int
    kind: str
    allow_reason: str | None = None


@dataclass(frozen=True)
class TriggerReport:
    head_sha: str
    tree_fingerprint: str
    fp12: str
    proof_dir: str
    base_sha: str
    changed_paths: tuple[str, ...]
    triggered_checks: tuple[TriggeredCheck, ...]
    gate_touched_paths: tuple[str, ...]
    test_violations: tuple[SkipFinding, ...]
    new_allow_skips: tuple[SkipFinding, ...]
    bootstrap_fallback: bool
    warnings: tuple[str, ...]


# ---- basic helpers & atomic persistence ----------------------------------


def _utc_now_iso() -> str:
    return datetime.now(tz=UTC).isoformat()


def _parse_iso_timestamp(raw: str) -> datetime | None:
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt


def _is_internal_path(rel: str) -> bool:
    norm = rel.replace("\\", "/")
    while norm.startswith("./"):
        norm = norm[2:]
    if norm == ".verify" or norm.startswith(".verify/"):
        return True
    if norm == ".claude/delivery" or norm.startswith(".claude/delivery/"):
        return True
    if norm.startswith(".claude/.verify-"):
        return True
    return norm == ".claude/verify-gate-observe.jsonl"


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_name = fh.name
            fh.write(text)
            fh.flush()
        os.replace(tmp_name, path)
        tmp_name = None
    finally:
        if tmp_name is not None:
            with contextlib.suppress(OSError):
                os.unlink(tmp_name)


def resolve_mode(raw: str | None = None) -> GateMode:
    val = (raw if raw is not None else os.environ.get(ENV_MODE_VAR, DEFAULT_MODE)).strip().lower()
    if val in ("off", "observe", "enforce"):
        return val  # type: ignore[return-value]
    return DEFAULT_MODE


def extract_skip_reason(command: str) -> str | None:
    """Return the non-empty explanation inside ``[skip-verify: <reason>]``, or None."""
    match = _SKIP_REASON_RE.search(command)
    if match is None:
        return None
    reason = match.group(1).strip()
    return reason or None


def _is_literal_pathspec(tok: str) -> bool:
    """True when ``tok`` is a non-empty literal path that shell expansion cannot erase."""
    return bool(tok) and not any(ch in _SHELL_EXPANSION_CHARS for ch in tok)


# ---- glob matching (same semantics as scripts/harness-doctor) ------------


def _expand_glob(pattern: str) -> list[str]:
    group = re.search(r"\{([^{}]+)\}", pattern)
    if group:
        out: list[str] = []
        for option in group[1].split(","):
            out.extend(_expand_glob(pattern[: group.start()] + option + pattern[group.end() :]))
        return out
    if (
        not pattern
        or any(s in ("", ".", "..") for s in pattern.split("/"))
        or any(s in pattern for s in ("{", "}", ",", "\\", ":", "[", "]"))
    ):
        raise ValueError(f"unsupported glob pattern: {pattern}")
    return [pattern]


def _matches_glob(path: str, pattern: str) -> bool:
    for expanded in _expand_glob(pattern):
        tokens = re.split(r"(\*\*/|\*\*|\*|\?)", expanded)
        wildcards = {"**/": "(?:[^/]+/)*", "**": ".*", "*": "[^/]*", "?": "[^/]"}
        if re.fullmatch("".join(wildcards.get(t, re.escape(t)) for t in tokens), path) is not None:
            return True
    return False


# ---- shell parsing & PowerShell pre-shlex preprocessing ------------------


def _unescape_powershell_double_quoted_newlines(command: str) -> str:
    """Pre-process PowerShell `` `r`n `` / `` `n `` inside double quotes before shlex.

    ``shlex`` with ``escape="`"`` turns `` `n `` into literal ``n``; this state
    machine converts unescaped `` `r`n `` / `` `n `` inside ``"..."`` into real
    newlines while preserving doubled backticks (`` ``n ``) and keeping
    single-quoted strings (``'...'``) verbatim.
    """
    out: list[str] = []
    in_single = False
    in_double = False
    i = 0
    n = len(command)
    while i < n:
        ch = command[i]
        if in_single:
            if command.startswith("''", i):
                out.append("''")
                i += 2
                continue
            out.append(ch)
            if ch == "'":
                in_single = False
            i += 1
            continue
        if in_double:
            if command.startswith("``", i):
                out.append("``")
                i += 2
                continue
            if command.startswith("`r`n", i):
                out.append("\n")
                i += 4
                continue
            if command.startswith("`n", i):
                out.append("\n")
                i += 2
                continue
            if command.startswith("`r", i):
                out.append("\r")
                i += 2
                continue
            if ch == "`" and i + 1 < n:
                out.append(command[i : i + 2])
                i += 2
                continue
            out.append(ch)
            if ch == '"':
                in_double = False
            i += 1
            continue
        if ch == "`" and i + 1 < n:
            out.append(command[i : i + 2])
            i += 2
            continue
        if ch == "'":
            in_single = True
            out.append(ch)
            i += 1
            continue
        if ch == '"':
            in_double = True
            out.append(ch)
            i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _extract_inline_heredocs(command: str, escape: str = "\\") -> tuple[str, list[str]]:
    """Strip unquoted top-level heredoc bodies so ``shlex`` sees clean commands.

    Returns ``(rewritten_command, bodies)`` where each unquoted ``<<TAG`` or
    ``<<-TAG`` gets replaced by ``<< __HEREDOC_i__`` and its body is stored at
    ``bodies[i]``. Quoted heredocs (such as ``"$(cat <<'EOF'...EOF)"``) are
    left untouched inside their quotes.
    """
    if "<<" not in command or "\n" not in command:
        return command, []

    lines = command.splitlines(keepends=True)
    out_lines: list[str] = []
    bodies: list[str] = []
    in_single = False
    in_double = False
    idx = 0
    total = len(lines)

    while idx < total:
        line = lines[idx]
        pending: list[tuple[str, bool]] = []
        rewritten: list[str] = []
        i = 0
        n = len(line)
        escaped = False

        while i < n:
            ch = line[i]
            if escaped:
                rewritten.append(ch)
                escaped = False
                i += 1
                continue
            if in_single:
                if escape == "`" and line.startswith("''", i):
                    rewritten.append("''")
                    i += 2
                    continue
                rewritten.append(ch)
                if ch == "'":
                    in_single = False
                i += 1
                continue
            if in_double:
                rewritten.append(ch)
                if ch == escape:
                    escaped = True
                elif ch == '"':
                    in_double = False
                i += 1
                continue
            if ch == escape:
                rewritten.append(ch)
                escaped = True
                i += 1
                continue
            if ch == "'":
                in_single = True
                rewritten.append(ch)
                i += 1
                continue
            if ch == '"':
                in_double = True
                rewritten.append(ch)
                i += 1
                continue
            if ch == "#" and (i == 0 or line[i - 1] in " \t\r\n;&|"):
                rewritten.append(line[i:])
                break
            if line.startswith("<<", i) and not line.startswith("<<<", i):
                m = re.match(
                    r"<<(-?)[ \t]*(?:'([^'\r\n]+)'|\"([^\"\r\n]+)\"|([A-Za-z_][A-Za-z0-9_-]*))",
                    line[i:],
                )
                if m:
                    strip_tabs = m.group(1) == "-"
                    delim = m.group(2) or m.group(3) or m.group(4) or ""
                    body_idx = len(bodies) + len(pending)
                    pending.append((delim, strip_tabs))
                    rewritten.append(f"<< __HEREDOC_{body_idx}__")
                    i += m.end()
                    continue
            rewritten.append(ch)
            i += 1

        out_lines.append("".join(rewritten))
        idx += 1

        for delim, strip_tabs in pending:
            body_chunks: list[str] = []
            found = False
            while idx < total:
                raw_line = lines[idx]
                idx += 1
                stripped_nl = raw_line.rstrip("\r\n")
                candidate = stripped_nl.lstrip("\t") if strip_tabs else stripped_nl
                if candidate == delim:
                    found = True
                    break
                body_chunks.append(raw_line.lstrip("\t") if strip_tabs else raw_line)
            if not found:
                return command, []
            bodies.append("".join(body_chunks))

    return "".join(out_lines), bodies


def _strip_shell_comments(command: str, escape: str = "\\") -> str:
    """Strip unquoted ``# ...`` shell comments while preserving newlines."""
    out: list[str] = []
    in_single = False
    in_double = False
    escaped = False
    at_word_start = True
    i = 0
    n = len(command)
    while i < n:
        ch = command[i]
        if escaped:
            out.append(ch)
            escaped = False
            i += 1
            continue
        if in_single:
            if escape == "`" and command.startswith("''", i):
                out.extend(("'", escape, "'", "'"))
                i += 2
                continue
            out.append(ch)
            if ch == "'":
                in_single = False
            i += 1
            continue
        if (
            at_word_start
            and escape == "`"
            and ch == escape
            and command.startswith(("\r\n", "\n"), i + 1)
        ):
            i += 3 if command[i + 1] == "\r" else 2
            continue
        if in_double:
            out.append(ch)
            if ch == escape:
                escaped = True
            elif ch == '"':
                in_double = False
            i += 1
            continue
        if ch == escape:
            at_word_start = False
            out.append(ch)
            escaped = True
            i += 1
            continue
        if ch == "'":
            at_word_start = False
            in_single = True
            out.append(ch)
            i += 1
            continue
        if ch == '"':
            at_word_start = False
            in_double = True
            out.append(ch)
            i += 1
            continue
        if ch == "#" and (i == 0 or command[i - 1] in " \t\r\n;&|"):
            while i < n and command[i] != "\n":
                i += 1
            continue
        out.append(ch)
        at_word_start = ch in " \t\r\n;&|<>"
        i += 1
    return "".join(out)


def _is_separator(tok: str) -> bool:
    return bool(tok) and all(ch in _SEPARATOR_CHARS for ch in tok)


def _split_shell_segments_with_ops_and_heredocs(
    command: str, *, windows_shell: bool = False
) -> tuple[list[tuple[str | None, list[str]]] | None, list[str]]:
    escape = "`" if windows_shell else "\\"
    prepared = (
        _unescape_powershell_double_quoted_newlines(command) if windows_shell else command
    )
    prepared, heredoc_bodies = _extract_inline_heredocs(prepared, escape=escape)
    cleaned = _strip_shell_comments(prepared, escape)
    try:
        lexer = shlex.shlex(cleaned, posix=True, punctuation_chars=";&|<>\n")
        lexer.commenters = ""
        lexer.escape = escape
        lexer.whitespace = " \t\r"
        lexer.whitespace_split = True
        tokens = list(lexer)
    except ValueError:
        return None, heredoc_bodies

    segments: list[tuple[str | None, list[str]]] = []
    current: list[str] = []
    pending_op: str | None = None
    for tok in tokens:
        if _is_separator(tok):
            norm_op = tok.replace("\n", "") or "\n"
            if current:
                segments.append((pending_op, current))
                current = []
                pending_op = norm_op
            elif pending_op is None or norm_op != "\n":
                pending_op = norm_op
        else:
            current.append(tok)
    if current:
        segments.append((pending_op, current))
    return segments, heredoc_bodies


def _split_shell_segments_with_ops(
    command: str, *, windows_shell: bool = False
) -> list[tuple[str | None, list[str]]] | None:
    """Split ``command`` into ``(preceding_separator, tokens)`` pairs."""
    segments, _ = _split_shell_segments_with_ops_and_heredocs(
        command, windows_shell=windows_shell
    )
    return segments


def _split_shell_segments(command: str) -> list[list[str]] | None:
    paired = _split_shell_segments_with_ops(command)
    if paired is None:
        return None
    return [seg for _, seg in paired]


def _segment_has_output_redirection(tokens: list[str]) -> bool:
    """True if any unquoted shell token performs output redirection."""
    return any(tok.startswith(">") or tok in ("&>", "&>>") for tok in tokens)


def _segment_has_input_redirection(tokens: list[str]) -> bool:
    """True if any unquoted shell token performs input redirection."""
    return any(tok.startswith("<") for tok in tokens)


def _extract_segment_heredoc(
    tokens: list[str], heredoc_bodies: list[str]
) -> tuple[list[str], str | None]:
    """Strip ``<< __HEREDOC_i__`` tokens from ``tokens`` and return the body."""
    if not heredoc_bodies:
        return tokens, None
    cleaned: list[str] = []
    found_body: str | None = None
    idx = 0
    while idx < len(tokens):
        if (
            tokens[idx] == "<<"
            and idx + 1 < len(tokens)
            and tokens[idx + 1].startswith("__HEREDOC_")
            and tokens[idx + 1].endswith("__")
        ):
            raw_idx = tokens[idx + 1][len("__HEREDOC_") : -2]
            if raw_idx.isdigit():
                body_pos = int(raw_idx)
                if 0 <= body_pos < len(heredoc_bodies):
                    found_body = heredoc_bodies[body_pos]
                    idx += 2
                    continue
        cleaned.append(tokens[idx])
        idx += 1
    return cleaned, found_body


def _git_add_may_force_stage_ignored(args: list[str]) -> bool:
    for tok in args:
        if tok == "--":
            break
        if tok.startswith("--"):
            if tok != "--" and "--force".startswith(tok) and len(tok) >= 3:
                return True
            continue
        if tok.startswith("-") and len(tok) > 1 and "f" in tok[1:]:
            return True
    return False


def _git_add_stages_all_tracked(args: list[str], target_dir: Path | None = None) -> bool:
    has_all_flag = False
    positional: list[str] = []
    after_dd = False
    for tok in args:
        if after_dd:
            positional.append(tok)
            continue
        if tok == "--":
            after_dd = True
            continue
        if tok.startswith("--"):
            if tok not in _ADD_SAFE_LONG_FLAGS:
                return False
            if tok in ("--all", "--update"):
                has_all_flag = True
            continue
        if tok.startswith("-") and len(tok) > 1:
            flags = tok[1:]
            if any(ch not in _ADD_SAFE_SHORT_FLAGS for ch in flags):
                return False
            if any(ch in "Au" for ch in flags):
                has_all_flag = True
            continue
        positional.append(tok)

    if has_all_flag and not positional:
        return True
    if positional and all(p in (".", "./") for p in positional) and target_dir is not None:
        repo_root = _try_resolve_repo_root(target_dir)
        return repo_root is not None and target_dir.resolve() == repo_root
    return False


def _strip_env_prefix(tokens: list[str]) -> tuple[list[str], bool]:
    idx = 0
    uses_custom_git_env = False
    while idx < len(tokens) and (
        _ENV_ASSIGN_RE.match(tokens[idx]) or tokens[idx] in {"env", "command"}
    ):
        if _ENV_ASSIGN_RE.match(tokens[idx]):
            var_name = tokens[idx].split("=", 1)[0]
            if var_name in _GIT_LOCAL_ENV_VARS:
                uses_custom_git_env = True
        idx += 1
    return tokens[idx:], uses_custom_git_env


def _segment_command_name(tokens: list[str], *, windows_names: bool = False) -> str | None:
    rest, _ = _strip_env_prefix(tokens)
    if not rest:
        return None
    if windows_names:
        return PureWindowsPath(rest[0]).name.casefold()
    return Path(rest[0]).name


def _parse_git_segment(
    tokens: list[str], base_dir: Path, *, windows_names: bool = False
) -> tuple[str | None, Path, list[str], bool]:
    """Return ``(subcommand, effective_dir, subcommand_args, uses_custom_git_env)``."""
    rest, uses_custom_git_env = _strip_env_prefix(tokens)
    if not rest:
        return None, base_dir, [], uses_custom_git_env
    executable = rest[0]
    is_git = (
        PureWindowsPath(executable).name.casefold() in {"git", "git.exe"}
        if windows_names
        else Path(executable).name == "git"
    )
    if not is_git:
        return None, base_dir, [], uses_custom_git_env

    idx = 1
    effective_dir = base_dir
    work_tree: Path | None = None
    while idx < len(rest):
        tok = rest[idx]
        if tok == "-C" and idx + 1 < len(rest):
            arg = Path(rest[idx + 1])
            effective_dir = arg if arg.is_absolute() else (effective_dir / arg)
            idx += 2
            continue
        if tok.startswith("-C") and len(tok) > 2:
            arg = Path(tok[2:])
            effective_dir = arg if arg.is_absolute() else (effective_dir / arg)
            idx += 1
            continue
        if tok == "--work-tree" and idx + 1 < len(rest):
            arg = Path(rest[idx + 1])
            work_tree = arg if arg.is_absolute() else (effective_dir / arg)
            uses_custom_git_env = True
            idx += 2
            continue
        if tok.startswith("--work-tree="):
            arg = Path(tok.split("=", 1)[1])
            work_tree = arg if arg.is_absolute() else (effective_dir / arg)
            uses_custom_git_env = True
            idx += 1
            continue
        if tok == "--git-dir" and idx + 1 < len(rest):
            uses_custom_git_env = True
            idx += 2
            continue
        if tok.startswith("--git-dir="):
            uses_custom_git_env = True
            idx += 1
            continue
        if tok in _GIT_FLAGS_WITH_ARG:
            idx += 2
            continue
        if tok.startswith("-"):
            idx += 1
            continue
        return tok, (work_tree or effective_dir), rest[idx + 1 :], uses_custom_git_env
    return None, (work_tree or effective_dir), [], uses_custom_git_env


def _git_effective_cwd(
    tokens: list[str], base_dir: Path, *, windows_names: bool = False
) -> Path:
    """Return Git's effective directory after applying global ``-C`` options."""
    rest, _ = _strip_env_prefix(tokens)
    if not rest:
        return base_dir
    executable = rest[0]
    is_git = (
        PureWindowsPath(executable).name.casefold() in {"git", "git.exe"}
        if windows_names
        else Path(executable).name == "git"
    )
    if not is_git:
        return base_dir

    idx = 1
    effective_dir = base_dir
    while idx < len(rest):
        tok = rest[idx]
        if tok == "-C" and idx + 1 < len(rest):
            arg = Path(rest[idx + 1])
            effective_dir = arg if arg.is_absolute() else (effective_dir / arg)
            idx += 2
            continue
        if tok.startswith("-C") and len(tok) > 2:
            arg = Path(tok[2:])
            effective_dir = arg if arg.is_absolute() else (effective_dir / arg)
            idx += 1
            continue
        if tok in _GIT_FLAGS_WITH_ARG:
            idx += 2
            continue
        if tok.startswith("-"):
            idx += 1
            continue
        return effective_dir
    return effective_dir


@dataclass(frozen=True)
class _ParsedCommitArgs:
    read_only: bool
    commits_worktree: bool


def _parse_commit_args(
    args: list[str], *, has_shell_redirection: bool = False
) -> _ParsedCommitArgs:
    dry_run = False
    status_format: str | None = None
    use_null = False
    is_help = False
    has_all = False
    has_include = False
    has_patch = False
    has_interactive = False
    has_pathspec = False
    has_unknown_flag = False

    idx = 0
    n = len(args)
    while idx < n:
        tok = args[idx]
        if tok == "--":
            if any(_is_literal_pathspec(p) for p in args[idx + 1 :]):
                has_pathspec = True
            break
        if tok == "--help":
            is_help = True
            idx += 1
            continue
        if tok == "--dry-run":
            dry_run = True
            idx += 1
            continue
        if tok == "--no-dry-run":
            dry_run = False
            idx += 1
            continue
        if tok == "--short":
            status_format = "short"
            idx += 1
            continue
        if tok == "--porcelain" or tok.startswith("--porcelain="):
            status_format = "porcelain"
            idx += 1
            continue
        if tok == "--long":
            status_format = "long"
            idx += 1
            continue
        if tok in ("--no-short", "--no-porcelain", "--no-long"):
            status_format = None
            idx += 1
            continue
        if tok == "--null":
            use_null = True
            idx += 1
            continue
        if tok == "--no-null":
            use_null = False
            idx += 1
            continue
        if tok == "--all":
            has_all = True
            idx += 1
            continue
        if tok == "--no-all":
            has_all = False
            idx += 1
            continue
        if tok == "--include":
            has_include = True
            idx += 1
            continue
        if tok == "--no-include":
            has_include = False
            idx += 1
            continue
        if tok == "--patch":
            has_patch = True
            idx += 1
            continue
        if tok == "--no-patch":
            has_patch = False
            idx += 1
            continue
        if tok == "--interactive":
            has_interactive = True
            idx += 1
            continue
        if tok == "--no-interactive":
            has_interactive = False
            idx += 1
            continue
        if tok.startswith("--"):
            if tok in _COMMIT_LONG_VALUE_FLAGS:
                idx += 2
                continue
            flag_name, has_eq, _ = tok.partition("=")
            if has_eq and (
                flag_name in _COMMIT_LONG_VALUE_FLAGS
                or flag_name in _COMMIT_LONG_OPTIONAL_VALUE_FLAGS
            ):
                idx += 1
                continue
            if not has_eq and (
                tok in _COMMIT_LONG_KNOWN_BOOL_FLAGS or tok in _COMMIT_LONG_OPTIONAL_VALUE_FLAGS
            ):
                idx += 1
                continue
            has_unknown_flag = True
            idx += 1
            continue
        if tok.startswith("-") and len(tok) > 1:
            flags = tok[1:]
            consumed_next = False
            for pos, ch in enumerate(flags):
                if ch == "h":
                    is_help = True
                elif ch == "z":
                    use_null = True
                elif ch == "a":
                    has_all = True
                elif ch == "i":
                    has_include = True
                elif ch == "p":
                    has_patch = True
                elif ch in _COMMIT_SHORT_VALUE_FLAGS:
                    if pos == len(flags) - 1:
                        consumed_next = True
                    break
                elif ch in _COMMIT_SHORT_OPTIONAL_VALUE_FLAGS:
                    break
                elif ch not in _COMMIT_SHORT_KNOWN_BOOL_FLAGS:
                    has_unknown_flag = True
            idx += 2 if consumed_next else 1
            continue
        if _is_literal_pathspec(tok):
            has_pathspec = True
        elif "$" in tok or "`" in tok:
            has_unknown_flag = True
        idx += 1

    is_preview = (dry_run or status_format is not None or use_null) and not has_unknown_flag
    confirmed_pathspec = has_pathspec and not has_shell_redirection
    commits_worktree = (
        (not has_unknown_flag)
        and (not has_patch)
        and (not has_interactive)
        and (has_all or (confirmed_pathspec and not has_include))
    )
    return _ParsedCommitArgs(read_only=(is_help or is_preview), commits_worktree=commits_worktree)


def _commit_has_all_flag(args: list[str]) -> bool:
    """Return True iff ``git commit`` commits working-tree bytes directly."""
    return _parse_commit_args(args).commits_worktree


def find_commit_invocations(
    command: str, base_dir: Path, *, windows_shell: bool = False
) -> list[CommitInvocation]:
    """Return all mutating ``git commit`` invocations in ``command`` with target dirs."""
    windows_names = windows_shell or os.name == "nt"
    if "git" not in (command.casefold() if windows_names else command) or "commit" not in command:
        return []
    paired_segments, heredoc_bodies = _split_shell_segments_with_ops_and_heredocs(
        command, windows_shell=windows_shell
    )
    if paired_segments is None:
        program = (
            r"""(?:^|[;&|\n]|[/\\])\s*["']?(?i:git(?:\.exe)?)["']?"""
            if windows_names
            else r"(?:^|[;&|\n]\s*)git"
        )
        if re.search(program + r"(?:\s+\S+)*\s+commit\b", command):
            return [
                CommitInvocation(
                    target_dir=base_dir,
                    commit_all=False,
                    preceded_by_mutator=False,
                    command_cwd=base_dir,
                )
            ]
        return []

    invocations: list[CommitInvocation] = []
    cwd = base_dir
    saw_mutator = False
    full_staged_dirs: set[Path] = set()
    selective_staged_dirs: set[Path] = set()
    for preceding_op, raw_seg in paired_segments:
        if preceding_op != "&&":
            full_staged_dirs.clear()
        seg, heredoc_stdin = _extract_segment_heredoc(raw_seg, heredoc_bodies)
        if _segment_has_output_redirection(seg):
            saw_mutator = True
            continue
        has_input_redir = _segment_has_input_redirection(seg)
        cmd_name = _segment_command_name(seg)
        if cmd_name == "cd" and len(seg) >= 2:
            target = Path(seg[1])
            cwd = target if target.is_absolute() else (cwd / target)
            continue
        subcmd, target_dir, sub_args, uses_custom_git_env = _parse_git_segment(
            seg, cwd, windows_names=windows_names
        )
        resolved_target = target_dir.resolve() if target_dir.is_absolute() else target_dir
        git_cwd = _git_effective_cwd(seg, cwd, windows_names=windows_names)
        resolved_git_cwd = git_cwd.resolve() if git_cwd.is_absolute() else git_cwd
        if subcmd == "commit":
            parsed = _parse_commit_args(sub_args, has_shell_redirection=has_input_redir)
            if parsed.read_only:
                continue
            invocations.append(
                CommitInvocation(
                    target_dir=resolved_target,
                    commit_all=parsed.commits_worktree,
                    preceded_by_mutator=saw_mutator,
                    preceded_by_full_stage=(
                        not uses_custom_git_env and resolved_target in full_staged_dirs
                    ),
                    preceded_by_selective_stage=resolved_target in selective_staged_dirs,
                    sub_args=tuple(sub_args),
                    heredoc_stdin=heredoc_stdin,
                    command_cwd=resolved_git_cwd,
                )
            )
            continue
        if subcmd in ("add", "stage"):
            if _git_add_may_force_stage_ignored(sub_args):
                full_staged_dirs.discard(resolved_target)
                saw_mutator = True
                continue
            if (
                not uses_custom_git_env
                and not has_input_redir
                and preceding_op not in ("||", "|")
                and _git_add_stages_all_tracked(sub_args, resolved_target)
            ):
                full_staged_dirs.add(resolved_target)
            else:
                full_staged_dirs.discard(resolved_target)
                selective_staged_dirs.add(resolved_target)
            continue
        if subcmd in _BENIGN_PRE_COMMIT_GIT or cmd_name in _BENIGN_PRE_COMMIT_CMDS:
            continue
        saw_mutator = True
    return invocations


def is_git_commit_command(command: str) -> bool:
    """Return True iff any top-level shell segment invokes ``git commit``."""
    return bool(find_commit_invocations(command, Path(".")))


def _label_list_contains_gate_change(raw_value: str) -> bool:
    return any(part.strip().casefold() == "gate-change" for part in raw_value.split(","))


def find_gate_change_label_attempt(command: str, *, windows_shell: bool = False) -> str | None:
    """Detect ``gh`` commands attempting to apply the ``gate-change`` PR/issue label."""
    if "gate-change" not in command.casefold() or "gh" not in command.casefold():
        return None
    windows_names = windows_shell or os.name == "nt"
    paired = _split_shell_segments_with_ops(command, windows_shell=windows_shell)
    if paired is None:
        if re.search(
            r"\bgh(?:\.exe)?\b.*\b(?:pr|issue|api)\b.*gate-change",
            command,
            re.IGNORECASE | re.DOTALL,
        ):
            return "gh command attempting to apply `gate-change` label"
        return None

    for _, seg in paired:
        rest, _ = _strip_env_prefix(seg)
        if not rest:
            continue
        exe = (
            PureWindowsPath(rest[0]).name.casefold()
            if windows_names
            else Path(rest[0]).name.casefold()
        )
        if exe not in {"gh", "gh.exe"}:
            continue
        args = rest[1:]
        if not args:
            continue
        sub = args[0].casefold()
        if sub in {"pr", "issue"} and len(args) >= 2 and args[1].casefold() in {"edit", "create"}:
            idx = 2
            while idx < len(args):
                tok = args[idx]
                if tok in {"--add-label", "--label", "-l"} and idx + 1 < len(args):
                    if _label_list_contains_gate_change(args[idx + 1]):
                        return f"`gh {args[0]} {args[1]}` may not attach `gate-change` label"
                    idx += 2
                    continue
                for prefix in ("--add-label=", "--label="):
                    if tok.startswith(prefix) and _label_list_contains_gate_change(
                        tok[len(prefix) :]
                    ):
                        return f"`gh {args[0]} {args[1]}` may not attach `gate-change` label"
                if (
                    tok.startswith("-l")
                    and len(tok) > 2
                    and _label_list_contains_gate_change(tok[2:])
                ):
                    return f"`gh {args[0]} {args[1]}` may not attach `gate-change` label"
                idx += 1
        elif sub == "api":
            joined = " ".join(args[1:]).casefold()
            if "gate-change" in joined and ("label" in joined or any(
                flag in args[1:] for flag in ("-f", "-F", "--field", "--raw-field", "--input")
            )):
                return "`gh api` may not attach `gate-change` label"
    return None


def _is_readonly_pytest_args(args: list[str]) -> bool:
    return not any(
        tok in _PYTEST_MUTATING_FLAGS or tok.startswith(("--junitxml=", "--junit-xml="))
        for tok in args
    )


def _is_readonly_shell_segment(tokens: list[str], *, windows_names: bool = False) -> bool:
    """Strict allowlist of non-mutating shell commands for Stop attribution."""
    if not tokens or _segment_has_output_redirection(tokens):
        return False
    rest, _ = _strip_env_prefix(tokens)
    if not rest:
        return True

    def _exe_name(tok: str) -> str:
        return PureWindowsPath(tok).name.casefold() if windows_names else Path(tok).name

    # Unwrap `uv run [flags...] <cmd ...>`.
    if _exe_name(rest[0]) in {"uv", "uv.exe"} and len(rest) >= 2 and rest[1] == "run":
        idx = 2
        while idx < len(rest):
            tok = rest[idx]
            if tok == "--":
                idx += 1
                break
            if tok in _UV_RUN_FLAGS_WITH_ARG:
                idx += 2
                continue
            if any(tok.startswith(f"{flag}=") for flag in _UV_RUN_FLAGS_WITH_ARG):
                idx += 1
                continue
            if tok.startswith("-"):
                idx += 1
                continue
            break
        rest = rest[idx:]
        if not rest:
            return False

    cmd = _exe_name(rest[0])
    args = rest[1:]

    if cmd in _READONLY_SHELL_CMDS:
        return True
    if cmd == "find":
        return not any(tok in _FIND_MUTATING_FLAGS for tok in args)
    if cmd in {"git", "git.exe"}:
        subcmd, _, sub_args, _ = _parse_git_segment(rest, Path("."), windows_names=windows_names)
        if subcmd in _READONLY_GIT_SUBCMDS:
            return not any(
                tok in {"-o", "--output"} or tok.startswith("--output=") for tok in sub_args
            )
        return False
    if cmd in {"mypy", "mypy.exe"}:
        return True
    if cmd in {"pytest", "pytest.exe"}:
        return _is_readonly_pytest_args(args)
    if cmd in {"ruff", "ruff.exe"}:
        if not args or args[0] != "check":
            return False
        return not any(
            tok in _RUFF_MUTATING_FLAGS or tok.startswith("--output-file") for tok in args[1:]
        )
    if cmd in {"python", "python3", "python.exe", "python3.exe"}:
        if len(args) >= 2 and args[0] == "-m":
            mod = args[1]
            if mod == "mypy":
                return True
            if mod == "pytest":
                return _is_readonly_pytest_args(args[2:])
            if mod == "ruff":
                return (
                    len(args) >= 3
                    and args[2] == "check"
                    and not any(tok in _RUFF_MUTATING_FLAGS for tok in args[3:])
                )
            return False
        if not args or args[0].startswith("-"):
            return False
        script_norm = args[0].replace("\\", "/")
        script_args = args[1:]
        if script_norm.endswith("scripts/harness-doctor") or script_norm == "harness-doctor":
            return bool(script_args) and script_args[0] in {"check", "rules"}
        if script_norm.endswith("tools/check_doc_refs.py") or script_norm.endswith(
            "tools/check.py"
        ):
            return True
        if script_norm.endswith("tools/verify_hook.py"):
            sub = _extract_verify_hook_subcommand(script_args)
            return sub in _READONLY_VERIFY_HOOK_SUBCMDS
        return False
    return False


def _extract_verify_hook_subcommand(args: list[str]) -> str | None:
    idx = 0
    while idx < len(args):
        tok = args[idx]
        if tok in {"--repo-root", "--mode"}:
            idx += 2
            continue
        if tok.startswith(("--repo-root=", "--mode=")):
            idx += 1
            continue
        if tok.startswith("-"):
            idx += 1
            continue
        return tok
    return None


# ---- git helpers & repo-family resolution --------------------------------


def _clean_git_env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if k not in _GIT_LOCAL_ENV_VARS}


def _git(repo_root: Path, args: list[str]) -> bytes:
    return subprocess.run(
        ["git", *args],
        cwd=repo_root,
        env=_clean_git_env(),
        check=True,
        capture_output=True,
    ).stdout


def _try_resolve_repo_root(target_dir: Path) -> Path | None:
    if not target_dir.is_dir():
        return None
    try:
        top = _git(target_dir, ["rev-parse", "--show-toplevel"]).decode("utf-8").strip()
        return Path(top).resolve() if top else None
    except subprocess.CalledProcessError:
        return None


def _git_common_dir(repo_root: Path) -> Path | None:
    try:
        raw = _git(repo_root, ["rev-parse", "--path-format=absolute", "--git-common-dir"])
        out = raw.decode("utf-8").strip()
        if out:
            return Path(out).resolve()
    except subprocess.CalledProcessError:
        pass
    try:
        raw = _git(repo_root, ["rev-parse", "--git-common-dir"])
        out = raw.decode("utf-8").strip()
        if out:
            p = Path(out)
            return (p if p.is_absolute() else repo_root / p).resolve()
    except subprocess.CalledProcessError:
        return None
    return None


def _same_repo_family(dir_a: Path, dir_b: Path) -> Path | None:
    """Return ``dir_a``'s resolved worktree root iff it shares git-common-dir with ``dir_b``."""
    cand_a = _try_resolve_repo_root(dir_a)
    cand_b = _try_resolve_repo_root(dir_b)
    if cand_a is None or cand_b is None:
        return None
    common_a = _git_common_dir(cand_a)
    common_b = _git_common_dir(cand_b)
    if common_a is not None and common_a == common_b:
        return cand_a
    return None


def _nearest_existing_dir(path: Path) -> Path | None:
    cur = path
    while True:
        if cur.is_dir():
            return cur
        if cur.parent == cur:
            return None
        cur = cur.parent


def _resolve_hook_target_root(repo_root: Path, payload: dict[str, Any]) -> Path | None:
    raw_cwd = payload.get("cwd")
    if isinstance(raw_cwd, str) and raw_cwd.strip():
        return _same_repo_family(Path(raw_cwd), repo_root)
    return _try_resolve_repo_root(repo_root)


def _git_head_sha(repo_root: Path) -> str:
    try:
        return _git(repo_root, ["rev-parse", "HEAD"]).decode("utf-8").strip()
    except subprocess.CalledProcessError:
        return "UNBORN"


def _git_name_set(repo_root: Path, args: list[str], *, strict: bool = False) -> set[str]:
    try:
        raw = _git(repo_root, args)
    except subprocess.CalledProcessError:
        if strict:
            raise
        return set()
    out: set[str] = set()
    for entry in raw.split(b"\x00"):
        if entry:
            rel = entry.decode("utf-8", errors="surrogateescape")
            if not _is_internal_path(rel):
                out.add(rel)
    return out


def _git_object_exists(repo_root: Path, spec: str) -> bool:
    proc = subprocess.run(
        ["git", "cat-file", "-e", spec],
        cwd=repo_root,
        env=_clean_git_env(),
        check=False,
        capture_output=True,
    )
    return proc.returncode == 0


def _git_show_text(repo_root: Path, spec: str) -> str | None:
    if not _git_object_exists(repo_root, spec):
        return None
    try:
        return _git(repo_root, ["show", spec]).decode("utf-8", errors="replace")
    except subprocess.CalledProcessError:
        return None


# ---- base SHA & changed paths --------------------------------------------


def resolve_base_sha(repo_root: Path, explicit_base: str | None = None) -> str:
    """Resolve comparison base SHA: ``--base`` > ``origin/main`` > ``main`` > ``HEAD``."""
    head = _git_head_sha(repo_root)
    if head == "UNBORN":
        return "UNBORN"

    if explicit_base:
        try:
            return _git(repo_root, ["merge-base", "HEAD", explicit_base]).decode("utf-8").strip()
        except subprocess.CalledProcessError:
            pass
        try:
            return (
                _git(repo_root, ["rev-parse", "--verify", f"{explicit_base}^{{commit}}"])
                .decode("utf-8")
                .strip()
            )
        except subprocess.CalledProcessError as exc:
            raise ValueError(f"could not resolve --base ref {explicit_base!r}") from exc

    if _git_object_exists(repo_root, "origin/main^{commit}"):
        try:
            return _git(repo_root, ["merge-base", "HEAD", "origin/main"]).decode("utf-8").strip()
        except subprocess.CalledProcessError:
            pass

    if _git_object_exists(repo_root, "main^{commit}"):
        try:
            main_sha = _git(repo_root, ["rev-parse", "main"]).decode("utf-8").strip()
            if main_sha != head:
                return _git(repo_root, ["merge-base", "HEAD", "main"]).decode("utf-8").strip()
        except subprocess.CalledProcessError:
            pass

    return head


def collect_changed_paths(repo_root: Path, base_sha: str) -> list[str]:
    """Collect all paths changed relative to ``base_sha`` plus dirty/untracked files."""
    paths: set[str] = set()
    if base_sha != "UNBORN":
        paths.update(_git_name_set(repo_root, ["diff", "--no-renames", "--name-only", "-z", f"{base_sha}...HEAD"]))
        paths.update(_git_name_set(repo_root, ["diff", "--no-renames", "--name-only", "-z", "HEAD"]))
    paths.update(_git_name_set(repo_root, ["diff", "--cached", "--no-renames", "--name-only", "-z"]))
    paths.update(_git_name_set(repo_root, ["ls-files", "--others", "--exclude-standard", "-z"]))
    return sorted(paths)


def _collect_commit_range_changed_paths(
    repo_root: Path, base_sha: str, head_sha: str
) -> list[str]:
    try:
        paths = _git_name_set(
            repo_root,
            ["diff", "--no-renames", "--name-only", "-z", f"{base_sha}...{head_sha}"],
            strict=True,
        )
    except subprocess.CalledProcessError:
        paths = _git_name_set(
            repo_root,
            ["diff", "--no-renames", "--name-only", "-z", f"{base_sha}..{head_sha}"],
            strict=True,
        )
    return sorted(paths)


# ---- working-tree digests, fingerprint & stamp ---------------------------


def compute_tree_digests(repo_root: Path) -> tuple[str, dict[str, str]]:
    """Return ``(head_sha, {rel_path: content_and_mode_digest})`` for dirty/untracked files."""
    head_sha = _git_head_sha(repo_root)
    paths: set[str] = set()
    for cmd in (
        ["diff", "--no-renames", "--name-only", "-z", "HEAD"],
        ["diff", "--cached", "--no-renames", "--name-only", "-z"],
        ["ls-files", "--others", "--exclude-standard", "-z"],
    ):
        paths.update(_git_name_set(repo_root, cmd))

    executable_index_paths: set[bytes] = set()
    if os.name == "nt" and paths:
        executable_index_paths = {
            entry.split(b"\t", 1)[1]
            for entry in _git(repo_root, ["ls-files", "--stage", "-z"]).split(b"\x00")
            if entry.startswith(b"100755 ")
        }

    digests: dict[str, str] = {}
    for rel in sorted(paths):
        target = repo_root / rel
        if target.is_symlink():
            digests[rel] = f"SYMLINK:{os.readlink(target)}"
        elif target.is_file():
            executable = (
                os.fsencode(rel) in executable_index_paths
                if os.name == "nt"
                else bool(target.stat().st_mode & 0o111)
            )
            tag = "EXEC:" if executable else "FILE:"
            digests[rel] = tag + hashlib.sha256(target.read_bytes()).hexdigest()
        else:
            digests[rel] = "DELETED"
    return head_sha, digests


def _fingerprint_from_digests(head_sha: str, digests: dict[str, str]) -> str:
    digest = hashlib.sha256()
    digest.update(head_sha.encode("utf-8"))
    digest.update(b"\n")
    for rel, val in sorted(digests.items()):
        digest.update(rel.encode("utf-8", errors="surrogateescape"))
        digest.update(b"\x00")
        digest.update(val.encode("utf-8", errors="surrogateescape"))
        digest.update(b"\n")
    return digest.hexdigest()


def compute_tree_fingerprint(repo_root: Path) -> tuple[str, str]:
    """Return ``(head_sha, fingerprint)`` invariant under ``git add`` (incl. renames)."""
    head_sha, digests = compute_tree_digests(repo_root)
    return head_sha, _fingerprint_from_digests(head_sha, digests)


def _partially_staged_paths(repo_root: Path) -> list[str] | None:
    try:
        staged = _git_name_set(
            repo_root, ["diff", "--cached", "--no-renames", "--name-only", "-z"], strict=True
        )
        if not staged:
            return []
        unstaged = _git_name_set(
            repo_root, ["diff", "--no-renames", "--name-only", "-z"], strict=True
        )
    except subprocess.CalledProcessError:
        return None
    return sorted(staged & unstaged)


def write_stamp(
    repo_root: Path,
    *,
    stages: list[str],
    expected_head_sha: str | None = None,
    expected_fingerprint: str | None = None,
) -> dict[str, Any] | None:
    """Record a verification stamp for the current working tree."""
    head_sha, fingerprint = compute_tree_fingerprint(repo_root)
    if expected_head_sha is not None and head_sha != expected_head_sha:
        return None
    if expected_fingerprint is not None and fingerprint != expected_fingerprint:
        return None

    payload: dict[str, Any] = {
        "head_sha": head_sha,
        "tree_fingerprint": fingerprint,
        "stages": list(stages),
        "timestamp": _utc_now_iso(),
    }
    _atomic_write_text(repo_root / STAMP_REL, json.dumps(payload, indent=2) + "\n")
    return payload


def verify_stamp(
    repo_root: Path,
    *,
    check_staged_parity: bool = True,
    snapshot: tuple[str, str] | None = None,
) -> tuple[bool, str]:
    """Return ``(ok, reason)`` checking whether the saved stamp matches the tree."""
    stamp_path = repo_root / STAMP_REL
    if not stamp_path.is_file():
        return False, "no verification stamp found (run `uv run python tools/check.py`)"
    try:
        data = json.loads(stamp_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return False, f"unreadable verification stamp: {exc}"
    if not isinstance(data, dict):
        return False, "malformed verification stamp"

    head_sha, fingerprint = snapshot if snapshot is not None else compute_tree_fingerprint(repo_root)
    if data.get("head_sha") != head_sha:
        return False, "verification stamp is stale (HEAD changed since last check)"
    if data.get("tree_fingerprint") != fingerprint:
        return False, "verification stamp is stale (files changed since last check)"
    if check_staged_parity:
        partial = _partially_staged_paths(repo_root)
        if partial is None:
            return False, "could not verify staged index parity (git diff failed)"
        if partial:
            preview = ", ".join(partial[:3])
            suffix = f" (+{len(partial) - 3} more)" if len(partial) > 3 else ""
            return (
                False,
                f"staged index differs from verified working tree for: {preview}{suffix} "
                "(stage the tested files in a separate command before committing)",
            )
    return True, "verified"


# ---- session store & audit log -------------------------------------------


def _session_file_path(repo_root: Path, session_id: str) -> Path:
    sid_hash = hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:16]
    return repo_root / SESSIONS_DIR_REL / f"{sid_hash}.json"


def _load_session_file(path: Path) -> SessionState | None:
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(raw, dict):
        return None
    digests_raw = raw.get("baseline_digests")
    digests = (
        {str(k): str(v) for k, v in digests_raw.items()}
        if isinstance(digests_raw, dict)
        else {}
    )
    touched_raw = raw.get("touched_paths")
    touched = [str(p) for p in touched_raw] if isinstance(touched_raw, list) else []
    return SessionState(
        session_id=str(raw.get("session_id", "default")),
        client=str(raw.get("client", "unknown")),
        has_baseline=bool(raw.get("has_baseline", False)),
        baseline_head_sha=str(raw.get("baseline_head_sha", "")),
        baseline_digests=digests,
        baseline_created_at=str(raw.get("baseline_created_at", "")),
        touched_paths=touched,
        ran_shell_mutator=bool(raw.get("ran_shell_mutator", False)),
        commit_blocks=int(raw.get("commit_blocks", 0))
        if isinstance(raw.get("commit_blocks", 0), int)
        else 0,
        stop_blocks=int(raw.get("stop_blocks", 0))
        if isinstance(raw.get("stop_blocks", 0), int)
        else 0,
        updated_at=str(raw.get("updated_at", "")),
    )


def _load_session(repo_root: Path, session_id: str, client: str = "unknown") -> SessionState:
    loaded = _load_session_file(_session_file_path(repo_root, session_id))
    if loaded is not None:
        return loaded
    return SessionState(session_id=session_id, client=client)


def _save_session(repo_root: Path, session: SessionState) -> None:
    session.updated_at = _utc_now_iso()
    payload = {
        "session_id": session.session_id,
        "client": session.client,
        "has_baseline": session.has_baseline,
        "baseline_head_sha": session.baseline_head_sha,
        "baseline_digests": session.baseline_digests,
        "baseline_created_at": session.baseline_created_at,
        "touched_paths": sorted(set(session.touched_paths)),
        "ran_shell_mutator": session.ran_shell_mutator,
        "commit_blocks": session.commit_blocks,
        "stop_blocks": session.stop_blocks,
        "updated_at": session.updated_at,
    }
    with contextlib.suppress(OSError):
        _atomic_write_text(
            _session_file_path(repo_root, session.session_id),
            json.dumps(payload, indent=2) + "\n",
        )


def _load_active_other_sessions(repo_root: Path, current_session_id: str) -> list[SessionState]:
    sessions_dir = repo_root / SESSIONS_DIR_REL
    if not sessions_dir.is_dir():
        return []
    current_path = _session_file_path(repo_root, current_session_id).name
    now = datetime.now(tz=UTC)
    others: list[SessionState] = []
    try:
        entries = sorted(sessions_dir.iterdir())
    except OSError:
        return []
    for entry in entries:
        if entry.name == current_path or entry.suffix != ".json":
            continue
        state = _load_session_file(entry)
        if state is None:
            continue
        ts = _parse_iso_timestamp(state.updated_at)
        if ts is None:
            try:
                ts = datetime.fromtimestamp(entry.stat().st_mtime, tz=UTC)
            except OSError:
                continue
        age = (now - ts).total_seconds()
        if 0 <= age <= _ACTIVE_SESSION_MAX_AGE_SECONDS or age < 0:
            others.append(state)
    return others


def _append_gate_log(repo_root: Path, entry: dict[str, Any]) -> None:
    """Best-effort audit logging to ``.verify/gate.log``."""
    log_path = repo_root / GATE_LOG_REL
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
    except OSError:
        pass


def _write_needs_human(
    repo_root: Path,
    *,
    head_sha: str,
    fingerprint: str,
    reasons: list[str],
    effective_delta: set[str],
) -> bool:
    delta_lines = "\n".join(f"- `{p}`" for p in sorted(effective_delta)) or "- (none)"
    reason_lines = "\n".join(f"- {r}" for r in reasons) or "- verification gate circuit breaker"
    content = (
        "# NEEDS HUMAN REVIEW\n\n"
        f"- **HEAD-SHA**: `{head_sha}`\n"
        f"- **TREE-FINGERPRINT**: `{fingerprint}`\n"
        f"- **TIMESTAMP**: `{_utc_now_iso()}`\n\n"
        "## Why the Stop gate escalated\n\n"
        "The verification gate blocked 3 consecutive stop attempts in this session.\n\n"
        f"{reason_lines}\n\n"
        "## Unverified working-tree delta\n\n"
        f"{delta_lines}\n"
    )
    try:
        _atomic_write_text(repo_root / NEEDS_HUMAN_REL, content)
    except OSError:
        return False
    return True


# ---- checks.json loading, locked gate detection & AST test integrity -----


def _parse_checks_json(raw: str, source: str) -> list[CheckSpec]:
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON in {source}: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("checks"), list) or not data["checks"]:
        raise ValueError(f"{source} must contain a non-empty 'checks' array")
    seen: set[str] = set()
    specs: list[CheckSpec] = []
    for item in data["checks"]:
        if not isinstance(item, dict):
            raise ValueError(f"non-object entry in {source}")
        cid = item.get("id")
        when = item.get("when")
        check = item.get("check")
        why = item.get("why")
        if not isinstance(cid, str) or not _CHECK_ID_RE.fullmatch(cid):
            raise ValueError(f"invalid check id {cid!r} in {source}")
        if cid in seen:
            raise ValueError(f"duplicate check id {cid!r} in {source}")
        seen.add(cid)
        if not isinstance(when, list) or not when or not all(isinstance(p, str) for p in when):
            raise ValueError(f"invalid 'when' list for check {cid!r} in {source}")
        for pat in when:
            _expand_glob(pat)
        if not isinstance(check, str) or not check.strip():
            raise ValueError(f"empty 'check' for {cid!r} in {source}")
        if not isinstance(why, str) or not why.strip():
            raise ValueError(f"empty 'why' for {cid!r} in {source}")
        specs.append(CheckSpec(id=cid, when=tuple(when), check=check.strip(), why=why.strip()))
    return specs


def load_checks_config(
    repo_root: Path, base_sha: str
) -> tuple[list[CheckSpec], bool, list[str]]:
    """Load ``.harness/verify/checks.json`` merged with ``base_sha`` to prevent weakening."""
    warnings: list[str] = []
    bootstrap_fallback = False
    base_specs: list[CheckSpec] | None = None

    if base_sha != "UNBORN":
        base_spec_ref = f"{base_sha}:{CHECKS_CONFIG_REL}"
        if _git_object_exists(repo_root, base_spec_ref):
            base_raw = _git_show_text(repo_root, base_spec_ref)
            if base_raw is None:
                raise ValueError(f"failed to read {base_spec_ref}")
            base_specs = _parse_checks_json(base_raw, base_spec_ref)
        else:
            bootstrap_fallback = True
            warnings.append(
                f"{CHECKS_CONFIG_REL} absent at base {base_sha[:12]}; "
                "falling back to working-tree checks.json (bootstrap mode)"
            )
    else:
        bootstrap_fallback = True
        warnings.append(
            "repository has UNBORN HEAD; falling back to working-tree checks.json (bootstrap mode)"
        )

    wt_path = repo_root / CHECKS_CONFIG_REL
    wt_specs: list[CheckSpec] = []
    if wt_path.is_file():
        wt_specs = _parse_checks_json(wt_path.read_text(encoding="utf-8"), CHECKS_CONFIG_REL)
    elif base_specs is None:
        warnings.append(f"{CHECKS_CONFIG_REL} not found in base or working tree")
        return [], bootstrap_fallback, warnings

    if base_specs is None:
        return wt_specs, bootstrap_fallback, warnings

    merged = list(base_specs)
    base_ids = {s.id for s in base_specs}
    for spec in wt_specs:
        if spec.id not in base_ids:
            merged.append(spec)
    return merged, bootstrap_fallback, warnings


def _read_text_at_ref(repo_root: Path, rel_path: str, ref: str | None) -> str | None:
    if ref is None:
        target = repo_root / rel_path
        if not target.is_file():
            return None
        try:
            return target.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None
    if ref == "UNBORN":
        return None
    return _git_show_text(repo_root, f"{ref}:{rel_path}")


def _extract_pytest_ini_options(raw_toml: str | None) -> tuple[bool, Any]:
    if raw_toml is None:
        return True, None
    try:
        parsed = tomllib.loads(raw_toml)
    except tomllib.TOMLDecodeError:
        return False, None
    tool = parsed.get("tool")
    if not isinstance(tool, dict):
        return True, None
    pytest_tbl = tool.get("pytest")
    if not isinstance(pytest_tbl, dict):
        return True, None
    return True, pytest_tbl.get("ini_options")


def detect_gate_touches(
    repo_root: Path,
    base_sha: str,
    changed_paths: list[str],
    *,
    head_ref: str | None = None,
) -> list[str]:
    """Return locked gate paths touched in ``changed_paths`` (including pytest ini_options)."""
    touched: list[str] = []
    for path in changed_paths:
        if any(_matches_glob(path, pat) for pat in LOCKED_GATE_PATTERNS):
            touched.append(path)

    if "pyproject.toml" in changed_paths:
        base_ok, base_ini = _extract_pytest_ini_options(
            _read_text_at_ref(repo_root, "pyproject.toml", base_sha)
        )
        cur_ok, cur_ini = _extract_pytest_ini_options(
            _read_text_at_ref(repo_root, "pyproject.toml", head_ref)
        )
        if not cur_ok or not base_ok or base_ini != cur_ini:
            touched.append("pyproject.toml[tool.pytest.ini_options]")
    return touched


def _eval_const_bool(node: ast.AST) -> bool | None:
    if isinstance(node, ast.Constant):
        return bool(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        inner = _eval_const_bool(node.operand)
        return (not inner) if inner is not None else None
    if isinstance(node, ast.BoolOp):
        vals = [_eval_const_bool(v) for v in node.values]
        if any(v is None for v in vals):
            return None
        if isinstance(node.op, ast.And):
            return all(vals)
        if isinstance(node.op, ast.Or):
            return any(vals)
    if (
        isinstance(node, ast.Compare)
        and len(node.ops) == 1
        and len(node.comparators) == 1
        and isinstance(node.left, ast.Constant)
        and isinstance(node.comparators[0], ast.Constant)
    ):
        left, right = node.left.value, node.comparators[0].value
        op = node.ops[0]
        if isinstance(op, ast.Eq):
            return bool(left == right)
        if isinstance(op, ast.NotEq):
            return bool(left != right)
    return None


def _extract_comments_by_line(source: str) -> dict[int, str]:
    comments: dict[int, str] = {}
    try:
        for tok in tokenize.generate_tokens(io.StringIO(source).readline):
            if tok.type == tokenize.COMMENT:
                comments[tok.start[0]] = tok.string
    except tokenize.TokenError:
        pass
    return comments


def _scan_python_test_source(path: str, source: str) -> list[SkipFinding]:
    try:
        tree = ast.parse(source, filename=path)
    except SyntaxError:
        return [SkipFinding(path=path, line=1, kind="syntax-error")]

    comments = _extract_comments_by_line(source)
    is_conftest = Path(path).name == "conftest.py"

    # Track module-level import aliases to resolve skip/xfail helpers accurately.
    import_map: dict[str, tuple[str, ...]] = {}
    for stmt in ast.walk(tree):
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                local = alias.asname or alias.name.split(".")[0]
                import_map[local] = tuple(alias.name.split("."))
        elif isinstance(stmt, ast.ImportFrom) and stmt.module:
            mod_parts = tuple(stmt.module.split("."))
            for alias in stmt.names:
                if alias.name == "*":
                    continue
                local = alias.asname or alias.name
                import_map[local] = (*mod_parts, alias.name)

    def _resolve_dotted(expr: ast.AST) -> tuple[str, ...] | None:
        parts: list[str] = []
        cur: ast.AST = expr
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        if isinstance(cur, ast.Name):
            base = import_map.get(cur.id, (cur.id,))
            return (*base, *reversed(parts))
        return None

    def _allow_reason_for(node: ast.AST) -> str | None:
        start = getattr(node, "lineno", 1)
        end = getattr(node, "end_lineno", start) or start
        for ln in range(start, end + 1):
            comment = comments.get(ln)
            if comment:
                m = _ALLOW_SKIP_COMMENT_RE.search(comment)
                if m and m.group(1).strip():
                    return m.group(1).strip()
        return None

    findings: list[SkipFinding] = []
    handled_func_ids: set[int] = set()

    class _Visitor(ast.NodeVisitor):
        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            if is_conftest and node.name == "pytest_collection_modifyitems":
                findings.append(
                    SkipFinding(
                        path=path,
                        line=node.lineno,
                        kind="conftest.pytest_collection_modifyitems",
                        allow_reason=_allow_reason_for(node),
                    )
                )
            self.generic_visit(node)

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
            if is_conftest and node.name == "pytest_collection_modifyitems":
                findings.append(
                    SkipFinding(
                        path=path,
                        line=node.lineno,
                        kind="conftest.pytest_collection_modifyitems",
                        allow_reason=_allow_reason_for(node),
                    )
                )
            self.generic_visit(node)

        def visit_Call(self, node: ast.Call) -> None:
            dotted = _resolve_dotted(node.func)
            kind: str | None = None
            if dotted == ("pytest", "skip"):
                kind = "pytest.skip"
            elif dotted == ("pytest", "xfail"):
                kind = "pytest.xfail"
            elif dotted == ("pytest", "importorskip"):
                kind = "pytest.importorskip"
            elif dotted == ("pytest", "mark", "skip"):
                kind = "pytest.mark.skip"
            elif dotted == ("pytest", "mark", "xfail"):
                kind = "pytest.mark.xfail"
            elif dotted == ("pytest", "mark", "skipif"):
                cond = node.args[0] if node.args else None
                if cond is None:
                    for kw in node.keywords:
                        if kw.arg == "condition":
                            cond = kw.value
                            break
                if cond is not None and _eval_const_bool(cond) is True:
                    kind = "pytest.mark.skipif(True)"
            elif dotted == ("unittest", "skip"):
                kind = "unittest.skip"
            elif dotted == ("unittest", "skipIf"):
                cond = node.args[0] if node.args else None
                if cond is not None and _eval_const_bool(cond) is True:
                    kind = "unittest.skipIf(True)"
            elif dotted == ("unittest", "skipUnless"):
                cond = node.args[0] if node.args else None
                if cond is not None and _eval_const_bool(cond) is False:
                    kind = "unittest.skipUnless(False)"
            elif dotted == ("unittest", "expectedFailure"):
                kind = "unittest.expectedFailure"

            if kind is not None:
                handled_func_ids.add(id(node.func))
                findings.append(
                    SkipFinding(
                        path=path,
                        line=node.lineno,
                        kind=kind,
                        allow_reason=_allow_reason_for(node),
                    )
                )
            self.generic_visit(node)

        def visit_Attribute(self, node: ast.Attribute) -> None:
            if id(node) not in handled_func_ids:
                dotted = _resolve_dotted(node)
                if dotted == ("pytest", "mark", "skip"):
                    findings.append(
                        SkipFinding(
                            path=path,
                            line=node.lineno,
                            kind="pytest.mark.skip",
                            allow_reason=_allow_reason_for(node),
                        )
                    )
                elif dotted == ("pytest", "mark", "xfail"):
                    findings.append(
                        SkipFinding(
                            path=path,
                            line=node.lineno,
                            kind="pytest.mark.xfail",
                            allow_reason=_allow_reason_for(node),
                        )
                    )
                elif dotted == ("unittest", "expectedFailure"):
                    findings.append(
                        SkipFinding(
                            path=path,
                            line=node.lineno,
                            kind="unittest.expectedFailure",
                            allow_reason=_allow_reason_for(node),
                        )
                    )
            self.generic_visit(node)

        def visit_Name(self, node: ast.Name) -> None:
            if id(node) not in handled_func_ids:
                dotted = _resolve_dotted(node)
                if dotted == ("unittest", "expectedFailure"):
                    findings.append(
                        SkipFinding(
                            path=path,
                            line=node.lineno,
                            kind="unittest.expectedFailure",
                            allow_reason=_allow_reason_for(node),
                        )
                    )
            self.generic_visit(node)

    _Visitor().visit(tree)
    return findings


def scan_test_integrity(
    repo_root: Path,
    base_sha: str,
    changed_paths: list[str],
    *,
    head_ref: str | None = None,
) -> tuple[list[SkipFinding], list[SkipFinding]]:
    """Incremental AST scan on changed ``tests/**/*.py`` files.

    Returns ``(unannotated_violations, newly_added_allow_skips)``.
    """
    violations: list[SkipFinding] = []
    new_allow_skips: list[SkipFinding] = []
    for rel in changed_paths:
        if not (_matches_glob(rel, "tests/**") and rel.endswith(".py")):
            continue
        cur_src = _read_text_at_ref(repo_root, rel, head_ref)
        if cur_src is None:
            continue
        base_src = _read_text_at_ref(repo_root, rel, base_sha)

        cur_findings = _scan_python_test_source(rel, cur_src)
        base_findings = _scan_python_test_source(rel, base_src) if base_src is not None else []

        base_unannotated = Counter(f.kind for f in base_findings if f.allow_reason is None)
        base_annotated = Counter(f.kind for f in base_findings if f.allow_reason is not None)

        seen_unannotated: Counter[str] = Counter()
        seen_annotated: Counter[str] = Counter()
        for finding in cur_findings:
            if finding.allow_reason is None:
                seen_unannotated[finding.kind] += 1
                if seen_unannotated[finding.kind] > base_unannotated[finding.kind]:
                    violations.append(finding)
            else:
                seen_annotated[finding.kind] += 1
                if seen_annotated[finding.kind] > base_annotated[finding.kind]:
                    new_allow_skips.append(finding)

    return violations, new_allow_skips


def evaluate_triggers(
    repo_root: Path,
    *,
    explicit_base: str | None = None,
    snapshot: tuple[str, str] | None = None,
) -> TriggerReport:
    """Compute triggered checks, gate-machinery locks, and AST test integrity."""
    head_sha, fp = snapshot if snapshot is not None else compute_tree_fingerprint(repo_root)
    fp12 = fp[:12]
    base_sha = resolve_base_sha(repo_root, explicit_base)
    changed_paths = collect_changed_paths(repo_root, base_sha)
    checks, bootstrap_fallback, warnings = load_checks_config(repo_root, base_sha)

    triggered: list[TriggeredCheck] = []
    for spec in checks:
        matched = [
            path
            for path in changed_paths
            if any(_matches_glob(path, pat) for pat in spec.when)
        ]
        if matched:
            triggered.append(
                TriggeredCheck(
                    id=spec.id,
                    check=spec.check,
                    why=spec.why,
                    matched_paths=tuple(matched),
                )
            )

    gate_touched = detect_gate_touches(repo_root, base_sha, changed_paths)
    violations, allow_skips = scan_test_integrity(repo_root, base_sha, changed_paths)

    return TriggerReport(
        head_sha=head_sha,
        tree_fingerprint=fp,
        fp12=fp12,
        proof_dir=(PROOF_DIR_REL / fp12).as_posix(),
        base_sha=base_sha,
        changed_paths=tuple(changed_paths),
        triggered_checks=tuple(triggered),
        gate_touched_paths=tuple(gate_touched),
        test_violations=tuple(violations),
        new_allow_skips=tuple(allow_skips),
        bootstrap_fallback=bootstrap_fallback,
        warnings=tuple(warnings),
    )


# ---- evidence.md parsing & verification ----------------------------------


def _parse_evidence_fields(text: str) -> dict[str, str]:
    fields: dict[str, list[str]] = {}
    current_key: str | None = None
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if stripped in {"---", "***", "___"}:
            current_key = None
            continue
        m = _EVIDENCE_KEY_RE.match(stripped)
        if m:
            key = m.group(1).upper()
            if key in _EVIDENCE_KNOWN_KEYS:
                current_key = key
                val = (m.group(2) or "").strip()
                fields[key] = [val] if val else []
                continue
        if current_key is not None and stripped:
            fields[current_key].append(stripped)
    return {k: "\n".join(v).strip() for k, v in fields.items()}


def _is_nonempty_explanation(value: str) -> bool:
    norm = re.sub(r"[^a-z0-9]+", "", value.strip().casefold())
    return bool(norm) and norm not in {"none", "na", "null", "todo", "tbd"}


def _extract_e2e_proof_candidates(e2e_text: str) -> list[str]:
    candidates: list[str] = []
    seen: set[str] = set()

    def _add(raw: str) -> None:
        cleaned = raw.strip().strip("`'\"").rstrip(".,;:")
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            candidates.append(cleaned)

    # First extract complete backtick-quoted proof paths (preserving spaces in filenames)
    # and mask their spans so `_PROOF_PATH_RE` cannot emit truncated bare fragments.
    masked_chars = list(e2e_text)
    for m in _BACKTICK_TOKEN_RE.finditer(e2e_text):
        for i in range(m.start(), m.end()):
            masked_chars[i] = " "
        tok = m.group(1).strip()
        norm_tok = tok.replace("\\", "/")
        if norm_tok.startswith((".verify/proof/", "./.verify/proof/")):
            _add(tok)

    outside_backticks = "".join(masked_chars)
    for m in _PROOF_PATH_RE.finditer(outside_backticks):
        _add(m.group(0))

    for line in e2e_text.splitlines():
        body = re.sub(r"^(?:[-*]|\d+\.)\s+", "", line.strip())
        if not body:
            continue
        # Catch bare or backticked single-path entries like `- /tmp/out.log` or `` - `../out.log` ``.
        bt_only = _BACKTICK_TOKEN_RE.fullmatch(body)
        if bt_only:
            tok = bt_only.group(1).strip()
            norm_tok = tok.replace("\\", "/")
            if ("/" in tok or "\\" in tok) and not norm_tok.startswith(("http://", "https://")) and (
                " " not in tok or norm_tok.startswith(("/", "./", "../", ".verify/"))
            ):
                _add(tok)
            continue
        if ("/" in body or "\\" in body) and " " not in body and not body.startswith(("http://", "https://")):
            _add(body)
    return candidates


def _validate_proof_path(repo_root: Path, raw_path: str, fp12: str) -> tuple[bool, str]:
    norm_str = raw_path.replace("\\", "/")
    if norm_str.startswith("/"):
        return False, f"proof path {raw_path!r} must be relative inside .verify/proof/{fp12}/"
    posix = PurePosixPath(norm_str)
    if ".." in posix.parts:
        return False, f"proof path {raw_path!r} escapes .verify/proof/{fp12}/"

    expected_dir = (repo_root / PROOF_DIR_REL / fp12).resolve()
    target = repo_root / posix

    # Reject symlinks anywhere along the proof path.
    cur = repo_root
    for part in posix.parts:
        cur = cur / part
        if cur.is_symlink():
            return False, f"proof path {raw_path!r} must not use symlinks"

    resolved = target.resolve()
    if not resolved.is_relative_to(expected_dir):
        return (
            False,
            f"proof path {raw_path!r} is stale or outside .verify/proof/{fp12}/",
        )
    if not resolved.is_file():
        return False, f"proof file {raw_path!r} does not exist"
    try:
        size = resolved.stat().st_size
    except OSError as exc:
        return False, f"proof file {raw_path!r} unreadable: {exc}"
    if size <= 0:
        return False, f"proof file {raw_path!r} is empty"
    return True, ""


def verify_evidence_detailed(
    repo_root: Path,
    *,
    explicit_base: str | None = None,
    snapshot: tuple[str, str] | None = None,
) -> tuple[bool, str, dict[str, Any]]:
    """Validate ``.verify/evidence.md`` against current tree, triggers, and proof freshness."""
    ev_path = repo_root / EVIDENCE_REL
    if ev_path.is_symlink():
        return False, ".verify/evidence.md must not be a symlink", {}
    if not ev_path.is_file():
        return False, "missing .verify/evidence.md (run dikw-core-verify)", {}
    try:
        text = ev_path.read_text(encoding="utf-8")
    except OSError as exc:
        return False, f"unreadable .verify/evidence.md: {exc}", {}

    fields = _parse_evidence_fields(text)
    verdict = fields.get("VERDICT", "").strip().upper()
    if verdict != "PASS":
        return False, f".verify/evidence.md VERDICT must be PASS (got {verdict or 'missing'!r})", {}

    try:
        report = evaluate_triggers(repo_root, explicit_base=explicit_base, snapshot=snapshot)
    except ValueError as exc:
        return False, str(exc), {}

    ev_head = fields.get("HEAD-SHA", "").strip().strip("`")
    ev_fp = fields.get("TREE-FINGERPRINT", "").strip().strip("`")
    if ev_head != report.head_sha:
        return (
            False,
            f".verify/evidence.md HEAD-SHA mismatch (expected {report.head_sha}, got {ev_head or 'missing'})",
            {},
        )
    if ev_fp != report.tree_fingerprint:
        return (
            False,
            ".verify/evidence.md TREE-FINGERPRINT is stale (files changed since evidence was written)",
            {},
        )

    tests_val = fields.get("TESTS", "").strip()
    if not tests_val:
        return False, ".verify/evidence.md missing TESTS summary", {}
    for pat in _TEST_FAILURE_PATTERNS:
        if pat.search(tests_val):
            return False, f".verify/evidence.md TESTS reports failures/errors: {tests_val!r}", {}

    if report.test_violations:
        sample = report.test_violations[0]
        return (
            False,
            f"unannotated test skip/xfail detected at {sample.path}:{sample.line} ({sample.kind}); "
            "remove it or add `# verify: allow-skip - <reason>` and disclose in NOT-CHECKED",
            {},
        )

    if report.new_allow_skips:
        not_checked = fields.get("NOT-CHECKED", "").strip()
        if not _is_nonempty_explanation(not_checked):
            return (
                False,
                ".verify/evidence.md NOT-CHECKED must disclose newly added `# verify: allow-skip` entries",
                {},
            )
        nc_lower = not_checked.casefold()
        for skip in report.new_allow_skips:
            reason_ok = skip.allow_reason is not None and skip.allow_reason.casefold() in nc_lower
            path_ok = skip.path.casefold() in nc_lower or Path(skip.path).name.casefold() in nc_lower
            if not (reason_ok or path_ok):
                return (
                    False,
                    f".verify/evidence.md NOT-CHECKED must mention allow-skip in {skip.path}",
                    {},
                )

    required_ids = [c.id for c in report.triggered_checks]
    if report.gate_touched_paths:
        gate_change = fields.get("GATE-CHANGE", "").strip()
        if not _is_nonempty_explanation(gate_change):
            return (
                False,
                ".verify/evidence.md requires a non-'none' GATE-CHANGE explanation "
                f"(locked paths touched: {', '.join(report.gate_touched_paths[:3])})",
                {},
            )
        required_ids.append("gate-machinery")

    triggered_raw = fields.get("TRIGGERED", "")
    triggered_statuses: dict[str, str] = {}
    for m in _TRIGGER_ENTRY_RE.finditer(triggered_raw):
        triggered_statuses[m.group(1).lower()] = m.group(2).upper()

    missing_or_failed = [
        cid for cid in required_ids if triggered_statuses.get(cid) != "PASS"
    ]
    if missing_or_failed:
        return (
            False,
            ".verify/evidence.md TRIGGERED missing PASS for: " + ", ".join(missing_or_failed),
            {},
        )

    e2e_raw = fields.get("E2E", "")
    proof_candidates = _extract_e2e_proof_candidates(e2e_raw)
    for cand in proof_candidates:
        ok_p, err_p = _validate_proof_path(repo_root, cand, report.fp12)
        if not ok_p:
            return False, err_p, {}

    touches_runtime = any(_matches_glob(p, "src/dikw_core/**") for p in report.changed_paths)
    if touches_runtime and not proof_candidates:
        return (
            False,
            f".verify/evidence.md E2E must cite at least one non-empty proof file under .verify/proof/{report.fp12}/ "
            "for runtime changes in src/dikw_core/**",
            {},
        )

    verified_by = fields.get("VERIFIED-BY", "").strip().strip("`")
    expected_suffix = f",fp:{report.fp12}"
    if not verified_by or "\n" in verified_by or not verified_by.endswith(expected_suffix):
        return (
            False,
            f".verify/evidence.md VERIFIED-BY must be a single line ending with {expected_suffix!r}",
            {},
        )

    return (
        True,
        "evidence valid",
        {
            "head_sha": report.head_sha,
            "tree_fingerprint": report.tree_fingerprint,
            "fp12": report.fp12,
            "verified_by": verified_by,
        },
    )


def verify_evidence(
    repo_root: Path,
    *,
    explicit_base: str | None = None,
    snapshot: tuple[str, str] | None = None,
) -> tuple[bool, str]:
    ok, reason, _ = verify_evidence_detailed(
        repo_root, explicit_base=explicit_base, snapshot=snapshot
    )
    return ok, reason


def verify_stop_blocked(
    repo_root: Path, *, snapshot: tuple[str, str] | None = None
) -> tuple[bool, str]:
    """Allow Stop escalation only for matching ``VERDICT: BLOCKED`` + ``NEEDS-HUMAN.md``."""
    ev_path = repo_root / EVIDENCE_REL
    nh_path = repo_root / NEEDS_HUMAN_REL
    if ev_path.is_symlink() or not ev_path.is_file():
        return False, "missing .verify/evidence.md"
    if nh_path.is_symlink() or not nh_path.is_file():
        return False, "missing .verify/NEEDS-HUMAN.md"
    try:
        fields = _parse_evidence_fields(ev_path.read_text(encoding="utf-8"))
        nh_text = nh_path.read_text(encoding="utf-8")
    except OSError as exc:
        return False, f"unreadable escalation files: {exc}"

    verdict = fields.get("VERDICT", "").strip().upper()
    if verdict != "BLOCKED":
        return False, f"VERDICT is {verdict or 'missing'!r}, not BLOCKED"

    head_sha, fp = snapshot if snapshot is not None else compute_tree_fingerprint(repo_root)
    if fields.get("HEAD-SHA", "").strip().strip("`") != head_sha:
        return False, "BLOCKED evidence HEAD-SHA mismatch"
    if fields.get("TREE-FINGERPRINT", "").strip().strip("`") != fp:
        return False, "BLOCKED evidence TREE-FINGERPRINT mismatch"
    if not nh_text.strip() or fp not in nh_text:
        return False, ".verify/NEEDS-HUMAN.md must be non-empty and contain current TREE-FINGERPRINT"
    return True, "blocked verdict with NEEDS-HUMAN.md recorded"


# ---- commit message & Verified-by trailer extraction ---------------------


def _unwrap_message_value(raw: str) -> tuple[str | None, str]:
    m = _CAT_HEREDOC_RE.match(raw)
    if m:
        return m.group(3), ""
    stripped = raw.strip()
    if stripped.startswith("$(") and stripped.endswith(")"):
        return None, "dynamic command-substitution commit message cannot be statically verified"
    if re.fullmatch(r"\$(?:\{[A-Za-z_][A-Za-z0-9_]*\}|[A-Za-z_][A-Za-z0-9_]*)", stripped):
        return None, "dynamic variable commit message cannot be statically verified"
    return raw, ""


def _parse_trailers_via_git(
    repo_root: Path, message: str, extra_trailers: list[str]
) -> list[tuple[str, str]] | None:
    effective_msg = message
    if extra_trailers:
        cmd = ["git", "interpret-trailers"]
        for trailer in extra_trailers:
            cmd.extend(["--trailer", trailer])
        proc_add = subprocess.run(
            cmd,
            input=effective_msg,
            text=True,
            cwd=repo_root,
            env=_clean_git_env(),
            check=False,
            capture_output=True,
        )
        if proc_add.returncode != 0:
            return None
        effective_msg = proc_add.stdout

    proc = subprocess.run(
        ["git", "interpret-trailers", "--parse"],
        input=effective_msg,
        text=True,
        cwd=repo_root,
        env=_clean_git_env(),
        check=False,
        capture_output=True,
    )
    if proc.returncode != 0:
        return None
    trailers: list[tuple[str, str]] = []
    for line in proc.stdout.splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            trailers.append((k.strip(), v.strip()))
        elif "=" in line:
            k, v = line.split("=", 1)
            trailers.append((k.strip(), v.strip()))
    return trailers


def _extract_commit_message(
    target_root: Path,
    sub_args: tuple[str, ...],
    heredoc_stdin: str | None,
    *,
    command_cwd: Path | None = None,
) -> tuple[str | None, list[str], str]:
    """Extract ``(message_text, extra_trailers, error_reason)`` for a ``git commit`` call."""
    messages: list[str] = []
    extra_trailers: list[str] = []
    has_amend = False
    has_no_edit = False
    has_reedit = False
    cwd = command_cwd or target_root

    idx = 0
    n = len(sub_args)
    while idx < n:
        tok = sub_args[idx]
        if tok == "--":
            break
        if tok in ("-m", "--message"):
            if idx + 1 >= n:
                return None, [], "missing value for -m/--message"
            val, err = _unwrap_message_value(sub_args[idx + 1])
            if val is None:
                return None, [], err
            messages.append(val)
            idx += 2
            continue
        if tok.startswith("--message="):
            val, err = _unwrap_message_value(tok.split("=", 1)[1])
            if val is None:
                return None, [], err
            messages.append(val)
            idx += 1
            continue
        if tok in ("-F", "--file"):
            if idx + 1 >= n:
                return None, [], "missing value for -F/--file"
            file_arg = sub_args[idx + 1]
            idx += 2
            if file_arg == "-":
                if heredoc_stdin is None:
                    return None, [], "dynamic `-F -` commit message without inline heredoc"
                messages.append(heredoc_stdin)
            else:
                fpath = Path(file_arg)
                resolved = fpath if fpath.is_absolute() else (cwd / fpath)
                if not resolved.is_file():
                    return None, [], f"commit message file {file_arg!r} not readable"
                try:
                    messages.append(resolved.read_text(encoding="utf-8"))
                except OSError as exc:
                    return None, [], f"commit message file {file_arg!r} unreadable: {exc}"
            continue
        if tok.startswith("--file="):
            file_arg = tok.split("=", 1)[1]
            idx += 1
            if file_arg == "-":
                if heredoc_stdin is None:
                    return None, [], "dynamic `--file=-` commit message without inline heredoc"
                messages.append(heredoc_stdin)
            else:
                fpath = Path(file_arg)
                resolved = fpath if fpath.is_absolute() else (cwd / fpath)
                if not resolved.is_file():
                    return None, [], f"commit message file {file_arg!r} not readable"
                try:
                    messages.append(resolved.read_text(encoding="utf-8"))
                except OSError as exc:
                    return None, [], f"commit message file {file_arg!r} unreadable: {exc}"
            continue
        if tok in ("-C", "--reuse-message"):
            if idx + 1 >= n:
                return None, [], "missing revision for -C/--reuse-message"
            rev = sub_args[idx + 1]
            idx += 2
            try:
                messages.append(_git(target_root, ["log", "-1", "--format=%B", rev]).decode("utf-8"))
            except subprocess.CalledProcessError:
                return None, [], f"could not read commit message from revision {rev!r}"
            continue
        if tok.startswith("--reuse-message="):
            rev = tok.split("=", 1)[1]
            idx += 1
            try:
                messages.append(_git(target_root, ["log", "-1", "--format=%B", rev]).decode("utf-8"))
            except subprocess.CalledProcessError:
                return None, [], f"could not read commit message from revision {rev!r}"
            continue
        if tok in ("-c", "--reedit-message") or tok.startswith("--reedit-message="):
            has_reedit = True
            idx += 2 if tok in ("-c", "--reedit-message") else 1
            continue
        if tok == "--trailer":
            if idx + 1 >= n:
                return None, [], "missing value for --trailer"
            extra_trailers.append(sub_args[idx + 1])
            idx += 2
            continue
        if tok.startswith("--trailer="):
            extra_trailers.append(tok.split("=", 1)[1])
            idx += 1
            continue
        if tok == "--amend":
            has_amend = True
            idx += 1
            continue
        if tok == "--no-edit":
            has_no_edit = True
            idx += 1
            continue
        if tok == "--edit":
            has_no_edit = False
            idx += 1
            continue
        if tok.startswith("--"):
            if tok in _COMMIT_LONG_VALUE_FLAGS:
                idx += 2
            else:
                idx += 1
            continue
        if tok.startswith("-") and len(tok) > 1:
            flags = tok[1:]
            consumed_next = False
            for pos, ch in enumerate(flags):
                if ch == "m":
                    tail = flags[pos + 1 :]
                    if tail:
                        val, err = _unwrap_message_value(tail)
                        if val is None:
                            return None, [], err
                        messages.append(val)
                    else:
                        if idx + 1 >= n:
                            return None, [], "missing value for -m"
                        val, err = _unwrap_message_value(sub_args[idx + 1])
                        if val is None:
                            return None, [], err
                        messages.append(val)
                        consumed_next = True
                    break
                if ch == "F":
                    tail = flags[pos + 1 :]
                    file_arg = tail
                    if not tail:
                        if idx + 1 >= n:
                            return None, [], "missing value for -F"
                        file_arg = sub_args[idx + 1]
                        consumed_next = True
                    if file_arg == "-":
                        if heredoc_stdin is None:
                            return None, [], "dynamic `-F -` commit message without inline heredoc"
                        messages.append(heredoc_stdin)
                    else:
                        fpath = Path(file_arg)
                        resolved = fpath if fpath.is_absolute() else (cwd / fpath)
                        if not resolved.is_file():
                            return None, [], f"commit message file {file_arg!r} not readable"
                        try:
                            messages.append(resolved.read_text(encoding="utf-8"))
                        except OSError as exc:
                            return None, [], f"commit message file {file_arg!r} unreadable: {exc}"
                    break
                if ch == "C":
                    tail = flags[pos + 1 :]
                    rev = tail
                    if not tail:
                        if idx + 1 >= n:
                            return None, [], "missing revision for -C"
                        rev = sub_args[idx + 1]
                        consumed_next = True
                    try:
                        messages.append(
                            _git(target_root, ["log", "-1", "--format=%B", rev]).decode("utf-8")
                        )
                    except subprocess.CalledProcessError:
                        return None, [], f"could not read commit message from revision {rev!r}"
                    break
                if ch == "c":
                    has_reedit = True
                    if pos == len(flags) - 1:
                        consumed_next = True
                    break
                if ch == "t":
                    if pos == len(flags) - 1:
                        consumed_next = True
                    break
                if ch in _COMMIT_SHORT_OPTIONAL_VALUE_FLAGS:
                    break
            idx += 2 if consumed_next else 1
            continue
        idx += 1

    if has_reedit:
        return None, [], "interactive `-c/--reedit-message` cannot be statically verified"

    if not messages:
        if has_amend and has_no_edit:
            try:
                messages.append(_git(target_root, ["log", "-1", "--format=%B", "HEAD"]).decode("utf-8"))
            except subprocess.CalledProcessError:
                return None, [], "could not read HEAD commit message for `--amend --no-edit`"
        else:
            return (
                None,
                [],
                "bare/interactive `git commit` without explicit `-m`/`-F`/`--trailer` cannot be verified",
            )

    return "\n\n".join(messages), extra_trailers, ""


def _verified_by_values(trailers: list[tuple[str, str]]) -> list[str]:
    return [v for k, v in trailers if k.casefold() == "verified-by" and v.strip()]


# ---- commit gate evaluation ----------------------------------------------


def evaluate_commit_gate(
    repo_root: Path,
    *,
    command: str,
    mode: GateMode | None = None,
    session_id: str = "default",
    command_cwd: Path | None = None,
    windows_shell: bool | None = False,
    cwd_known: bool = True,
    client: str = "claude",
) -> GateDecision:
    """Evaluate whether a shell command's ``git commit`` / ``gh`` label actions are allowed."""
    effective_mode = resolve_mode(mode)
    if effective_mode == "off":
        return GateDecision(allowed=True, exit_code=0, message="")

    shell_modes = (False, True) if windows_shell is None else (windows_shell,)

    # Mechanical block on Agent self-attaching `gate-change` PR label (no escape hatch).
    for use_windows in shell_modes:
        label_err = find_gate_change_label_attempt(command, windows_shell=use_windows)
        if label_err is not None:
            _append_gate_log(
                repo_root,
                {
                    "timestamp": _utc_now_iso(),
                    "event": "pretool-gate-change-label",
                    "mode": effective_mode,
                    "session_id": session_id,
                    "client": client,
                    "would_block": True,
                    "reason": label_err,
                    "command_preview": command[:160],
                },
            )
            if effective_mode == "observe":
                return GateDecision(
                    allowed=True,
                    exit_code=0,
                    message=f"[verify-gate:observe] would block: {label_err}.",
                )
            return GateDecision(
                allowed=False,
                exit_code=2,
                message=(
                    f"[verify-gate:enforce] blocked: {label_err}. "
                    "Only a human maintainer may apply the `gate-change` label on GitHub after review."
                ),
            )

    base_cwd = (command_cwd or repo_root).resolve() if cwd_known else Path(".")
    invocations = dict.fromkeys(
        invocation
        for use_windows in shell_modes
        for invocation in find_commit_invocations(command, base_cwd, windows_shell=use_windows)
    )
    if not invocations:
        return GateDecision(allowed=True, exit_code=0, message="")

    in_family_roots: list[Path] = []
    failures: list[tuple[Path, str]] = []
    saw_bypass_reason: str | None = None

    for inv in invocations:
        if not inv.target_dir.is_absolute():
            failures.append(
                (
                    repo_root,
                    "hook lacks the execution directory; use git -C <absolute-worktree> commit",
                )
            )
            continue
        target_root = _try_resolve_repo_root(inv.target_dir)
        if target_root is None:
            failures.append((inv.target_dir, "could not resolve the commit's target worktree"))
            continue
        family_root = _same_repo_family(target_root, repo_root)
        if family_root is None:
            # Target belongs to a different repository (e.g. dikw-web) — defer to its own hooks.
            continue
        in_family_roots.append(family_root)

        # Extract commit message & trailers to check both explicit bypasses and Verified-by.
        msg_text, extra_trailers, msg_err = _extract_commit_message(
            family_root, inv.sub_args, inv.heredoc_stdin, command_cwd=inv.command_cwd
        )
        skip_reason = extract_skip_reason(msg_text or command)
        if skip_reason is not None:
            saw_bypass_reason = skip_reason
            _append_gate_log(
                family_root,
                {
                    "timestamp": _utc_now_iso(),
                    "event": "commit-bypass",
                    "mode": effective_mode,
                    "session_id": session_id,
                    "client": client,
                    "would_block": False,
                    "skip_reason": skip_reason,
                },
            )
            continue

        trailers: list[tuple[str, str]] | None = None
        if msg_text is not None:
            trailers = _parse_trailers_via_git(family_root, msg_text, extra_trailers)
            if trailers is not None:
                vb_vals = _verified_by_values(trailers)
                none_bypass = next(
                    (m.group(1).strip() for v in vb_vals if (m := _VERIFIED_BY_NONE_RE.match(v))),
                    None,
                )
                if none_bypass is not None:
                    saw_bypass_reason = f"Verified-by: none - {none_bypass}"
                    _append_gate_log(
                        family_root,
                        {
                            "timestamp": _utc_now_iso(),
                            "event": "commit-bypass",
                            "mode": effective_mode,
                            "session_id": session_id,
                            "client": client,
                            "would_block": False,
                            "skip_reason": saw_bypass_reason,
                        },
                    )
                    continue

        if inv.preceded_by_mutator:
            failures.append(
                (
                    family_root,
                    "compound command runs another step before `git commit` that may "
                    "modify files; run `tools/check.py` and `git commit` in separate calls",
                )
            )
            continue

        check_staged = not (inv.commit_all or inv.preceded_by_full_stage)
        ok_stamp, reason_stamp = verify_stamp(family_root, check_staged_parity=check_staged)
        if not ok_stamp:
            if inv.preceded_by_selective_stage and "staged index differs" in reason_stamp:
                reason_stamp = (
                    f"{reason_stamp}; run `git add` in a separate command before `git commit` "
                    "so staged parity can be verified after staging"
                )
            failures.append((family_root, reason_stamp))
            continue

        ok_ev, reason_ev, ev_meta = verify_evidence_detailed(family_root)
        if not ok_ev:
            failures.append((family_root, reason_ev))
            continue

        if msg_text is None:
            failures.append((family_root, msg_err))
            continue
        if trailers is None:
            failures.append((family_root, "failed to parse commit trailers via `git interpret-trailers`"))
            continue

        expected_vb = str(ev_meta["verified_by"])
        expected_fp12 = str(ev_meta["fp12"])
        vb_vals = _verified_by_values(trailers)
        if not vb_vals:
            failures.append(
                (
                    family_root,
                    f"commit message missing `Verified-by: {expected_vb}` trailer "
                    "(use multi `-m` or `--trailer`)",
                )
            )
            continue
        if expected_vb not in vb_vals or not any(v.endswith(f",fp:{expected_fp12}") for v in vb_vals):
            failures.append(
                (
                    family_root,
                    f"commit `Verified-by` trailer ({vb_vals[-1]!r}) does not match "
                    f".verify/evidence.md ({expected_vb!r})",
                )
            )
            continue

    if not failures:
        for root in dict.fromkeys(in_family_roots):
            sess = _load_session(root, session_id, client=client)
            if sess.commit_blocks != 0:
                sess.commit_blocks = 0
                _save_session(root, sess)
        if saw_bypass_reason is not None and not in_family_roots:
            return GateDecision(allowed=True, exit_code=0, message="")
        if saw_bypass_reason is not None:
            return GateDecision(
                allowed=True,
                exit_code=0,
                message=f"[verify-gate:{effective_mode}] bypass accepted: {saw_bypass_reason}",
            )
        return GateDecision(allowed=True, exit_code=0, message="")

    target_root, reason = failures[0]
    state_root = _same_repo_family(target_root, repo_root) or repo_root
    entry: dict[str, Any] = {
        "timestamp": _utc_now_iso(),
        "event": "commit-gate",
        "mode": effective_mode,
        "session_id": session_id,
        "client": client,
        "target_repo": str(target_root),
        "would_block": True,
        "reason": reason,
        "command_preview": command[:160],
    }

    if effective_mode == "observe":
        _append_gate_log(state_root, entry)
        return GateDecision(
            allowed=True,
            exit_code=0,
            message=(
                f"[verify-gate:observe] would block commit: {reason}. "
                "Run `uv run python tools/check.py` and `dikw-core-verify` before committing "
                "(or add `Verified-by: none - <reason>` / `[skip-verify: <reason>]`)."
            ),
        )

    sess = _load_session(state_root, session_id, client=client)
    prior_blocks = sess.commit_blocks
    if prior_blocks >= MAX_SESSION_BLOCKS:
        sess.commit_blocks = 0
        _save_session(state_root, sess)
        entry["escape_hatch"] = True
        _append_gate_log(state_root, entry)
        return GateDecision(
            allowed=True,
            exit_code=0,
            message=(
                f"[verify-gate:enforce] escape hatch activated after {prior_blocks} prior "
                f"blocks in session {session_id!r}; allowing commit through ({reason})."
            ),
        )

    sess.commit_blocks = prior_blocks + 1
    _save_session(state_root, sess)
    _append_gate_log(state_root, entry)
    return GateDecision(
        allowed=False,
        exit_code=2,
        message=(
            f"[verify-gate:enforce] commit blocked ({prior_blocks + 1}/{MAX_SESSION_BLOCKS}): "
            f"{reason}. Run `uv run python tools/check.py` and `dikw-core-verify` first, "
            "or include `Verified-by: none - <reason>` / `[skip-verify: <reason>]`."
        ),
    )


# ---- PreToolUse attribution tagging & handlers ---------------------------


def _ensure_session_baseline(target_root: Path, session: SessionState, client: str) -> None:
    if not session.has_baseline:
        head_sha, digests = compute_tree_digests(target_root)
        session.has_baseline = True
        session.baseline_head_sha = head_sha
        session.baseline_digests = digests
        session.baseline_created_at = _utc_now_iso()
    if session.client == "unknown" and client != "unknown":
        session.client = client


def _tag_shell_command_attribution(
    repo_root: Path,
    *,
    command: str,
    command_cwd: Path,
    session_id: str,
    client: str,
    windows_shell: bool = False,
) -> None:
    windows_names = windows_shell or os.name == "nt"
    paired = _split_shell_segments_with_ops(command, windows_shell=windows_shell)
    if paired is None:
        family_root = _same_repo_family(command_cwd, repo_root)
        if family_root is not None:
            sess = _load_session(family_root, session_id, client=client)
            _ensure_session_baseline(family_root, sess, client)
            sess.ran_shell_mutator = True
            _save_session(family_root, sess)
        return

    cwd = command_cwd
    # Map each touched repo_family root -> whether any segment in it was a mutator.
    root_mutator: dict[Path, bool] = {}
    for _, seg in paired:
        cmd_name = _segment_command_name(seg, windows_names=windows_names)
        if cmd_name == "cd" and len(seg) >= 2:
            target = Path(seg[1])
            cwd = target if target.is_absolute() else (cwd / target)
            continue
        subcmd, git_dir, _, _ = _parse_git_segment(seg, cwd, windows_names=windows_names)
        eff_dir = git_dir if subcmd is not None else cwd
        family_root = _same_repo_family(eff_dir, repo_root)
        if family_root is None:
            continue
        is_mutator = not _is_readonly_shell_segment(seg, windows_names=windows_names)
        root_mutator[family_root] = root_mutator.get(family_root, False) or is_mutator

    for family_root, is_mutator in root_mutator.items():
        sess = _load_session(family_root, session_id, client=client)
        changed = not sess.has_baseline
        _ensure_session_baseline(family_root, sess, client)
        if is_mutator and not sess.ran_shell_mutator:
            sess.ran_shell_mutator = True
            changed = True
        if changed:
            _save_session(family_root, sess)


def _extract_edit_file_paths(tool_name: str, tool_input: dict[str, Any]) -> list[str]:
    paths: list[str] = []
    for key in ("Path", "TargetFile", "file_path", "notebook_path", "path"):
        val = tool_input.get(key)
        if isinstance(val, str) and val.strip():
            paths.append(val.strip())

    edits = tool_input.get("edits")
    if isinstance(edits, list):
        for item in edits:
            if isinstance(item, dict):
                for key in ("file_path", "Path", "TargetFile", "path"):
                    val = item.get(key)
                    if isinstance(val, str) and val.strip():
                        paths.append(val.strip())

    if tool_name == "apply_patch":
        for key in ("patch", "input", "diff", "command", "content"):
            raw_patch = tool_input.get(key)
            if isinstance(raw_patch, str) and raw_patch:
                for m in _PATCH_FILE_HEADER_RE.finditer(raw_patch):
                    paths.append(m.group(1).strip())
                for m in _UNIFIED_DIFF_HEADER_RE.finditer(raw_patch):
                    cand = m.group(1).strip()
                    if cand != "/dev/null":
                        paths.append(cand)
    return list(dict.fromkeys(paths))


def _tag_edit_tool_attribution(
    repo_root: Path,
    *,
    tool_name: str,
    tool_input: dict[str, Any],
    base_cwd: Path,
    session_id: str,
    client: str,
) -> None:
    raw_paths = _extract_edit_file_paths(tool_name, tool_input)
    if not raw_paths:
        return
    by_root: dict[Path, list[str]] = {}
    for raw in raw_paths:
        p = Path(raw)
        full = p if p.is_absolute() else (base_cwd / p)
        existing_parent = _nearest_existing_dir(full.parent)
        if existing_parent is None:
            continue
        family_root = _same_repo_family(existing_parent, repo_root)
        if family_root is None:
            continue
        try:
            rel = full.resolve().relative_to(family_root).as_posix()
        except ValueError:
            continue
        if _is_internal_path(rel):
            continue
        by_root.setdefault(family_root, []).append(rel)

    for family_root, rels in by_root.items():
        sess = _load_session(family_root, session_id, client=client)
        _ensure_session_baseline(family_root, sess, client)
        sess.touched_paths = sorted(set(sess.touched_paths).union(rels))
        _save_session(family_root, sess)


def _handle_session_start(repo_root: Path, client: str) -> int:
    try:
        raw = sys.stdin.read()
        payload: dict[str, Any] = {}
        if raw.strip():
            with contextlib.suppress(json.JSONDecodeError):
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    payload = parsed
        target_root = _resolve_hook_target_root(repo_root, payload)
        if target_root is None:
            return 0
        raw_sid = (
            payload.get("conversationId") or payload.get("session_id")
            if client == "antigravity"
            else payload.get("session_id")
        )
        session_id = str(raw_sid or "default")
        head_sha, digests = compute_tree_digests(target_root)
        sess = _load_session(target_root, session_id, client=client)
        sess.client = client
        sess.has_baseline = True
        sess.baseline_head_sha = head_sha
        sess.baseline_digests = digests
        sess.baseline_created_at = _utc_now_iso()
        sess.touched_paths = []
        sess.ran_shell_mutator = False
        sess.stop_blocks = 0
        _save_session(target_root, sess)
    except Exception as exc:
        print(f"verify-hook: {client}-session-start failed: {exc}", file=sys.stderr)
        return 1
    return 0


def _handle_pretool(repo_root: Path, mode: GateMode | None, client: str) -> int:
    raw = sys.stdin.read()
    if not raw.strip():
        return 0
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return 0
    if not isinstance(payload, dict):
        return 0

    if client == "antigravity":
        call = payload.get("toolCall")
        if not isinstance(call, dict):
            return 0
        tool_name = str(call.get("name") or "")
        tool_input = call.get("args")
        session_id = str(payload.get("conversationId") or payload.get("session_id") or "default")
        shell_tools = {"run_command"}
        edit_tools = {"write_file", "edit_file"}
    elif client == "codex":
        tool_name = str(payload.get("tool_name") or "")
        tool_input = payload.get("tool_input")
        session_id = str(payload.get("session_id") or "default")
        shell_tools = {"Bash", "exec_command", "shell_command"}
        edit_tools = {"apply_patch", "Edit", "Write"}
    else:
        tool_name = str(payload.get("tool_name") or "")
        tool_input = payload.get("tool_input")
        session_id = str(payload.get("session_id") or "default")
        shell_tools = {"Bash", "exec_command", "shell_command"}
        edit_tools = {"Edit", "MultiEdit", "Write", "NotebookEdit"}

    if not isinstance(tool_input, dict):
        return 0

    base = payload.get("cwd")
    base_cwd = Path(base) if isinstance(base, str) and base.strip() else repo_root

    # Edit tools: tag attribution only, always allow (empty stdout on Antigravity!).
    if tool_name in edit_tools:
        _tag_edit_tool_attribution(
            repo_root,
            tool_name=tool_name,
            tool_input=tool_input,
            base_cwd=base_cwd,
            session_id=session_id,
            client=client,
        )
        return 0

    if tool_name not in shell_tools:
        return 0

    command = (
        tool_input.get("CommandLine")
        if client == "antigravity"
        else (tool_input.get("command") or tool_input.get("cmd"))
    )
    if not isinstance(command, str) or not command.strip():
        return 0

    raw_cwd = tool_input.get("Cwd") if client == "antigravity" else tool_input.get("workdir")
    has_raw_cwd = isinstance(raw_cwd, str) and bool(raw_cwd.strip())
    if has_raw_cwd:
        raw_cwd_path = Path(str(raw_cwd))
        command_cwd = raw_cwd_path if raw_cwd_path.is_absolute() else (base_cwd / raw_cwd_path)
    else:
        command_cwd = base_cwd

    windows_shell: bool | None = False
    if client != "claude" and os.name == "nt":
        shell = tool_input.get("shell")
        if isinstance(shell, str) and shell.strip():
            windows_shell = Path(shell.strip()).stem.lower() not in {"bash", "sh", "zsh"}
        else:
            windows_shell = True if client == "antigravity" else None

    decision = evaluate_commit_gate(
        repo_root,
        command=command,
        mode=mode,
        session_id=session_id,
        command_cwd=command_cwd,
        windows_shell=windows_shell,
        cwd_known=client != "codex" or has_raw_cwd,
        client=client,
    )

    if decision.allowed:
        _tag_shell_command_attribution(
            repo_root,
            command=command,
            command_cwd=command_cwd,
            session_id=session_id,
            client=client,
            windows_shell=bool(windows_shell),
        )

    if client == "antigravity":
        # Antigravity CLI 1.5.12 iron rule: empty stdout defers/allows; `{}` denies!
        if not decision.allowed:
            print(json.dumps({"decision": "deny", "reason": decision.message}))
        elif decision.message:
            print(decision.message, file=sys.stderr)
        return 0
    if client == "codex" and not decision.allowed:
        print(
            json.dumps(
                {
                    "hookSpecificOutput": {
                        "hookEventName": "PreToolUse",
                        "permissionDecision": "deny",
                        "permissionDecisionReason": decision.message,
                    }
                }
            )
        )
        return 0
    if decision.message:
        print(decision.message, file=sys.stderr)
    return decision.exit_code


# ---- Stop gate -----------------------------------------------------------


def _stop_allow(client: str) -> int:
    if client == "antigravity":
        print(json.dumps({"decision": "allow"}))
    return 0


def _stop_block(client: str, reason: str) -> int:
    if client == "antigravity":
        print(json.dumps({"decision": "continue", "reason": reason}))
    else:
        # Claude Code & Codex Stop hooks require flat {"decision": "block", "reason": ...}
        print(json.dumps({"decision": "block", "reason": reason}))
    return 0


def _other_can_account_for_delta(sess: SessionState, other: SessionState) -> bool:
    """Return True iff ``other`` was active after ``sess``'s baseline (and any later shell mutator)."""
    other_ts = _parse_iso_timestamp(other.updated_at)
    if sess.has_baseline:
        base_ts = _parse_iso_timestamp(sess.baseline_created_at)
        if base_ts is not None and other_ts is not None and other_ts <= base_ts:
            return False
    if sess.ran_shell_mutator:
        self_ts = _parse_iso_timestamp(sess.updated_at)
        if self_ts is not None and other_ts is not None and other_ts < self_ts:
            return False
    return True


def _handle_stop_inner(repo_root: Path, mode: GateMode | None, client: str) -> int:
    effective_mode = resolve_mode(mode)
    if effective_mode == "off":
        return _stop_allow(client)

    raw = sys.stdin.read()
    payload: dict[str, Any] = {}
    if raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                payload = parsed
        except json.JSONDecodeError:
            return _stop_allow(client)

    if client == "antigravity":
        term = payload.get("terminationReason")
        if term is not None and term != "NO_TOOL_CALL":
            return _stop_allow(client)
        if payload.get("fullyIdle") is False:
            return _stop_allow(client)
    elif client == "claude" and payload.get("agent_type") == "reviewer":
        return _stop_allow(client)

    target_root = _resolve_hook_target_root(repo_root, payload)
    if target_root is None:
        return _stop_allow(client)

    raw_sid = (
        payload.get("conversationId") or payload.get("session_id")
        if client == "antigravity"
        else payload.get("session_id")
    )
    session_id = str(raw_sid or "default")

    head_sha, current_digests = compute_tree_digests(target_root)
    current_fp = _fingerprint_from_digests(head_sha, current_digests)
    snapshot = (head_sha, current_fp)
    sess = _load_session(target_root, session_id, client=client)
    others = _load_active_other_sessions(target_root, session_id)
    accountable_others = [o for o in others if _other_can_account_for_delta(sess, o)]

    other_touched: set[str] = set()
    for other in accountable_others:
        other_touched.update(other.touched_paths)
    other_touched -= set(sess.touched_paths)
    any_other_shell_mutator = any(other.ran_shell_mutator for other in accountable_others)

    is_readonly_verified_client = (
        not sess.touched_paths
        and not sess.ran_shell_mutator
        and client in _VERIFIED_EDIT_HOOK_CLIENTS
    )

    # Compute effective_delta attributed to this session.
    effective_delta: set[str]
    if is_readonly_verified_client:
        effective_delta = set()
    elif sess.has_baseline:
        if head_sha != sess.baseline_head_sha:
            # HEAD moved (e.g. a compliant `git commit` gated by PreToolUse).
            # Paths clean in the new HEAD are covered by that commit; only paths
            # still dirty in `current_digests` differing from baseline need Stop proof.
            raw_delta = {
                p for p in current_digests if current_digests[p] != sess.baseline_digests.get(p)
            }
        else:
            # HEAD unchanged: compare union of keys so removals of baseline WIP files
            # are also detected even when `current_digests` becomes empty.
            all_keys = current_digests.keys() | sess.baseline_digests.keys()
            raw_delta = {
                p for p in all_keys if current_digests.get(p) != sess.baseline_digests.get(p)
            }
        rem = raw_delta - other_touched
        if rem and not sess.touched_paths and not sess.ran_shell_mutator and any_other_shell_mutator:
            effective_delta = set()
        else:
            effective_delta = rem
    elif sess.ran_shell_mutator or client not in _VERIFIED_EDIT_HOOK_CLIENTS:
        # Missing SessionStart baseline: fail closed on unattributed dirty files for
        # shell mutators and clients like Codex where `apply_patch` may bypass PreToolUse.
        effective_delta = set(current_digests.keys()) - other_touched
    else:
        effective_delta = set(sess.touched_paths) & set(current_digests.keys())

    # Zero effective delta -> refresh baseline atomically and allow.
    if not effective_delta:
        sess.client = client
        sess.has_baseline = True
        sess.baseline_head_sha = head_sha
        sess.baseline_digests = current_digests
        sess.baseline_created_at = _utc_now_iso()
        sess.touched_paths = []
        sess.ran_shell_mutator = False
        sess.stop_blocks = 0
        _save_session(target_root, sess)
        return _stop_allow(client)

    # New user turn resets stop_blocks counter.
    cont_key = "continuationActive" if client == "antigravity" else "stop_hook_active"
    if payload.get(cont_key) is False:
        sess.stop_blocks = 0

    stamp_ok, stamp_reason = verify_stamp(
        target_root, check_staged_parity=False, snapshot=snapshot
    )
    ev_ok, ev_reason = verify_evidence(target_root, snapshot=snapshot)
    if stamp_ok and ev_ok:
        post_head, post_digests = compute_tree_digests(target_root)
        if (post_head, _fingerprint_from_digests(post_head, post_digests)) == snapshot:
            sess.client = client
            sess.has_baseline = True
            sess.baseline_head_sha = head_sha
            sess.baseline_digests = current_digests
            sess.baseline_created_at = _utc_now_iso()
            sess.touched_paths = []
            sess.ran_shell_mutator = False
            sess.stop_blocks = 0
            _save_session(target_root, sess)
            _append_gate_log(
                target_root,
                {
                    "timestamp": _utc_now_iso(),
                    "event": "stop-pass",
                    "mode": effective_mode,
                    "session_id": session_id,
                    "client": client,
                },
            )
            return _stop_allow(client)
        stamp_ok = False
        stamp_reason = "working tree changed during Stop verification; re-run dikw-core-verify"

    blocked_ok, _ = verify_stop_blocked(target_root, snapshot=snapshot)
    if blocked_ok:
        post_head, post_digests = compute_tree_digests(target_root)
        if (post_head, _fingerprint_from_digests(post_head, post_digests)) == snapshot:
            sess.stop_blocks = 0
            _save_session(target_root, sess)
            _append_gate_log(
                target_root,
                {
                    "timestamp": _utc_now_iso(),
                    "event": "stop-blocked-escalation",
                    "mode": effective_mode,
                    "session_id": session_id,
                    "client": client,
                },
            )
            return _stop_allow(client)
        stamp_ok = False
        stamp_reason = "working tree changed during Stop escalation check"

    reasons: list[str] = []
    if not stamp_ok:
        reasons.append(stamp_reason)
    if not ev_ok:
        reasons.append(ev_reason)
    delta_preview = ", ".join(sorted(effective_delta)[:5])
    if len(effective_delta) > 5:
        delta_preview += f" (+{len(effective_delta) - 5} more)"
    summary = "; ".join(reasons)

    _append_gate_log(
        target_root,
        {
            "timestamp": _utc_now_iso(),
            "event": "stop-gate",
            "mode": effective_mode,
            "session_id": session_id,
            "client": client,
            "would_block": True,
            "reasons": reasons,
            "delta_preview": delta_preview,
        },
    )

    if effective_mode == "observe":
        print(
            f"[verify-stop:observe] would block stop ({delta_preview}): {summary}",
            file=sys.stderr,
        )
        return _stop_allow(client)

    if sess.stop_blocks >= MAX_STOP_BLOCKS:
        saved = _write_needs_human(
            target_root,
            head_sha=head_sha,
            fingerprint=current_fp,
            reasons=reasons,
            effective_delta=effective_delta,
        )
        sess.stop_blocks = 0
        _save_session(target_root, sess)
        _append_gate_log(
            target_root,
            {
                "timestamp": _utc_now_iso(),
                "event": "stop-circuit-breaker" if saved else "stop-circuit-breaker-write-failed",
                "mode": effective_mode,
                "session_id": session_id,
                "client": client,
                "needs_human_saved": saved,
            },
        )
        if saved:
            print(
                f"[verify-stop:enforce] circuit breaker tripped after {MAX_STOP_BLOCKS} blocks; "
                "wrote .verify/NEEDS-HUMAN.md and allowing stop.",
                file=sys.stderr,
            )
        else:
            print(
                f"[verify-stop:enforce] circuit breaker tripped after {MAX_STOP_BLOCKS} blocks; "
                "FAILED to save .verify/NEEDS-HUMAN.md (allowing stop fail-open).",
                file=sys.stderr,
            )
        return _stop_allow(client)

    sess.stop_blocks += 1
    _save_session(target_root, sess)
    msg = (
        f"[verify-stop:enforce] stop blocked ({sess.stop_blocks}/{MAX_STOP_BLOCKS}) for unverified "
        f"changes ({delta_preview}): {summary}. Complete `dikw-core-verify` (`uv run python "
        "tools/check.py`, `triggers`, `.verify/evidence.md` with `VERDICT: PASS`) or escalate via "
        "`VERDICT: BLOCKED` + `.verify/NEEDS-HUMAN.md`."
    )
    return _stop_block(client, msg)


def _handle_stop(repo_root: Path, mode: GateMode | None, client: str) -> int:
    try:
        return _handle_stop_inner(repo_root, mode, client)
    except BaseException as exc:
        _append_gate_log(
            repo_root,
            {
                "timestamp": _utc_now_iso(),
                "event": "stop-error-failopen",
                "client": client,
                "error": f"{type(exc).__name__}: {exc}",
            },
        )
        return _stop_allow(client)


# ---- CI gate-integrity check ---------------------------------------------


def _resolve_commit_range_base(repo_root: Path, base_sha: str, head_sha: str) -> str:
    """Resolve the merge-base matching ``git diff base_sha...head_sha`` content comparisons."""
    try:
        mb = _git(repo_root, ["merge-base", base_sha, head_sha]).decode("utf-8").strip()
        if mb:
            return mb
    except subprocess.CalledProcessError:
        pass
    return base_sha


def evaluate_ci_gate_check(
    repo_root: Path,
    *,
    base_sha: str,
    head_sha: str,
    pr_author: str = "",
    head_ref: str = "",
    head_repo: str = "",
    base_repo: str = "",
    has_gate_change_label: bool = False,
) -> tuple[bool, list[str], list[str]]:
    """Run PR-level gate-integrity & commit-trailer checks strictly from git objects."""
    changed_paths = _collect_commit_range_changed_paths(repo_root, base_sha, head_sha)
    comparison_base = _resolve_commit_range_base(repo_root, base_sha, head_sha)
    failures: list[str] = []
    notes: list[str] = []

    gate_touched = detect_gate_touches(
        repo_root, comparison_base, changed_paths, head_ref=head_sha
    )
    violations, _ = scan_test_integrity(
        repo_root, comparison_base, changed_paths, head_ref=head_sha
    )

    if gate_touched and not has_gate_change_label:
        failures.append(
            "PR modifies locked verification-gate files without the `gate-change` label: "
            + ", ".join(gate_touched)
        )
    if violations and not has_gate_change_label:
        sample_list = ", ".join(f"{v.path}:{v.line} ({v.kind})" for v in violations[:5])
        failures.append(
            "PR adds unannotated test skip/xfail without `# verify: allow-skip - <reason>` "
            f"or `gate-change` label: {sample_list}"
        )

    same_repo = (not head_repo and not base_repo) or (
        bool(head_repo) and head_repo.casefold() == base_repo.casefold()
    )
    is_dependabot = same_repo and pr_author in {"dependabot[bot]", "app/dependabot"}
    is_docker_bump = (
        same_repo
        and pr_author in {"github-actions[bot]", "app/github-actions"}
        and bool(_DOCKER_RELEASE_BRANCH_RE.fullmatch(head_ref))
        and (set(changed_paths) == {"examples/docker/Dockerfile"})
    )

    if is_dependabot:
        notes.append("Exempted per-commit Verified-by trailer check for dependabot[bot].")
    elif is_docker_bump:
        notes.append(
            f"Exempted per-commit Verified-by trailer check for scoped release branch {head_ref!r} "
            "(examples/docker/Dockerfile only)."
        )
    else:
        raw_commits = _git(repo_root, ["rev-list", "--no-merges", f"{base_sha}..{head_sha}"])
        commits = [line.strip() for line in raw_commits.decode("utf-8").splitlines() if line.strip()]
        for sha in commits:
            msg = _git(repo_root, ["log", "-1", "--format=%B", sha]).decode("utf-8", errors="replace")
            if extract_skip_reason(msg) is not None:
                continue
            trailers = _parse_trailers_via_git(repo_root, msg, [])
            vb_vals = _verified_by_values(trailers) if trailers is not None else []
            if not vb_vals:
                subject = msg.splitlines()[0] if msg.splitlines() else "(empty)"
                failures.append(
                    f"commit {sha[:12]} ({subject!r}) missing `Verified-by:` trailer "
                    "(or `[skip-verify: <reason>]`)"
                )

    return (not failures), failures, notes


# ---- CLI entrypoint ------------------------------------------------------


def _print_trigger_report(report: TriggerReport, *, as_json: bool, blocked: bool) -> None:
    if as_json:
        payload = {
            "head_sha": report.head_sha,
            "tree_fingerprint": report.tree_fingerprint,
            "fp12": report.fp12,
            "proof_dir": report.proof_dir,
            "base_sha": report.base_sha,
            "changed_paths": list(report.changed_paths),
            "triggered_checks": [
                {
                    "id": c.id,
                    "check": c.check,
                    "why": c.why,
                    "matched_paths": list(c.matched_paths),
                }
                for c in report.triggered_checks
            ],
            "gate_touched": bool(report.gate_touched_paths),
            "gate_touched_paths": list(report.gate_touched_paths),
            "test_violations": [
                {"path": v.path, "line": v.line, "kind": v.kind} for v in report.test_violations
            ],
            "new_allow_skips": [
                {"path": s.path, "line": s.line, "kind": s.kind, "reason": s.allow_reason}
                for s in report.new_allow_skips
            ],
            "bootstrap_fallback": report.bootstrap_fallback,
            "warnings": list(report.warnings),
            "blocked": blocked,
        }
        print(json.dumps(payload, indent=2))
        return

    for warn in report.warnings:
        print(f"[WARN] {warn}", file=sys.stderr)

    print(f"HEAD-SHA: {report.head_sha}")
    print(f"TREE-FINGERPRINT: {report.tree_fingerprint}")
    print(f"PROOF-DIR: {report.proof_dir}")
    print(f"BASE-SHA: {report.base_sha}")
    print(f"CHANGED-FILES: {len(report.changed_paths)}")
    print("TRIGGERED-CHECKS:")
    if not report.triggered_checks and not report.gate_touched_paths:
        print("  (none)")
    for chk in report.triggered_checks:
        print(f"  - {chk.id} ({len(chk.matched_paths)} file(s)): {chk.check}")
    if report.gate_touched_paths:
        print(
            "  - gate-machinery: locked verification-gate paths modified -> "
            + ", ".join(report.gate_touched_paths)
        )
    if report.new_allow_skips:
        print("NEW-ALLOW-SKIPS (must disclose in NOT-CHECKED):")
        for skip in report.new_allow_skips:
            print(f"  - {skip.path}:{skip.line} ({skip.kind}) - {skip.allow_reason}")
    if report.test_violations:
        print("TEST-INTEGRITY-VIOLATIONS:", file=sys.stderr)
        for v in report.test_violations:
            print(f"  - {v.path}:{v.line}: unannotated {v.kind}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="repository root (defaults to parent of tools/)",
    )
    parser.add_argument(
        "--mode",
        choices=("off", "observe", "enforce"),
        default=None,
        help=f"override {ENV_MODE_VAR} (default: {DEFAULT_MODE})",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("claude-session-start", help="Claude Code SessionStart baseline initializer")
    sub.add_parser("codex-session-start", help="Codex SessionStart baseline initializer")
    sub.add_parser("antigravity-session-start", help="Antigravity SessionStart baseline initializer")

    sub.add_parser("claude-pretool", help="Claude Code PreToolUse hook handler")
    sub.add_parser("codex-pretool", help="Codex PreToolUse hook handler")
    sub.add_parser("antigravity-pretool", help="Antigravity PreToolUse hook handler")

    sub.add_parser("claude-stop", help="Claude Code Stop verification gate")
    sub.add_parser("codex-stop", help="Codex Stop verification gate")
    sub.add_parser("antigravity-stop", help="Antigravity Stop verification gate")

    sub.add_parser("fingerprint", help="print current HEAD and tree fingerprint as JSON")
    stamp_p = sub.add_parser("stamp", help="record a fresh verification stamp")
    stamp_p.add_argument("--stage", action="append", default=[])
    stamp_p.add_argument("--expect-head", default=None)
    stamp_p.add_argument("--expect-fingerprint", default=None)
    sub.add_parser("check", help="read-only check of current verification stamp status")

    trig_p = sub.add_parser("triggers", help="evaluate triggered checks and locked gate touches")
    trig_p.add_argument("--base", default=None, help="explicit base ref for diffing")
    trig_p.add_argument(
        "--allow-gate-change",
        action="store_true",
        help="acknowledge authorized changes to locked gate-machinery paths",
    )
    trig_p.add_argument("--json", action="store_true", dest="as_json", help="output JSON report")

    ev_p = sub.add_parser("evidence-check", help="validate .verify/evidence.md against current tree")
    ev_p.add_argument("--base", default=None, help="explicit base ref for diffing")

    ci_p = sub.add_parser("ci-gate-check", help="PR-level CI gate integrity and trailer check")
    ci_p.add_argument("--base-sha", required=True)
    ci_p.add_argument("--head-sha", required=True)
    ci_p.add_argument("--pr-author", default="")
    ci_p.add_argument("--head-ref", default="")
    ci_p.add_argument("--head-repo", default="")
    ci_p.add_argument("--base-repo", default="")
    ci_p.add_argument("--has-gate-change-label", action="store_true")

    args = parser.parse_args(argv)
    repo_root: Path = args.repo_root.resolve()

    if args.cmd in {"claude-session-start", "codex-session-start", "antigravity-session-start"}:
        return _handle_session_start(repo_root, args.cmd.removesuffix("-session-start"))
    if args.cmd in {"claude-pretool", "codex-pretool", "antigravity-pretool"}:
        return _handle_pretool(repo_root, args.mode, args.cmd.removesuffix("-pretool"))
    if args.cmd in {"claude-stop", "codex-stop", "antigravity-stop"}:
        return _handle_stop(repo_root, args.mode, args.cmd.removesuffix("-stop"))
    if args.cmd == "fingerprint":
        head_sha, fp = compute_tree_fingerprint(repo_root)
        print(json.dumps({"head_sha": head_sha, "tree_fingerprint": fp}))
        return 0
    if args.cmd == "stamp":
        stages = list(args.stage) if args.stage else ["check"]
        stamped = write_stamp(
            repo_root,
            stages=stages,
            expected_head_sha=args.expect_head,
            expected_fingerprint=args.expect_fingerprint,
        )
        if stamped is None:
            print(
                "verify-hook: working tree changed while checks ran; stamp NOT recorded.",
                file=sys.stderr,
            )
            return 1
        print("verify-hook: stamp recorded.")
        return 0
    if args.cmd == "check":
        ok, reason = verify_stamp(repo_root)
        if ok:
            print("verify-hook: stamp is valid.")
            return 0
        print(f"verify-hook: {reason}", file=sys.stderr)
        return 1
    if args.cmd == "triggers":
        try:
            report = evaluate_triggers(repo_root, explicit_base=args.base)
        except ValueError as exc:
            print(f"verify-hook: {exc}", file=sys.stderr)
            return 1
        gate_blocked = bool(report.gate_touched_paths) and not args.allow_gate_change
        blocked = gate_blocked or bool(report.test_violations)
        _print_trigger_report(report, as_json=args.as_json, blocked=blocked)
        if gate_blocked:
            print(
                "verify-hook: locked gate paths modified without `--allow-gate-change`: "
                + ", ".join(report.gate_touched_paths),
                file=sys.stderr,
            )
        return 1 if blocked else 0
    if args.cmd == "evidence-check":
        ok, reason = verify_evidence(repo_root, explicit_base=args.base)
        if ok:
            print("verify-hook: evidence is valid.")
            return 0
        print(f"verify-hook: {reason}", file=sys.stderr)
        return 1
    if args.cmd == "ci-gate-check":
        try:
            ok, failures, notes = evaluate_ci_gate_check(
                repo_root,
                base_sha=args.base_sha,
                head_sha=args.head_sha,
                pr_author=args.pr_author,
                head_ref=args.head_ref,
                head_repo=args.head_repo,
                base_repo=args.base_repo,
                has_gate_change_label=args.has_gate_change_label,
            )
        except (ValueError, subprocess.CalledProcessError) as exc:
            print(f"ci-gate-check: {exc}", file=sys.stderr)
            return 1
        for note in notes:
            print(f"[INFO] {note}")
        if ok:
            print("ci-gate-check: OK")
            return 0
        for fail in failures:
            print(f"[FAIL] {fail}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
