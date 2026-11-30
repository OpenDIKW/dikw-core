"""Tests for ``tools/verify_hook.py`` — verification gate engine, triggers & CI check.

Covers:
  * command detection (``git commit`` vs non-commit commands, chained commands,
    multiline newline-separated commands, quoted strings)
  * ``[skip-verify: <reason>]`` and ``Verified-by: none - <reason>`` bypasses
  * stamp write / fingerprint invariance across ``git add`` (including renames),
    rejection of mid-run mutations, partial-staging mismatch detection, and
    invalidation on post-check edits or new commits
  * same-repo-family worktree resolution (``git-common-dir``) & cross-repo isolation
  * read-only ``check`` CLI subcommand (never mutates session/log state)
  * gate modes: ``off``, ``observe``, ``enforce`` + commit escape hatch + 3-round Stop fuse
  * dual-workspace, Swarm concurrency, human IDE concurrent edits vs Codex raw_delta fallback,
    pre-existing WIP + compliant commit baseline refresh, nested ``.worktrees/``
  * ``PreToolUse`` cross-directory commit gating, ``gh`` ``gate-change`` self-labeling block,
    and Antigravity empty-stdout allow iron rule
  * ``triggers`` base-merged ``checks.json`` anti-weakening, locked gate paths,
    ``pyproject.toml`` ``[tool.pytest.ini_options]``, AST test integrity & ``<fp12>`` freshness
  * commit message & trailer extraction (Claude heredoc, multi-``-m``, ``--trailer``,
    ``-F``, inline heredoc ``-F -``, ``--amend --no-edit``, dynamic/bare fail-closed,
    Windows PowerShell pre-``shlex`` newline unescaping)
  * ``ci-gate-check`` PR speed bump & scoped ``dependabot[bot]`` / Docker release exemptions
"""

from __future__ import annotations

import importlib.util
import io
import json
import os
import shlex
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _scrub_git_repo_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent inherited Git hook env vars from redirecting temp-repo calls."""
    for var in (
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_OBJECT_DIRECTORY",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_COMMON_DIR",
        "GIT_PREFIX",
    ):
        monkeypatch.delenv(var, raising=False)


def _load_module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "verify_hook", REPO_ROOT / "tools" / "verify_hook.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["verify_hook"] = mod
    spec.loader.exec_module(mod)
    return mod


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _init_git_repo(tmp_path: Path, name: str = "repo", *, default_branch: str = "main") -> Path:
    repo = tmp_path / name
    repo.mkdir()
    subprocess.run(["git", "init", "-q", "-b", default_branch], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=repo, check=True)
    subprocess.run(["git", "config", "commit.gpgSign", "false"], cwd=repo, check=True)
    subprocess.run(["git", "config", "tag.gpgSign", "false"], cwd=repo, check=True)
    subprocess.run(["git", "config", "core.hooksPath", os.devnull], cwd=repo, check=True)
    (repo / "hello.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "hello.py"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "initial"], cwd=repo, check=True)
    return repo


def _add_worktree(repo: Path, wt_path: Path, branch: str) -> Path:
    subprocess.run(
        ["git", "worktree", "add", "-q", "-b", branch, str(wt_path)],
        cwd=repo,
        check=True,
    )
    return wt_path


def _write_checks_json(repo: Path, checks: list[dict[str, Any]], *, commit: bool = False) -> Path:
    path = repo / ".harness" / "verify" / "checks.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"checks": checks}, indent=2) + "\n", encoding="utf-8")
    if commit:
        subprocess.run(["git", "add", ".harness/verify/checks.json"], cwd=repo, check=True)
        subprocess.run(
            [
                "git",
                "commit",
                "-q",
                "-m",
                "chore: add checks\n\nVerified-by: test,fp:000000000000",
            ],
            cwd=repo,
            check=True,
        )
    return path


def _write_valid_verification(
    vh: Any,
    repo: Path,
    *,
    stages: list[str] | None = None,
    triggered_ids: list[str] | None = None,
    gate_change: str = "none",
    not_checked: str = "none",
    verdict: str = "PASS",
    with_proof: bool = True,
    tests_line: str = "tools/check.py passed (10 passed, 0 failed)",
) -> tuple[str, str]:
    """Write matching stamp, proof file, and evidence.md; return ``(fp12, verified_by)``."""
    vh.write_stamp(repo, stages=stages or ["ruff", "mypy", "pytest"])
    head_sha, fp = vh.compute_tree_fingerprint(repo)
    fp12 = fp[:12]
    verified_by = f"dikw-core-verify,fp:{fp12}"

    e2e_line = "none"
    if with_proof:
        proof_file = repo / ".verify" / "proof" / fp12 / "check.log"
        proof_file.parent.mkdir(parents=True, exist_ok=True)
        proof_file.write_text("ok\n", encoding="utf-8")
        e2e_line = f"`.verify/proof/{fp12}/check.log`"

    if triggered_ids is None:
        report = vh.evaluate_triggers(repo)
        ids = [c.id for c in report.triggered_checks]
        if report.gate_touched_paths:
            ids.append("gate-machinery")
    else:
        ids = list(triggered_ids)

    triggered_block = (
        "\n".join(f"- {cid}: PASS" for cid in ids) if ids else "- none: PASS"
    )
    ev_path = repo / ".verify" / "evidence.md"
    ev_path.parent.mkdir(parents=True, exist_ok=True)
    ev_path.write_text(
        f"VERDICT: {verdict}\n"
        f"HEAD-SHA: {head_sha}\n"
        f"TREE-FINGERPRINT: {fp}\n"
        f"TESTS: {tests_line}\n"
        f"TRIGGERED:\n{triggered_block}\n"
        f"GATE-CHANGE: {gate_change}\n"
        f"E2E: {e2e_line}\n"
        f"NOT-CHECKED: {not_checked}\n"
        f"VERIFIED-BY: {verified_by}\n",
        encoding="utf-8",
    )
    return fp12, verified_by


# ---- command detection --------------------------------------------------


@pytest.mark.parametrize(
    "cmd",
    [
        "git commit -m 'feat: add thing'",
        "git add . && git commit -m 'feat: add thing'",
        "git add .\ngit commit -m 'multiline command'",
        "git add .\n\ngit commit -m 'double newline'",
        "git status # inspect changes\ngit commit -m 'after comment'",
        "git -C /some/path commit --amend --no-edit",
        "FOO=1 git commit -m 'msg'",
        "echo ok; git commit -m 'msg'",
    ],
)
def test_is_git_commit_command_matches_real_commits(cmd: str) -> None:
    vh = _load_module()
    assert vh.is_git_commit_command(cmd) is True


@pytest.mark.parametrize(
    "cmd",
    [
        "git status",
        "git log -n 5",
        "git diff --stat",
        "uv run python tools/check.py",
        "echo 'git commit -m fake'",
        "echo 'line1\ngit commit -m quoted'",
        "pytest tests/test_verify_hook.py",
        "git show HEAD",
        "git commit --dry-run",
        "git commit --short",
        "git commit --porcelain",
        "git commit --porcelain=v2",
        "git commit --long",
        "git commit -z",
        "git commit --null",
        "git commit -h",
        "git commit --help",
    ],
)
def test_is_git_commit_command_ignores_non_commits(cmd: str) -> None:
    vh = _load_module()
    assert vh.is_git_commit_command(cmd) is False


@pytest.mark.parametrize(
    "cmd",
    [
        'git commit -m "--dry-run"',
        "git commit --message --dry-run",
        'git commit -m"--short"',
        "git commit --dry-run --no-dry-run -m 'real commit'",
        "git commit --short --no-short -m 'negated short'",
        "git commit --porcelain --no-porcelain -m 'negated porcelain'",
        "git commit --long --no-long -m 'negated long'",
        "git commit -z --no-null -m 'negated null'",
        "git commit -Sabc123h -m 'signing key containing h'",
        "git commit -uall -m 'untracked mode with a'",
        "git commit -m 'flag as path' -- --dry-run",
    ],
)
def test_dry_run_lookalikes_are_still_gated(tmp_path: Path, cmd: str) -> None:
    vh = _load_module()
    repo = _init_git_repo(tmp_path)
    (repo / "hello.py").write_text("x = 2\n", encoding="utf-8")

    assert vh.is_git_commit_command(cmd) is True
    decision = vh.evaluate_commit_gate(
        repo, command=cmd, mode="enforce", session_id=f"s-lookalike-{cmd}"
    )
    assert decision.allowed is False
    assert decision.exit_code == 2


def test_read_only_commit_preview_allowed_without_stamp_or_state_mutation(tmp_path: Path) -> None:
    vh = _load_module()
    repo = _init_git_repo(tmp_path)
    (repo / "hello.py").write_text("x = 2\n", encoding="utf-8")

    for cmd in (
        "git commit --dry-run",
        "git commit --short",
        "git commit --short --no-dry-run",
        "git commit --porcelain",
        "git commit -z",
        "git commit --null",
        "git commit --help",
    ):
        decision = vh.evaluate_commit_gate(
            repo, command=cmd, mode="enforce", session_id="s-dry-run"
        )
        assert decision.allowed is True, cmd
        assert decision.exit_code == 0

    assert not (repo / ".verify" / "sessions").exists()


def test_extract_skip_reason() -> None:
    vh = _load_module()
    assert (
        vh.extract_skip_reason("git commit -m 'docs: fix typo [skip-verify: comment only]'")
        == "comment only"
    )
    assert vh.extract_skip_reason("git commit -m 'docs: fix typo [skip-verify: ]'") is None
    assert vh.extract_skip_reason("git commit -m 'feat: normal commit'") is None


# ---- fingerprint & stamp lifecycle --------------------------------------


def test_stamp_survives_git_add_and_invalidates_on_edit(tmp_path: Path) -> None:
    vh = _load_module()
    repo = _init_git_repo(tmp_path)

    (repo / "hello.py").write_text("x = 2\n", encoding="utf-8")
    (repo / "new_file.py").write_text("y = 3\n", encoding="utf-8")

    stamp = vh.write_stamp(repo, stages=["ruff", "mypy", "pytest"])
    assert stamp is not None
    assert (repo / ".verify" / ".verify-stamp.json").is_file()
    assert vh.verify_stamp(repo)[0] is True
    assert stamp["stages"] == ["ruff", "mypy", "pytest"]

    subprocess.run(["git", "add", "hello.py", "new_file.py"], cwd=repo, check=True)
    ok, reason = vh.verify_stamp(repo)
    assert ok is True, reason

    (repo / "hello.py").write_text("x = 999\n", encoding="utf-8")
    ok, reason = vh.verify_stamp(repo)
    assert ok is False
    assert "stale" in reason.lower()


def test_stamp_survives_staged_rename(tmp_path: Path) -> None:
    vh = _load_module()
    repo = _init_git_repo(tmp_path)

    (repo / "hello.py").rename(repo / "renamed.py")
    assert vh.write_stamp(repo, stages=["ruff"]) is not None

    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    ok, reason = vh.verify_stamp(repo)
    assert ok is True, reason


def test_stamp_rejects_mid_run_tree_change(tmp_path: Path) -> None:
    vh = _load_module()
    repo = _init_git_repo(tmp_path)
    (repo / "hello.py").write_text("x = 2\n", encoding="utf-8")
    before_head, before_fp = vh.compute_tree_fingerprint(repo)

    (repo / "hello.py").write_text("x = 3\n", encoding="utf-8")
    stamped = vh.write_stamp(
        repo,
        stages=["ruff"],
        expected_head_sha=before_head,
        expected_fingerprint=before_fp,
    )
    assert stamped is None
    assert vh.verify_stamp(repo)[0] is False


def test_partially_staged_file_rejected_on_plain_commit(tmp_path: Path) -> None:
    vh = _load_module()
    repo = _init_git_repo(tmp_path)

    (repo / "hello.py").write_text("x = 2\n", encoding="utf-8")
    subprocess.run(["git", "add", "hello.py"], cwd=repo, check=True)
    (repo / "hello.py").write_text("x = 3\n", encoding="utf-8")
    _, vb = _write_valid_verification(vh, repo)

    sub = repo / "sub"
    sub.mkdir()
    tr = f"--trailer 'Verified-by: {vb}'"
    for cmd in (
        f"git commit -m 'partial' {tr}",
        f'git commit -m"add tests" {tr}',
        f"git add README.md && git commit -m 'selective add' {tr}",
        f"git commit -i -m 'include' {tr} -- hello.py",
        f"git commit --include -m 'include long' {tr} hello.py",
        f"git commit --incl -m 'abbreviated include' {tr} hello.py",
        f"git commit -p -m 'patch' {tr} -- hello.py",
        f"git commit --patch --no-interactive -m 'patch beats no-interactive' {tr} hello.py",
        f"git commit --pathspec-from-file=paths.txt -m 'file pathspec' {tr}",
        f"git commit --pathspec-from-file paths.txt -m 'file pathspec sep' {tr}",
        f"git commit -Skeya -m 'attached signing key with a' {tr}",
        f"git commit -uall -m 'attached untracked mode with a' {tr}",
        f"git commit -m 'stdin redir' {tr} < /dev/null",
        f"git commit -m 'var pathspec' {tr} $OPTIONAL_PATH",
        f"git commit -m 'var after dd' {tr} -- $OPTIONAL_PATH",
        f"git commit -m 'cmd subst pathspec' {tr} $(echo)",
        f"git commit -m 'var before literal' {tr} $EXTRA_FLAGS hello.py",
        f"cd sub && git add . && git commit -m 'subdir dot add' {tr}",
        f"git add -p . && git commit -m 'patch dot add' {tr}",
        f"git add --dry . && git commit -m 'abbreviated dry add' {tr}",
        f"git diff --cached --quiet && git add .; git commit -m 'conditional add then semi' {tr}",
        f"git add . ; git commit -m 'unconditional commit after add' {tr}",
        f"git status || git add . && git commit -m 'or-skipped add' {tr}",
        f"git status ||\ngit add . && git commit -m 'or-newline skipped add' {tr}",
        f"GIT_INDEX_FILE=/tmp/other git add . && git commit -m 'different index file' {tr}",
        f"git add . && git add --ch=+x hello.py && git commit -m 'abbreviated chmod after add' {tr}",
    ):
        d_plain = vh.evaluate_commit_gate(
            repo, command=cmd, mode="enforce", session_id=f"s-partial-{cmd}"
        )
        assert d_plain.allowed is False, cmd
        assert "staged index differs" in d_plain.message

    for cmd in (
        f"git add --force . && git commit -m 'force dot add' {tr}",
        f"git add -f . && git commit -m 'short force dot add' {tr}",
    ):
        d_force = vh.evaluate_commit_gate(
            repo, command=cmd, mode="enforce", session_id=f"s-force-{cmd}"
        )
        assert d_force.allowed is False, cmd
        assert "separate calls" in d_force.message

    d_sub_cwd = vh.evaluate_commit_gate(
        repo,
        command=f"git add . && git commit -m 'sub cwd' {tr}",
        mode="enforce",
        session_id="s-partial-sub-cwd",
        command_cwd=sub,
    )
    assert d_sub_cwd.allowed is False
    assert "staged index differs" in d_sub_cwd.message

    for cmd in (
        f"git commit -am 'all' {tr}",
        f"git commit --gpg-sign -a -m 'signed all' {tr}",
        f"git add -A && git commit -m 'full stage then commit' {tr}",
        f"git add . && git commit -m 'root dot add then commit' {tr}",
        f"git add . &&\ngit commit -m 'root dot add newline continuation' {tr}",
        f"git add -- . && git commit -m 'root dd dot add then commit' {tr}",
        f"git commit --only -m 'only' {tr} -- hello.py",
        f"git commit -o -m 'short only' {tr} hello.py",
        f"git commit -m 'path' {tr} -- hello.py",
        f"git commit -m 'path positional' {tr} hello.py",
    ):
        d_all = vh.evaluate_commit_gate(
            repo, command=cmd, mode="enforce", session_id=f"s-partial-ok-{cmd}"
        )
        assert d_all.allowed is True, f"{cmd} -> {d_all.message}"


def test_compound_command_with_mutator_or_redirect_before_commit_is_blocked(tmp_path: Path) -> None:
    vh = _load_module()
    repo = _init_git_repo(tmp_path)
    (repo / "hello.py").write_text("x = 2\n", encoding="utf-8")
    _, vb = _write_valid_verification(vh, repo)

    for cmd in (
        f"ruff format . && git add . && git commit -m 'formatted' --trailer 'Verified-by: {vb}'",
        f"printf 'x = 999\\n' > hello.py && git add . && git commit -m 'redirected' --trailer 'Verified-by: {vb}'",
    ):
        decision = vh.evaluate_commit_gate(
            repo,
            command=cmd,
            mode="enforce",
            session_id=f"s-mutator-{cmd}",
        )
        assert decision.allowed is False, cmd
        assert "separate calls" in decision.message


def test_stamp_invalidates_on_executable_bit_change(tmp_path: Path) -> None:
    vh = _load_module()
    repo = _init_git_repo(tmp_path)
    script = repo / "hello.py"
    script.write_text("x = 2\n", encoding="utf-8")
    script.chmod(0o644)
    vh.write_stamp(repo, stages=["ruff"])
    assert vh.verify_stamp(repo)[0] is True

    if os.name == "nt":
        subprocess.run(["git", "update-index", "--chmod=+x", "hello.py"], cwd=repo, check=True)
    else:
        script.chmod(0o755)
    ok, reason = vh.verify_stamp(repo)
    assert ok is False
    assert "stale" in reason.lower()


def test_enforce_block_survives_unwritable_log_path(tmp_path: Path) -> None:
    vh = _load_module()
    repo = _init_git_repo(tmp_path)
    (repo / "hello.py").write_text("x = 2\n", encoding="utf-8")

    # Point gate log path at a directory so opening it for append raises OSError.
    log_dir = repo / ".verify" / "gate.log"
    log_dir.mkdir(parents=True)
    decision = vh.evaluate_commit_gate(
        repo, command="git commit -m 'unverified'", mode="enforce", session_id="s-log-err"
    )
    assert decision.allowed is False
    assert decision.exit_code == 2


def test_claude_pretool_uses_payload_cwd_for_sibling_worktree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vh = _load_module()
    repo_a = _init_git_repo(tmp_path, "repo_a")
    wt_b = _add_worktree(repo_a, tmp_path / "wt_b", "feat/sibling")
    monkeypatch.setenv("DIKW_VERIFY_GATE_MODE", "enforce")

    # repo_a is verified; sibling worktree wt_b is NOT.
    (repo_a / "hello.py").write_text("x = 2\n", encoding="utf-8")
    _write_valid_verification(vh, repo_a)
    (wt_b / "hello.py").write_text("x = 9\n", encoding="utf-8")

    payload = json.dumps(
        {
            "session_id": "s-cwd",
            "cwd": str(wt_b),
            "tool_name": "Bash",
            "tool_input": {"command": "git commit -m 'in b'"},
        }
    )
    monkeypatch.setattr(sys, "stdin", io.StringIO(payload))
    assert vh.main(["--repo-root", str(repo_a), "claude-pretool"]) == 2

    # Once wt_b is verified with matching trailer, committing from cwd=wt_b passes.
    _, vb_b = _write_valid_verification(vh, wt_b)
    payload_ok = json.dumps(
        {
            "session_id": "s-cwd",
            "cwd": str(wt_b),
            "tool_name": "Bash",
            "tool_input": {"command": f"git commit -m 'in b' --trailer 'Verified-by: {vb_b}'"},
        }
    )
    monkeypatch.setattr(sys, "stdin", io.StringIO(payload_ok))
    assert vh.main(["--repo-root", str(repo_a), "claude-pretool"]) == 0


def test_stamp_invalidates_after_new_commit(tmp_path: Path) -> None:
    vh = _load_module()
    repo = _init_git_repo(tmp_path)
    (repo / "hello.py").write_text("x = 2\n", encoding="utf-8")
    vh.write_stamp(repo, stages=["ruff"])
    subprocess.run(["git", "add", "hello.py"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "second"], cwd=repo, check=True)

    ok, reason = vh.verify_stamp(repo)
    assert ok is False
    assert "head" in reason.lower() or "stale" in reason.lower()


def test_powershell_paths_select_the_requested_worktree(tmp_path: Path) -> None:
    vh = _load_module()
    repo = _init_git_repo(tmp_path)
    _write_valid_verification(vh, repo)
    target = repo / r"other\checkout"
    command = r"git -C other\checkout commit -m test"
    invocations = vh.find_commit_invocations(command, repo, windows_shell=True)
    assert [i.target_dir for i in invocations] == [target]
    assert not vh.evaluate_commit_gate(repo, command=command, windows_shell=True).allowed


def test_windows_git_executable_names(tmp_path: Path) -> None:
    vh = _load_module()
    repo = _init_git_repo(tmp_path)
    expected = vh.find_commit_invocations("git commit -m test", repo, windows_shell=True)
    assert len(expected) == 1
    for program in ("Git", "GIT.EXE", r'"C:\Program Files\Git\cmd\git.exe"'):
        assert (
            vh.find_commit_invocations(program + " commit -m test", repo, windows_shell=True)
            == expected
        )
        assert vh.find_commit_invocations(
            program + " commit -m 'unfinished", repo, windows_shell=True
        )


def test_powershell_preserves_doubled_apostrophes_in_paths(tmp_path: Path) -> None:
    vh = _load_module()
    command = "git -C 'O''Brien worktree' commit -m test"
    invocations = vh.find_commit_invocations(command, tmp_path, windows_shell=True)
    assert [inv.target_dir for inv in invocations] == [tmp_path / "O'Brien worktree"]


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_powershell_continuations_parse_as_one_command(tmp_path: Path, newline: str) -> None:
    vh = _load_module()
    repo = _init_git_repo(tmp_path)
    standard = "git commit -m test"
    continued = "git `" + newline + "commit -m test"
    assert vh.find_commit_invocations(
        continued, repo, windows_shell=True
    ) == vh.find_commit_invocations(standard, repo, windows_shell=True)
    assert not vh.evaluate_commit_gate(
        repo, command=continued, windows_shell=True, mode="enforce"
    ).allowed
    quoted = "git status -- 'a`" + newline + "b'"
    assert vh._strip_shell_comments(quoted, "`") == quoted
    middle = "Write-Output text`" + newline + "more"
    assert vh._strip_shell_comments(middle, "`") == middle
    tokens = vh._split_shell_segments_with_ops(middle, windows_shell=True)
    assert tokens == (
        [(None, ["Write-Output", "text\nmore"])]
        if newline == "\n"
        else [(None, ["Write-Output", "text\r"]), ("\n", ["more"])]
    )


def test_native_hook_uses_explicit_target_when_execution_directory_is_unknown(
    tmp_path: Path,
) -> None:
    vh = _load_module()
    repo = _init_git_repo(tmp_path, "work tree")
    _, vb = _write_valid_verification(vh, repo)
    options: dict[str, Any] = {"cwd_known": False, "windows_shell": None, "mode": "enforce"}
    assert not vh.evaluate_commit_gate(repo, command="git commit -m test", **options).allowed
    explicit = f'git -C "{repo.as_posix()}" commit -m test --trailer "Verified-by: {vb}"'
    assert vh.evaluate_commit_gate(repo, command=explicit, **options).allowed
    assert not vh.evaluate_commit_gate(
        repo, command=r"git -C other\ checkout commit -m test", **options
    ).allowed


def test_git_dash_c_checks_target_worktree_stamp(tmp_path: Path) -> None:
    vh = _load_module()
    repo_a = _init_git_repo(tmp_path, "repo_a")
    wt_b = _add_worktree(repo_a, tmp_path / "wt_b", "feat/wt-b")

    (repo_a / "hello.py").write_text("x = 2\n", encoding="utf-8")
    _write_valid_verification(vh, repo_a)
    (wt_b / "hello.py").write_text("x = 9\n", encoding="utf-8")

    d_unverified = vh.evaluate_commit_gate(
        repo_a,
        command=f"git -C {shlex.quote(str(wt_b))} commit -m 'in b'",
        mode="enforce",
        session_id="s-wt",
    )
    assert d_unverified.allowed is False

    _, vb_b = _write_valid_verification(vh, wt_b)
    d_verified = vh.evaluate_commit_gate(
        repo_a,
        command=f"git -C {shlex.quote(str(wt_b))} commit -m 'in b' --trailer 'Verified-by: {vb_b}'",
        mode="enforce",
        session_id="s-wt",
    )
    assert d_verified.allowed is True


# ---- gate modes: off / observe / enforce + escape hatch -----------------


def test_gate_off_allows_without_stamp(tmp_path: Path) -> None:
    vh = _load_module()
    repo = _init_git_repo(tmp_path)
    decision = vh.evaluate_commit_gate(
        repo,
        command="git commit -m 'unverified'",
        mode="off",
        session_id="sess-off",
    )
    assert decision.allowed is True
    assert decision.exit_code == 0


def test_gate_observe_logs_without_blocking(tmp_path: Path) -> None:
    vh = _load_module()
    repo = _init_git_repo(tmp_path)
    (repo / "hello.py").write_text("x = 2\n", encoding="utf-8")

    decision = vh.evaluate_commit_gate(
        repo,
        command="git commit -m 'unverified'",
        mode="observe",
        session_id="sess-obs",
    )
    assert decision.allowed is True
    assert decision.exit_code == 0
    assert "observe" in decision.message.lower()

    log_path = repo / ".verify" / "gate.log"
    assert log_path.is_file()
    entries = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert len(entries) == 1
    assert entries[0]["mode"] == "observe"
    assert entries[0]["session_id"] == "sess-obs"
    assert entries[0]["would_block"] is True


def test_gate_enforce_blocks_twice_then_escape_hatch_allows_third(tmp_path: Path) -> None:
    vh = _load_module()
    repo = _init_git_repo(tmp_path)
    (repo / "hello.py").write_text("x = 2\n", encoding="utf-8")

    d1 = vh.evaluate_commit_gate(
        repo, command="git commit -m 'try 1'", mode="enforce", session_id="sess-enf"
    )
    assert d1.allowed is False
    assert d1.exit_code == 2

    d2 = vh.evaluate_commit_gate(
        repo, command="git commit -m 'try 2'", mode="enforce", session_id="sess-enf"
    )
    assert d2.allowed is False
    assert d2.exit_code == 2

    d3 = vh.evaluate_commit_gate(
        repo, command="git commit -m 'try 3'", mode="enforce", session_id="sess-enf"
    )
    assert d3.allowed is True
    assert d3.exit_code == 0
    assert "escape" in d3.message.lower() or "blocked twice" in d3.message.lower()


def test_gate_enforce_allows_with_valid_stamp_and_resets_counter(tmp_path: Path) -> None:
    vh = _load_module()
    repo = _init_git_repo(tmp_path)
    (repo / "hello.py").write_text("x = 2\n", encoding="utf-8")

    d1 = vh.evaluate_commit_gate(
        repo, command="git commit -m 'try 1'", mode="enforce", session_id="sess-reset"
    )
    assert d1.allowed is False

    _, vb = _write_valid_verification(vh, repo)
    d2 = vh.evaluate_commit_gate(
        repo,
        command=f"git commit -m 'verified' --trailer 'Verified-by: {vb}'",
        mode="enforce",
        session_id="sess-reset",
    )
    assert d2.allowed is True
    assert d2.exit_code == 0

    (repo / "hello.py").write_text("x = 3\n", encoding="utf-8")
    d3 = vh.evaluate_commit_gate(
        repo, command="git commit -m 'unverified again'", mode="enforce", session_id="sess-reset"
    )
    d4 = vh.evaluate_commit_gate(
        repo, command="git commit -m 'unverified again 2'", mode="enforce", session_id="sess-reset"
    )
    assert d3.allowed is False
    assert d4.allowed is False


def test_gate_enforce_allows_explicit_skip_reason(tmp_path: Path) -> None:
    vh = _load_module()
    repo = _init_git_repo(tmp_path)
    (repo / "hello.py").write_text("x = 2\n", encoding="utf-8")

    decision = vh.evaluate_commit_gate(
        repo,
        command="git commit -m 'docs: typo [skip-verify: doc typo only]'",
        mode="enforce",
        session_id="sess-skip",
    )
    assert decision.allowed is True
    assert decision.exit_code == 0

    decision_trailer = vh.evaluate_commit_gate(
        repo,
        command="git commit -m 'docs: typo' --trailer 'Verified-by: none - doc typo only'",
        mode="enforce",
        session_id="sess-skip-2",
    )
    assert decision_trailer.allowed is True
    assert decision_trailer.exit_code == 0


# ---- CLI subcommands (read-only check & PreToolUse) ---------------------


def test_check_subcommand_is_read_only_and_nonzero_when_missing(tmp_path: Path) -> None:
    vh = _load_module()
    repo = _init_git_repo(tmp_path)

    for _ in range(4):
        assert vh.main(["--repo-root", str(repo), "check"]) == 1
    assert not (repo / ".verify" / "sessions").exists()
    assert not (repo / ".verify" / "gate.log").exists()

    assert vh.main(["--repo-root", str(repo), "stamp", "--stage", "ruff"]) == 0
    assert vh.main(["--repo-root", str(repo), "check"]) == 0


def test_default_mode_is_enforce_when_env_unset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    vh = _load_module()
    repo = _init_git_repo(tmp_path)
    (repo / "hello.py").write_text("x = 2\n", encoding="utf-8")
    monkeypatch.delenv("DIKW_VERIFY_GATE_MODE", raising=False)

    assert vh.resolve_mode() == "enforce"
    payload = json.dumps(
        {
            "session_id": "s-default-enforce",
            "tool_name": "Bash",
            "tool_input": {"command": "git commit -m 'unverified default'"},
        }
    )
    monkeypatch.setattr(sys, "stdin", io.StringIO(payload))
    assert vh.main(["--repo-root", str(repo), "claude-pretool"]) == 2
    assert "verify-gate:enforce" in capsys.readouterr().err


def test_claude_pretool_reads_env_mode_and_handles_payloads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    vh = _load_module()
    repo = _init_git_repo(tmp_path)
    (repo / "hello.py").write_text("x = 2\n", encoding="utf-8")
    monkeypatch.setenv("DIKW_VERIFY_GATE_MODE", "enforce")

    payload_non_commit = json.dumps(
        {"session_id": "s1", "tool_name": "Bash", "tool_input": {"command": "git status"}}
    )
    monkeypatch.setattr(sys, "stdin", io.StringIO(payload_non_commit))
    assert vh.main(["--repo-root", str(repo), "claude-pretool"]) == 0

    payload_commit = json.dumps(
        {
            "session_id": "s1",
            "tool_name": "Bash",
            "tool_input": {"command": "git commit -m 'wip'"},
        }
    )
    monkeypatch.setattr(sys, "stdin", io.StringIO(payload_commit))
    assert vh.main(["--repo-root", str(repo), "claude-pretool"]) == 2
    assert "tools/check.py" in capsys.readouterr().err

    monkeypatch.setattr(sys, "stdin", io.StringIO("not-json"))
    assert vh.main(["--repo-root", str(repo), "claude-pretool"]) == 0


@pytest.mark.parametrize("client", ["codex", "antigravity"])
def test_native_pretool_keeps_unverified_commits_blocked(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    client: str,
) -> None:
    vh = _load_module()
    repo = _init_git_repo(tmp_path)
    command = "git commit -m 'unverified'"
    if client == "codex":
        command = f'git -C "{repo.as_posix()}" commit -m unverified'
        payload: dict[str, Any] = {
            "session_id": "test",
            "cwd": str(repo),
            "tool_name": "Bash",
            "tool_input": {"command": command},
        }
    else:
        payload = {
            "conversationId": "test",
            "toolCall": {
                "name": "run_command",
                "args": {"CommandLine": command, "Cwd": str(repo)},
            },
        }
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(payload)))
    assert vh.main(["--repo-root", str(repo), "--mode", "enforce", client + "-pretool"]) == 0
    result = json.loads(capsys.readouterr().out)
    outcome = (
        result["hookSpecificOutput"]["permissionDecision"]
        if client == "codex"
        else result["decision"]
    )
    assert outcome == "deny"
    if client == "codex":
        assert "no verification stamp" in result["hookSpecificOutput"]["permissionDecisionReason"]
        _, vb = _write_valid_verification(vh, repo)
        payload["tool_input"]["command"] = (
            f'git -C "{repo.as_posix()}" commit -m verified --trailer "Verified-by: {vb}"'
        )
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(payload)))
        assert vh.main(["--repo-root", str(repo), "--mode", "enforce", "codex-pretool"]) == 0
        assert capsys.readouterr().out == ""


@pytest.mark.parametrize("raw_cwd", [True, "  "])
def test_codex_treats_invalid_execution_directories_as_unknown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    raw_cwd: Any,
) -> None:
    vh = _load_module()
    repo = _init_git_repo(tmp_path)
    _, vb = _write_valid_verification(vh, repo)
    payload = {
        "session_id": "test",
        "cwd": str(repo),
        "tool_name": "Bash",
        "tool_input": {
            "command": f"git commit -m test --trailer 'Verified-by: {vb}'",
            "workdir": raw_cwd,
            "shell": " ",
        },
    }
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(payload)))
    assert vh.main(["--repo-root", str(repo), "--mode", "enforce", "codex-pretool"]) == 0
    output = json.loads(capsys.readouterr().out)["hookSpecificOutput"]
    assert output["permissionDecision"] == "deny"
    assert "execution directory" in output["permissionDecisionReason"]


def test_antigravity_leaves_native_permissions_in_control_and_empty_stdout_on_edits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    vh = _load_module()
    repo = _init_git_repo(tmp_path)
    _, vb = _write_valid_verification(vh, repo)

    # Allowed run_command (status & verified commit) must produce EMPTY stdout (never `{}`).
    for command in ("git status", f"git commit -m test --trailer 'Verified-by: {vb}'"):
        payload: dict[str, Any] = {
            "conversationId": "ag-perm",
            "toolCall": {
                "name": "run_command",
                "args": {"CommandLine": command, "Cwd": str(repo)},
            },
        }
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(payload)))
        assert vh.main(["--repo-root", str(repo), "--mode", "enforce", "antigravity-pretool"]) == 0
        assert capsys.readouterr().out == ""

    # Antigravity write_file / edit_file must tag session AND leave stdout strictly empty.
    for tool_name, key in (("write_file", "Path"), ("edit_file", "TargetFile")):
        edit_payload = {
            "conversationId": "ag-edit-1",
            "cwd": str(repo),
            "toolCall": {
                "name": tool_name,
                "args": {key: str(repo / "hello.py")},
            },
        }
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(edit_payload)))
        assert vh.main(["--repo-root", str(repo), "--mode", "enforce", "antigravity-pretool"]) == 0
        assert capsys.readouterr().out == ""

    sess = vh._load_session(repo, "ag-edit-1", client="antigravity")
    assert "hello.py" in sess.touched_paths


@pytest.mark.skipif(sys.platform != "win32", reason="native Windows command paths")
def test_antigravity_uses_powershell_for_relative_worktree_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    vh = _load_module()
    repo = _init_git_repo(tmp_path)
    (repo / "tools").mkdir()
    _, vb = _write_valid_verification(vh, repo)
    payload = {
        "toolCall": {
            "name": "run_command",
            "args": {
                "CommandLine": f'git -C .\\tools commit -m test --trailer "Verified-by: {vb}"',
                "Cwd": str(repo),
            },
        }
    }
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(payload)))
    assert vh.main(["--repo-root", str(repo), "--mode", "enforce", "antigravity-pretool"]) == 0
    assert capsys.readouterr().out == ""


# =========================================================================
# Suite 1: Dual workspace, Swarm concurrency, Human edits, WIP refresh, Worktrees
# =========================================================================


def test_dual_workspace_antigravity_zero_false_stop_block(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Antigravity dual workspace: cwd=dikw-core, commands target dikw-web -> Stop allows."""
    vh = _load_module()
    core = _init_git_repo(tmp_path, "dikw-core")
    web = _init_git_repo(tmp_path, "dikw-web")

    # Another session mutates dikw-core.
    dev_edit = {
        "conversationId": "dev-core",
        "cwd": str(core),
        "toolCall": {"name": "edit_file", "args": {"Path": str(core / "hello.py")}},
    }
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(dev_edit)))
    assert vh.main(["--repo-root", str(core), "antigravity-pretool"]) == 0
    (core / "hello.py").write_text("x = 42\n", encoding="utf-8")

    # Web session runs commands in dikw-web via Cwd AND via `cd ../dikw-web && ...`,
    # even though payload.cwd is pinned to dikw-core.
    for args in (
        {"CommandLine": "npm run verify", "Cwd": str(web)},
        {"CommandLine": f"cd {shlex.quote(str(web))} && npm run verify"},
    ):
        web_cmd = {
            "conversationId": "web-only-session",
            "cwd": str(core),
            "toolCall": {"name": "run_command", "args": args},
        }
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(web_cmd)))
        assert vh.main(["--repo-root", str(core), "antigravity-pretool"]) == 0
        assert capsys.readouterr().out == ""

    # dikw-core session file for web-only-session must NOT have ran_shell_mutator=True.
    web_sess = vh._load_session(core, "web-only-session", client="antigravity")
    assert web_sess.ran_shell_mutator is False
    assert web_sess.touched_paths == []

    # Stop for web-only-session must output {"decision": "allow"}.
    stop_payload = {
        "conversationId": "web-only-session",
        "cwd": str(core),
        "terminationReason": "NO_TOOL_CALL",
        "fullyIdle": True,
    }
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(stop_payload)))
    assert vh.main(["--repo-root", str(core), "--mode", "enforce", "antigravity-stop"]) == 0
    assert json.loads(capsys.readouterr().out) == {"decision": "allow"}


@pytest.mark.parametrize("client", ["claude", "antigravity", "codex"])
def test_swarm_concurrent_developer_and_verifier_stop_attribution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    client: str,
) -> None:
    """Developer edits src/a.py + runs harness-doctor sync; verifier runs pytest -> verifier allows, developer blocks."""
    vh = _load_module()
    repo = _init_git_repo(tmp_path)
    (repo / "src").mkdir()
    (repo / "src" / "a.py").write_text("v = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "src/a.py"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "add src/a.py"], cwd=repo, check=True)

    sid_key = "conversationId" if client == "antigravity" else "session_id"

    # Both sessions start on clean tree.
    for sid in ("dev-sess", "verifier-sess"):
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps({sid_key: sid, "cwd": str(repo)})))
        assert vh.main(["--repo-root", str(repo), f"{client}-session-start"]) == 0

    # Developer edits src/a.py and runs harness-doctor sync (shell mutator).
    if client == "antigravity":
        dev_edit_p: dict[str, Any] = {
            sid_key: "dev-sess",
            "cwd": str(repo),
            "toolCall": {"name": "edit_file", "args": {"Path": str(repo / "src" / "a.py")}},
        }
        dev_sync_p: dict[str, Any] = {
            sid_key: "dev-sess",
            "cwd": str(repo),
            "toolCall": {
                "name": "run_command",
                "args": {
                    "CommandLine": "uv run --offline --no-project python scripts/harness-doctor sync",
                    "Cwd": str(repo),
                },
            },
        }
        ver_pytest_p: dict[str, Any] = {
            sid_key: "verifier-sess",
            "cwd": str(repo),
            "toolCall": {
                "name": "run_command",
                "args": {"CommandLine": "uv run pytest tests/", "Cwd": str(repo)},
            },
        }
    else:
        dev_edit_p = {
            sid_key: "dev-sess",
            "cwd": str(repo),
            "tool_name": "Edit",
            "tool_input": {"file_path": str(repo / "src" / "a.py")},
        }
        dev_sync_p = {
            sid_key: "dev-sess",
            "cwd": str(repo),
            "tool_name": "Bash",
            "tool_input": {
                "command": "uv run --offline --no-project python scripts/harness-doctor sync",
                "workdir": str(repo),
            },
        }
        ver_pytest_p = {
            sid_key: "verifier-sess",
            "cwd": str(repo),
            "tool_name": "Bash",
            "tool_input": {"command": "uv run pytest tests/", "workdir": str(repo)},
        }

    for p in (dev_edit_p, dev_sync_p, ver_pytest_p):
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(p)))
        assert vh.main(["--repo-root", str(repo), "--mode", "enforce", f"{client}-pretool"]) == 0
        capsys.readouterr()

    # Actual disk changes made by developer + harness-doctor sync.
    (repo / "src" / "a.py").write_text("v = 2\n", encoding="utf-8")
    (repo / "generated_adapter.json").write_text("{}\n", encoding="utf-8")

    # Verifier stops -> MUST be allowed!
    ver_stop = {sid_key: "verifier-sess", "cwd": str(repo)}
    if client == "antigravity":
        ver_stop["terminationReason"] = "NO_TOOL_CALL"
        ver_stop["fullyIdle"] = True
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(ver_stop)))
    assert vh.main(["--repo-root", str(repo), "--mode", "enforce", f"{client}-stop"]) == 0
    out_ver = capsys.readouterr().out.strip()
    if client == "antigravity":
        assert json.loads(out_ver) == {"decision": "allow"}
    else:
        assert out_ver == ""

    # Developer stops without evidence -> MUST be blocked with flat JSON!
    dev_stop = {sid_key: "dev-sess", "cwd": str(repo)}
    if client == "antigravity":
        dev_stop["terminationReason"] = "NO_TOOL_CALL"
        dev_stop["fullyIdle"] = True
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(dev_stop)))
    assert vh.main(["--repo-root", str(repo), "--mode", "enforce", f"{client}-stop"]) == 0
    out_dev = json.loads(capsys.readouterr().out)
    assert "hookSpecificOutput" not in out_dev
    if client == "antigravity":
        assert out_dev["decision"] == "continue"
    else:
        assert out_dev["decision"] == "block"
    assert "reason" in out_dev


def test_human_external_edit_allows_verified_clients_but_codex_raw_delta_blocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """External IDE edit (no session file): claude/antigravity read-only allow; codex raw_delta blocks."""
    vh = _load_module()
    repo = _init_git_repo(tmp_path)

    for client, sid_key in (
        ("claude", "session_id"),
        ("antigravity", "conversationId"),
        ("codex", "session_id"),
    ):
        monkeypatch.setattr(
            sys, "stdin", io.StringIO(json.dumps({sid_key: f"ro-{client}", "cwd": str(repo)}))
        )
        assert vh.main(["--repo-root", str(repo), f"{client}-session-start"]) == 0

    # External edit (human in IDE or unhooked Codex apply_patch).
    (repo / "hello.py").write_text("x = 100\n", encoding="utf-8")

    # Claude read-only session -> allow (empty stdout).
    monkeypatch.setattr(
        sys, "stdin", io.StringIO(json.dumps({"session_id": "ro-claude", "cwd": str(repo)}))
    )
    assert vh.main(["--repo-root", str(repo), "--mode", "enforce", "claude-stop"]) == 0
    assert capsys.readouterr().out == ""

    # Antigravity read-only session -> allow ({"decision": "allow"}).
    monkeypatch.setattr(
        sys,
        "stdin",
        io.StringIO(
            json.dumps(
                {
                    "conversationId": "ro-antigravity",
                    "cwd": str(repo),
                    "terminationReason": "NO_TOOL_CALL",
                    "fullyIdle": True,
                }
            )
        ),
    )
    assert vh.main(["--repo-root", str(repo), "--mode", "enforce", "antigravity-stop"]) == 0
    assert json.loads(capsys.readouterr().out) == {"decision": "allow"}

    # Codex (not in _VERIFIED_EDIT_HOOK_CLIENTS) -> blocks via raw_delta fallback!
    monkeypatch.setattr(
        sys, "stdin", io.StringIO(json.dumps({"session_id": "ro-codex", "cwd": str(repo)}))
    )
    assert vh.main(["--repo-root", str(repo), "--mode", "enforce", "codex-stop"]) == 0
    codex_out = json.loads(capsys.readouterr().out)
    assert codex_out["decision"] == "block"
    assert "hookSpecificOutput" not in codex_out


def test_preexisting_wip_plus_compliant_commit_refreshes_baseline_zero_selflock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """User has pre-existing WIP; agent edits another file and commits it -> Stop refreshes baseline and allows."""
    vh = _load_module()
    repo = _init_git_repo(tmp_path)

    # Pre-existing user WIP before session starts.
    (repo / "wip.py").write_text("wip = True\n", encoding="utf-8")

    monkeypatch.setattr(
        sys, "stdin", io.StringIO(json.dumps({"session_id": "s-wip", "cwd": str(repo)}))
    )
    assert vh.main(["--repo-root", str(repo), "claude-session-start"]) == 0

    # Agent edits hello.py.
    edit_payload = {
        "session_id": "s-wip",
        "cwd": str(repo),
        "tool_name": "Edit",
        "tool_input": {"file_path": str(repo / "hello.py")},
    }
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(edit_payload)))
    assert vh.main(["--repo-root", str(repo), "claude-pretool"]) == 0
    (repo / "hello.py").write_text("x = 2\n", encoding="utf-8")

    # Agent verifies & runs compliant git commit on hello.py (leaving wip.py dirty!).
    _, vb = _write_valid_verification(vh, repo)
    subprocess.run(["git", "add", "hello.py"], cwd=repo, check=True)
    commit_cmd = f"git commit -m 'feat: update hello' --trailer 'Verified-by: {vb}'"
    commit_payload = {
        "session_id": "s-wip",
        "cwd": str(repo),
        "tool_name": "Bash",
        "tool_input": {"command": commit_cmd},
    }
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(commit_payload)))
    assert vh.main(["--repo-root", str(repo), "--mode", "enforce", "claude-pretool"]) == 0
    # Execute the actual git commit (only hello.py committed; wip.py remains dirty).
    subprocess.run(
        ["git", "commit", "-q", "-m", f"feat: update hello\n\nVerified-by: {vb}"],
        cwd=repo,
        check=True,
    )

    # Confirm ran_shell_mutator was set before Stop.
    pre_stop = vh._load_session(repo, "s-wip", client="claude")
    assert pre_stop.ran_shell_mutator is True

    # Stop must detect effective_delta == empty, refresh baseline, clear flags, and allow!
    monkeypatch.setattr(
        sys, "stdin", io.StringIO(json.dumps({"session_id": "s-wip", "cwd": str(repo)}))
    )
    assert vh.main(["--repo-root", str(repo), "--mode", "enforce", "claude-stop"]) == 0
    assert capsys.readouterr().out == ""

    post_stop = vh._load_session(repo, "s-wip", client="claude")
    assert post_stop.touched_paths == []
    assert post_stop.ran_shell_mutator is False
    assert post_stop.baseline_head_sha == vh._git_head_sha(repo)

    # Follow-up read-only turn still allows with zero self-lock.
    monkeypatch.setattr(
        sys, "stdin", io.StringIO(json.dumps({"session_id": "s-wip", "cwd": str(repo)}))
    )
    assert vh.main(["--repo-root", str(repo), "--mode", "enforce", "claude-stop"]) == 0
    assert capsys.readouterr().out == ""


def test_nested_worktree_resolution_and_concurrent_atomic_session_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    vh = _load_module()
    repo = _init_git_repo(tmp_path, "dikw-core")
    wt = _add_worktree(repo, repo / ".worktrees" / "feat-x", "feat/x")

    # Session running inside .worktrees/feat-x writes its state to the worktree's .verify/.
    monkeypatch.setattr(
        sys, "stdin", io.StringIO(json.dumps({"session_id": "s-nested", "cwd": str(wt)}))
    )
    assert vh.main(["--repo-root", str(repo), "claude-session-start"]) == 0
    assert vh._session_file_path(wt, "s-nested").is_file()
    assert not vh._session_file_path(repo, "s-nested").exists()

    # Concurrent atomic writes from multiple threads must never corrupt session JSON.
    errors: list[Exception] = []

    def _worker(idx: int) -> None:
        try:
            for step in range(15):
                sess = vh._load_session(wt, f"worker-{idx % 3}", client="claude")
                sess.touched_paths = sorted(set(sess.touched_paths) | {f"f_{idx}_{step}.py"})
                sess.stop_blocks = step % 3
                vh._save_session(wt, sess)
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    for idx in range(3):
        loaded = vh._load_session_file(vh._session_file_path(wt, f"worker-{idx}"))
        assert loaded is not None
        assert loaded.session_id == f"worker-{idx}"

    # Verify Stop early allows: Antigravity non-idle / non-NO_TOOL_CALL and Claude reviewer.
    for extra in (
        {"terminationReason": "MAX_STEPS", "fullyIdle": True},
        {"terminationReason": "NO_TOOL_CALL", "fullyIdle": False},
    ):
        p = {"conversationId": "ag-early", "cwd": str(wt), **extra}
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(p)))
        assert vh.main(["--repo-root", str(repo), "antigravity-stop"]) == 0
        assert json.loads(capsys.readouterr().out) == {"decision": "allow"}

    monkeypatch.setattr(
        sys,
        "stdin",
        io.StringIO(
            json.dumps({"session_id": "cl-rev", "cwd": str(wt), "agent_type": "reviewer"})
        ),
    )
    assert vh.main(["--repo-root", str(repo), "claude-stop"]) == 0
    assert capsys.readouterr().out == ""


def test_stop_three_round_circuit_breaker_and_failopen_on_exception(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    vh = _load_module()
    repo = _init_git_repo(tmp_path)

    # Session edits hello.py without verifying.
    edit_p = {
        "session_id": "s-fuse",
        "cwd": str(repo),
        "tool_name": "Edit",
        "tool_input": {"file_path": str(repo / "hello.py")},
    }
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(edit_p)))
    assert vh.main(["--repo-root", str(repo), "claude-pretool"]) == 0
    (repo / "hello.py").write_text("x = 99\n", encoding="utf-8")

    # 3 consecutive blocks, then 4th trips circuit breaker -> writes NEEDS-HUMAN.md and allows.
    for attempt in range(1, 4):
        stop_p = {
            "session_id": "s-fuse",
            "cwd": str(repo),
            "stop_hook_active": attempt > 1,
        }
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(stop_p)))
        assert vh.main(["--repo-root", str(repo), "--mode", "enforce", "claude-stop"]) == 0
        res = json.loads(capsys.readouterr().out)
        assert res["decision"] == "block"
        assert f"({attempt}/3)" in res["reason"]

    monkeypatch.setattr(
        sys,
        "stdin",
        io.StringIO(json.dumps({"session_id": "s-fuse", "cwd": str(repo), "stop_hook_active": True})),
    )
    assert vh.main(["--repo-root", str(repo), "--mode", "enforce", "claude-stop"]) == 0
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "NEEDS-HUMAN.md" in captured.err
    nh = repo / ".verify" / "NEEDS-HUMAN.md"
    assert nh.is_file()
    _, fp = vh.compute_tree_fingerprint(repo)
    assert fp in nh.read_text(encoding="utf-8")

    # Top-level exception safety in _handle_stop: logs to gate.log and allows safely.
    def _boom(*_args: Any, **_kwargs: Any) -> int:
        raise RuntimeError("simulated stop crash")

    monkeypatch.setattr(vh, "_handle_stop_inner", _boom)
    assert vh._handle_stop(repo, "enforce", "antigravity") == 0
    assert json.loads(capsys.readouterr().out) == {"decision": "allow"}
    assert "simulated stop crash" in (repo / ".verify" / "gate.log").read_text(encoding="utf-8")


# =========================================================================
# Suite 2: PreToolUse cross-directory commit gating & gate-change self-label block
# =========================================================================


def test_pretool_cross_repo_commit_gating_and_other_repo_passthrough(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    vh = _load_module()
    core = _init_git_repo(tmp_path, "dikw-core")
    web = _init_git_repo(tmp_path, "dikw-web")
    (core / "hello.py").write_text("x = 5\n", encoding="utf-8")
    (web / "hello.py").write_text("x = 9\n", encoding="utf-8")

    # 1) payload.cwd=dikw-web, command=`git -C <dikw-core> commit` -> MUST be blocked!
    cross_cmd = f"git -C {shlex.quote(str(core))} commit -m 'cross-dir unverified'"
    payload_cross = {
        "session_id": "s-cross",
        "cwd": str(web),
        "tool_name": "Bash",
        "tool_input": {"command": cross_cmd},
    }
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(payload_cross)))
    assert vh.main(["--repo-root", str(core), "--mode", "enforce", "claude-pretool"]) == 2
    assert "verify-gate:enforce" in capsys.readouterr().err

    # Once dikw-core is verified with matching trailer, cross-dir commit passes.
    _, vb = _write_valid_verification(vh, core)
    payload_cross["tool_input"]["command"] = (
        f"git -C {shlex.quote(str(core))} commit -m 'cross-dir verified' --trailer 'Verified-by: {vb}'"
    )
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(payload_cross)))
    assert vh.main(["--repo-root", str(core), "--mode", "enforce", "claude-pretool"]) == 0

    # 2) payload.cwd=dikw-core, command=`git -C <dikw-web> commit` -> MUST pass through!
    web_commit_payload = {
        "session_id": "s-web-pass",
        "cwd": str(core),
        "tool_name": "Bash",
        "tool_input": {
            "command": f"git -C {shlex.quote(str(web))} commit -m 'web unverified commit'"
        },
    }
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(web_commit_payload)))
    assert vh.main(["--repo-root", str(core), "--mode", "enforce", "claude-pretool"]) == 0


@pytest.mark.parametrize("client", ["claude", "codex", "antigravity"])
@pytest.mark.parametrize(
    "cmd",
    [
        "gh pr edit 12 --add-label gate-change",
        "gh pr create --title 't' --body 'b' --label gate-change",
        "gh pr edit 12 -l docs,gate-change",
        "gh api repos/OpenDIKW/dikw-core/issues/12/labels -f labels[]=gate-change",
    ],
)
def test_pretool_blocks_gh_self_labeling_gate_change_all_clients(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    client: str,
    cmd: str,
) -> None:
    vh = _load_module()
    repo = _init_git_repo(tmp_path)
    if client == "antigravity":
        payload: dict[str, Any] = {
            "conversationId": "s-lbl",
            "toolCall": {"name": "run_command", "args": {"CommandLine": cmd, "Cwd": str(repo)}},
        }
    else:
        payload = {
            "session_id": "s-lbl",
            "cwd": str(repo),
            "tool_name": "Bash",
            "tool_input": {"command": cmd, "workdir": str(repo)},
        }

    # Repeated attempts must NEVER escape-hatch past the gate-change label prohibition.
    for _ in range(3):
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(payload)))
        rc = vh.main(["--repo-root", str(repo), "--mode", "enforce", f"{client}-pretool"])
        captured = capsys.readouterr()
        if client == "claude":
            assert rc == 2
            assert "gate-change" in captured.err
        elif client == "codex":
            assert rc == 0
            out = json.loads(captured.out)["hookSpecificOutput"]
            assert out["permissionDecision"] == "deny"
            assert "gate-change" in out["permissionDecisionReason"]
        else:
            assert rc == 0
            out = json.loads(captured.out)
            assert out["decision"] == "deny"
            assert "gate-change" in out["reason"]


# =========================================================================
# Suite 3: Triggers, base anti-weakening, AST test integrity, <fp12> freshness
# =========================================================================


def test_resolve_base_sha_prefers_origin_main_when_local_main_is_ahead(tmp_path: Path) -> None:
    vh = _load_module()
    repo = _init_git_repo(tmp_path, default_branch="main")
    base_sha = _git(repo, "rev-parse", "HEAD")

    # Simulate origin/main at base_sha, while local main has an unpushed commit.
    subprocess.run(["git", "update-ref", "refs/remotes/origin/main", base_sha], cwd=repo, check=True)
    (repo / "hello.py").write_text("x = 2\n", encoding="utf-8")
    subprocess.run(["git", "add", "hello.py"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "local unpushed"], cwd=repo, check=True)

    assert vh.resolve_base_sha(repo) == base_sha
    assert "hello.py" in vh.collect_changed_paths(repo, base_sha)


def test_checks_json_base_merge_anti_weakening_and_deep_glob(tmp_path: Path) -> None:
    vh = _load_module()
    repo = _init_git_repo(tmp_path)
    base_checks = [
        {
            "id": "secrets-hygiene",
            "when": ["**"],
            "check": "scan secrets",
            "why": "prevent leaks",
        },
        {
            "id": "storage-compat",
            "when": ["src/dikw_core/storage/**"],
            "check": "run pg tests",
            "why": "pg parity",
        },
    ]
    _write_checks_json(repo, base_checks, commit=True)

    # Create a feature branch that tries to delete `storage-compat`, weaken `secrets-hygiene`,
    # and add a new check `extra-check`.
    subprocess.run(["git", "checkout", "-q", "-b", "feat/weaken"], cwd=repo, check=True)
    _write_checks_json(
        repo,
        [
            {
                "id": "secrets-hygiene",
                "when": ["nonexistent/**"],
                "check": "weakened",
                "why": "attempted bypass",
            },
            {
                "id": "extra-check",
                "when": ["docs/**"],
                "check": "check docs",
                "why": "extra",
            },
        ],
        commit=False,
    )
    deep = repo / "src" / "dikw_core" / "storage" / "sub" / "deep.py"
    deep.parent.mkdir(parents=True)
    deep.write_text("a = 1\n", encoding="utf-8")
    (repo / "docs").mkdir()
    (repo / "docs" / "guide.md").write_text("# hi\n", encoding="utf-8")

    report = vh.evaluate_triggers(repo)
    triggered_by_id = {c.id: c for c in report.triggered_checks}
    # Base definitions win for existing IDs; worktree can only add new IDs.
    assert "secrets-hygiene" in triggered_by_id
    assert triggered_by_id["secrets-hygiene"].check == "scan secrets"
    assert "src/dikw_core/storage/sub/deep.py" in triggered_by_id["secrets-hygiene"].matched_paths
    assert "storage-compat" in triggered_by_id
    assert "extra-check" in triggered_by_id
    assert report.bootstrap_fallback is False

    # Corrupt working-tree checks.json must fail-closed.
    (repo / ".harness" / "verify" / "checks.json").write_text("{broken json", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid JSON"):
        vh.evaluate_triggers(repo)


def test_triggers_vs_evidence_check_gate_change_decoupling(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    vh = _load_module()
    repo = _init_git_repo(tmp_path)
    _write_checks_json(
        repo,
        [{"id": "secrets-hygiene", "when": ["**"], "check": "scan", "why": "hygiene"}],
        commit=True,
    )
    # Touch a locked gate file (`AGENTS.md`).
    (repo / "AGENTS.md").write_text("# updated\n", encoding="utf-8")

    # triggers without --allow-gate-change -> exit 1.
    assert vh.main(["--repo-root", str(repo), "triggers"]) == 1
    assert "allow-gate-change" in capsys.readouterr().err

    # triggers with --allow-gate-change -> exit 0 and lists gate-machinery.
    assert vh.main(["--repo-root", str(repo), "triggers", "--allow-gate-change", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["gate_touched"] is True
    assert "AGENTS.md" in data["gate_touched_paths"]
    assert data["blocked"] is False

    # evidence-check requires NO CLI flag: fails when GATE-CHANGE is "none",
    # passes when GATE-CHANGE is non-none AND TRIGGERED has gate-machinery: PASS.
    _write_valid_verification(vh, repo, gate_change="none")
    assert vh.main(["--repo-root", str(repo), "evidence-check"]) == 1
    assert "GATE-CHANGE" in capsys.readouterr().err

    _write_valid_verification(
        vh,
        repo,
        triggered_ids=["secrets-hygiene"],
        gate_change="Authorized AGENTS.md update.",
    )
    assert vh.main(["--repo-root", str(repo), "evidence-check"]) == 1
    assert "gate-machinery" in capsys.readouterr().err

    _write_valid_verification(
        vh,
        repo,
        triggered_ids=["secrets-hygiene", "gate-machinery"],
        gate_change="Authorized AGENTS.md update.",
    )
    assert vh.main(["--repo-root", str(repo), "evidence-check"]) == 0


def test_ast_test_integrity_and_pyproject_pytest_ini_protection(tmp_path: Path) -> None:
    vh = _load_module()
    repo = _init_git_repo(tmp_path)
    (repo / "pyproject.toml").write_text(
        "[project]\nname = 'demo'\n\n[tool.pytest.ini_options]\naddopts = '-ra -q'\n",
        encoding="utf-8",
    )
    (repo / "tests").mkdir()
    (repo / "tests" / "test_sample.py").write_text(
        "import pytest\n"
        "def test_existing():\n"
        "    msg = 'pytest.skip(\"string literal only\")'\n"
        "    assert msg\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "pyproject.toml", "tests/test_sample.py"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "add base tests"], cwd=repo, check=True)

    # String literals & dynamic env skipif must produce ZERO violations.
    (repo / "tests" / "test_sample.py").write_text(
        "import sys, pytest\n"
        "DOC = '''@pytest.mark.skip\npytest.xfail('just docs')'''\n"
        "@pytest.mark.skipif(sys.platform != 'win32', reason='win only')\n"
        "def test_win():\n"
        "    assert DOC\n",
        encoding="utf-8",
    )
    report_clean = vh.evaluate_triggers(repo)
    assert report_clean.test_violations == ()

    # Each unannotated skip/xfail/importorskip/skipif(True)/unittest.skip/conftest hook is caught.
    bad_snippets = [
        "import pytest\ndef test_a():\n    pytest.skip('nope')\n",
        "import pytest\n@pytest.mark.skip\ndef test_a(): pass\n",
        "import pytest\ndef test_a():\n    pytest.xfail('nope')\n",
        "import pytest\n@pytest.mark.xfail(reason='nope')\ndef test_a(): pass\n",
        "import pytest\ndef test_a():\n    pytest.importorskip('foo')\n",
        "import pytest\n@pytest.mark.skipif(True, reason='always')\ndef test_a(): pass\n",
        "import unittest\n@unittest.skip('always')\ndef test_a(): pass\n",
    ]
    for snippet in bad_snippets:
        (repo / "tests" / "test_sample.py").write_text(snippet, encoding="utf-8")
        rep = vh.evaluate_triggers(repo)
        assert rep.test_violations, snippet

    # conftest.py pytest_collection_modifyitems is caught.
    (repo / "tests" / "test_sample.py").write_text("def test_ok(): assert True\n", encoding="utf-8")
    (repo / "tests" / "conftest.py").write_text(
        "def pytest_collection_modifyitems(items):\n    items.clear()\n", encoding="utf-8"
    )
    rep_conf = vh.evaluate_triggers(repo)
    assert any(v.kind == "conftest.pytest_collection_modifyitems" for v in rep_conf.test_violations)
    (repo / "tests" / "conftest.py").unlink()

    # pyproject.toml [tool.pytest.ini_options] tampering is detected as a locked gate touch.
    (repo / "pyproject.toml").write_text(
        "[project]\nname = 'demo'\n\n[tool.pytest.ini_options]\naddopts = '-k only_one'\n",
        encoding="utf-8",
    )
    rep_ini = vh.evaluate_triggers(repo)
    assert "pyproject.toml[tool.pytest.ini_options]" in rep_ini.gate_touched_paths

    # Restore pyproject.toml, add `# verify: allow-skip - <reason>` and check NOT-CHECKED disclosure.
    subprocess.run(["git", "checkout", "--", "pyproject.toml"], cwd=repo, check=True)
    (repo / "tests" / "test_sample.py").write_text(
        "import pytest\n"
        "def test_allowed():\n"
        "    pytest.skip('needs gpu')  # verify: allow-skip - no GPU on CI runner\n",
        encoding="utf-8",
    )
    rep_allow = vh.evaluate_triggers(repo)
    assert rep_allow.test_violations == ()
    assert len(rep_allow.new_allow_skips) == 1

    # Missing NOT-CHECKED disclosure fails evidence-check; disclosing it passes.
    _write_valid_verification(vh, repo, not_checked="none")
    ok, reason = vh.verify_evidence(repo)
    assert ok is False
    assert "NOT-CHECKED" in reason

    _write_valid_verification(vh, repo, not_checked="tests/test_sample.py: no GPU on CI runner")
    ok, reason = vh.verify_evidence(repo)
    assert ok is True, reason


def test_proof_fp12_freshness_and_blocked_vs_in_progress_verdicts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    vh = _load_module()
    repo = _init_git_repo(tmp_path)
    (repo / "src" / "dikw_core").mkdir(parents=True)
    (repo / "src" / "dikw_core" / "mod.py").write_text("v = 1\n", encoding="utf-8")

    old_fp12, _ = _write_valid_verification(vh, repo, with_proof=True)
    assert vh.verify_evidence(repo)[0] is True

    # Runtime change without any E2E proof file fails.
    _write_valid_verification(vh, repo, with_proof=False)
    ok, reason = vh.verify_evidence(repo)
    assert ok is False
    assert "E2E" in reason

    # Edit file -> new fingerprint -> referencing old `.verify/proof/<old_fp12>/` fails!
    (repo / "src" / "dikw_core" / "mod.py").write_text("v = 2\n", encoding="utf-8")
    vh.write_stamp(repo, stages=["ruff"])
    head_sha, new_fp = vh.compute_tree_fingerprint(repo)
    new_fp12 = new_fp[:12]
    assert new_fp12 != old_fp12
    (repo / ".verify" / "evidence.md").write_text(
        f"VERDICT: PASS\nHEAD-SHA: {head_sha}\nTREE-FINGERPRINT: {new_fp}\n"
        f"TESTS: 5 passed, 0 failed\nTRIGGERED: none: PASS\n"
        f"E2E: `.verify/proof/{old_fp12}/check.log`\n"
        f"VERIFIED-BY: dikw-core-verify,fp:{new_fp12}\n",
        encoding="utf-8",
    )
    ok, reason = vh.verify_evidence(repo)
    assert ok is False
    assert "stale or outside" in reason

    # VERDICT: IN-PROGRESS is rejected everywhere (evidence-check, PreToolUse, Stop).
    _write_valid_verification(vh, repo, verdict="IN-PROGRESS")
    assert vh.verify_evidence(repo)[0] is False
    assert vh.verify_stop_blocked(repo)[0] is False

    # VERDICT: BLOCKED + matching NEEDS-HUMAN.md passes Stop ONLY, rejected by PreToolUse & evidence-check.
    _write_valid_verification(vh, repo, verdict="BLOCKED")
    (repo / ".verify" / "NEEDS-HUMAN.md").write_text(
        f"Blocked on external creds. TREE-FINGERPRINT: {new_fp}\n", encoding="utf-8"
    )
    assert vh.verify_evidence(repo)[0] is False
    assert vh.verify_stop_blocked(repo)[0] is True

    # Commit still blocked on VERDICT: BLOCKED.
    d_commit = vh.evaluate_commit_gate(
        repo,
        command=f"git commit -m 'try' --trailer 'Verified-by: dikw-core-verify,fp:{new_fp12}'",
        mode="enforce",
        session_id="s-blocked-commit",
    )
    assert d_commit.allowed is False

    # Stop blocks without matching NEEDS-HUMAN.md, then allows once VERDICT: BLOCKED +
    # matching NEEDS-HUMAN.md are written for the post-baseline edit fingerprint.
    edit_p = {
        "session_id": "s-blocked-stop",
        "cwd": str(repo),
        "tool_name": "Edit",
        "tool_input": {"file_path": str(repo / "src" / "dikw_core" / "mod.py")},
    }
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(edit_p)))
    assert vh.main(["--repo-root", str(repo), "claude-pretool"]) == 0
    capsys.readouterr()

    # Mutate AFTER PreToolUse recorded the baseline so raw_delta is non-empty.
    (repo / "src" / "dikw_core" / "mod.py").write_text("v = 3\n", encoding="utf-8")
    _, post_fp = vh.compute_tree_fingerprint(repo)
    _write_valid_verification(vh, repo, verdict="BLOCKED")
    (repo / ".verify" / "NEEDS-HUMAN.md").unlink(missing_ok=True)

    monkeypatch.setattr(
        sys, "stdin", io.StringIO(json.dumps({"session_id": "s-blocked-stop", "cwd": str(repo)}))
    )
    assert vh.main(["--repo-root", str(repo), "--mode", "enforce", "claude-stop"]) == 0
    blocked_out = json.loads(capsys.readouterr().out)
    assert blocked_out["decision"] == "block"

    (repo / ".verify" / "NEEDS-HUMAN.md").write_text(
        f"Blocked on external creds. TREE-FINGERPRINT: {post_fp}\n", encoding="utf-8"
    )
    monkeypatch.setattr(
        sys, "stdin", io.StringIO(json.dumps({"session_id": "s-blocked-stop", "cwd": str(repo)}))
    )
    assert vh.main(["--repo-root", str(repo), "--mode", "enforce", "claude-stop"]) == 0
    assert capsys.readouterr().out == ""


# =========================================================================
# Suite 4: Commit message extraction, pre-shlex PowerShell & ci-gate-check
# =========================================================================


def test_commit_message_extraction_variants_and_fail_closed_cases(tmp_path: Path) -> None:
    vh = _load_module()
    repo = _init_git_repo(tmp_path)
    (repo / "hello.py").write_text("x = 2\n", encoding="utf-8")
    _, vb = _write_valid_verification(vh, repo)

    # 1) Claude-style $(cat <<'EOF' ... EOF)
    cmd_cat_heredoc = (
        "git commit -m \"$(cat <<'EOF'\n"
        "feat: claude heredoc\n\n"
        f"Verified-by: {vb}\n"
        "EOF\n)\""
    )
    assert vh.evaluate_commit_gate(repo, command=cmd_cat_heredoc, mode="enforce", session_id="m1").allowed

    # 2) Multi -m
    cmd_multi_m = f"git commit -m 'feat: subject' -m 'Verified-by: {vb}'"
    assert vh.evaluate_commit_gate(repo, command=cmd_multi_m, mode="enforce", session_id="m2").allowed

    # 3) --trailer with `=` and `:`
    for sep in ("=", ": "):
        cmd_tr = f"git commit -m 'feat: trailer' --trailer 'Verified-by{sep}{vb}'"
        assert vh.evaluate_commit_gate(repo, command=cmd_tr, mode="enforce", session_id=f"m3-{sep}").allowed

    # 4) -F <file>
    msg_file = repo / ".verify" / "commit_msg.txt"
    msg_file.write_text(f"feat: from file\n\nVerified-by: {vb}\n", encoding="utf-8")
    cmd_file = f"git commit -F {shlex.quote(str(msg_file))}"
    assert vh.evaluate_commit_gate(repo, command=cmd_file, mode="enforce", session_id="m4").allowed

    # 5) Inline heredoc with -F -
    cmd_inline_hd = f"git commit -F - <<'EOF'\nfeat: inline heredoc\n\nVerified-by: {vb}\nEOF\n"
    assert vh.evaluate_commit_gate(repo, command=cmd_inline_hd, mode="enforce", session_id="m5").allowed

    # 6) Dynamic `-F -` without inline heredoc -> fail-closed
    d_dyn = vh.evaluate_commit_gate(
        repo, command="git commit -F -", mode="enforce", session_id="m6"
    )
    assert d_dyn.allowed is False
    assert "-F -" in d_dyn.message

    # 7) Bare interactive `git commit` -> fail-closed
    d_bare = vh.evaluate_commit_gate(
        repo, command="git commit", mode="enforce", session_id="m7"
    )
    assert d_bare.allowed is False

    # 8) --amend --no-edit with stale fp: in HEAD -> blocked!
    subprocess.run(["git", "add", "hello.py"], cwd=repo, check=True)
    subprocess.run(
        ["git", "commit", "-q", "-m", "feat: old\n\nVerified-by: dikw-core-verify,fp:000000000000"],
        cwd=repo,
        check=True,
    )
    (repo / "hello.py").write_text("x = 3\n", encoding="utf-8")
    new_fp12, _ = _write_valid_verification(vh, repo)
    assert new_fp12 != "000000000000"
    d_amend = vh.evaluate_commit_gate(
        repo, command="git commit --amend --no-edit", mode="enforce", session_id="m8"
    )
    assert d_amend.allowed is False
    assert "does not match" in d_amend.message


def test_powershell_pre_shlex_newline_unescaping_and_trailer_parsing(tmp_path: Path) -> None:
    vh = _load_module()
    repo = _init_git_repo(tmp_path)
    (repo / "hello.py").write_text("x = 2\n", encoding="utf-8")
    _, vb = _write_valid_verification(vh, repo)

    # 1) Double-quoted PowerShell `n`n splits lines so git interpret-trailers finds Verified-by.
    ps_cmd = f'git commit -m "subj`n`nVerified-by: {vb}"'
    d = vh.evaluate_commit_gate(
        repo, command=ps_cmd, mode="enforce", session_id="ps1", windows_shell=True
    )
    assert d.allowed is True, d.message

    # 2) Doubled backtick ``n inside double quotes preserves literal backtick + n.
    segs_double_bt = vh._split_shell_segments_with_ops('git commit -m "a``nb"', windows_shell=True)
    assert segs_double_bt == [(None, ["git", "commit", "-m", "a`nb"])]

    # 3) Single-quoted 'a`nb' is NOT unescaped.
    segs_single = vh._split_shell_segments_with_ops("git commit -m 'a`nb'", windows_shell=True)
    assert segs_single == [(None, ["git", "commit", "-m", "a`nb"])]


def test_ci_gate_check_trailers_gate_locks_and_bot_exemptions(tmp_path: Path) -> None:
    vh = _load_module()
    repo = _init_git_repo(tmp_path)
    base_sha = _git(repo, "rev-parse", "HEAD")

    # Case 1: Normal PR missing Verified-by trailer -> fails.
    subprocess.run(["git", "checkout", "-q", "-b", "pr/missing-trailer"], cwd=repo, check=True)
    (repo / "hello.py").write_text("x = 2\n", encoding="utf-8")
    subprocess.run(["git", "add", "hello.py"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "feat: forgot trailer"], cwd=repo, check=True)
    head_missing = _git(repo, "rev-parse", "HEAD")
    ok, failures, _ = vh.evaluate_ci_gate_check(
        repo, base_sha=base_sha, head_sha=head_missing, pr_author="alice", head_ref="pr/missing"
    )
    assert ok is False
    assert any("Verified-by" in f for f in failures)

    # Case 2: Normal PR with Verified-by trailer modifying locked path without label -> fails;
    # WITH gate-change label -> passes.
    subprocess.run(["git", "checkout", "-q", "-b", "pr/locked", base_sha], cwd=repo, check=True)
    (repo / "AGENTS.md").write_text("# changed\n", encoding="utf-8")
    subprocess.run(["git", "add", "AGENTS.md"], cwd=repo, check=True)
    subprocess.run(
        ["git", "commit", "-q", "-m", "chore: update agents\n\nVerified-by: verify,fp:123456789012"],
        cwd=repo,
        check=True,
    )
    head_locked = _git(repo, "rev-parse", "HEAD")
    ok_no_lbl, fails_no_lbl, _ = vh.evaluate_ci_gate_check(
        repo,
        base_sha=base_sha,
        head_sha=head_locked,
        pr_author="alice",
        head_ref="pr/locked",
        has_gate_change_label=False,
    )
    assert ok_no_lbl is False
    assert any("gate-change" in f for f in fails_no_lbl)

    ok_with_lbl, fails_with_lbl, _ = vh.evaluate_ci_gate_check(
        repo,
        base_sha=base_sha,
        head_sha=head_locked,
        pr_author="alice",
        head_ref="pr/locked",
        has_gate_change_label=True,
    )
    assert ok_with_lbl is True, fails_with_lbl

    # Case 3: dependabot[bot] editing .github/workflows/ci.yml -> exempted from trailer,
    # STILL requires gate-change label!
    subprocess.run(["git", "checkout", "-q", "-b", "pr/dependabot", base_sha], cwd=repo, check=True)
    wf = repo / ".github" / "workflows" / "ci.yml"
    wf.parent.mkdir(parents=True, exist_ok=True)
    wf.write_text("name: CI\n", encoding="utf-8")
    subprocess.run(["git", "add", ".github/workflows/ci.yml"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "chore(deps): bump action"], cwd=repo, check=True)
    head_dep = _git(repo, "rev-parse", "HEAD")

    ok_dep_no_lbl, fails_dep_no_lbl, _ = vh.evaluate_ci_gate_check(
        repo,
        base_sha=base_sha,
        head_sha=head_dep,
        pr_author="dependabot[bot]",
        head_ref="dependabot/github_actions/actions-checkout-7",
        has_gate_change_label=False,
    )
    assert ok_dep_no_lbl is False
    assert any("gate-change" in f for f in fails_dep_no_lbl)
    assert not any("Verified-by" in f for f in fails_dep_no_lbl)

    ok_dep_lbl, fails_dep_lbl, _ = vh.evaluate_ci_gate_check(
        repo,
        base_sha=base_sha,
        head_sha=head_dep,
        pr_author="dependabot[bot]",
        head_ref="dependabot/github_actions/actions-checkout-7",
        has_gate_change_label=True,
    )
    assert ok_dep_lbl is True, fails_dep_lbl

    # Case 4: chore/docker-version-v0.2.8 editing ONLY examples/docker/Dockerfile -> auto-passes;
    # sneaking in src/ edit rejects exemption and fails on missing trailer!
    subprocess.run(
        ["git", "checkout", "-q", "-b", "chore/docker-version-v0.2.8", base_sha],
        cwd=repo,
        check=True,
    )
    df = repo / "examples" / "docker" / "Dockerfile"
    df.parent.mkdir(parents=True, exist_ok=True)
    df.write_text("ARG DIKW_VERSION=0.2.8\n", encoding="utf-8")
    subprocess.run(["git", "add", "examples/docker/Dockerfile"], cwd=repo, check=True)
    subprocess.run(
        ["git", "commit", "-q", "-m", "chore(docker): bump DIKW_VERSION to 0.2.8"],
        cwd=repo,
        check=True,
    )
    head_docker_ok = _git(repo, "rev-parse", "HEAD")
    ok_doc, fails_doc, _ = vh.evaluate_ci_gate_check(
        repo,
        base_sha=base_sha,
        head_sha=head_docker_ok,
        pr_author="github-actions[bot]",
        head_ref="chore/docker-version-v0.2.8",
    )
    assert ok_doc is True, fails_doc

    # Sneak a source file edit onto the same branch -> exemption MUST be rejected.
    (repo / "src").mkdir(exist_ok=True)
    (repo / "src" / "sneaky.py").write_text("evil = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "src/sneaky.py"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "sneak edit"], cwd=repo, check=True)
    head_docker_bad = _git(repo, "rev-parse", "HEAD")
    ok_doc_bad, fails_doc_bad, _ = vh.evaluate_ci_gate_check(
        repo,
        base_sha=base_sha,
        head_sha=head_docker_bad,
        pr_author="github-actions[bot]",
        head_ref="chore/docker-version-v0.2.8",
    )
    assert ok_doc_bad is False
    assert any("Verified-by" in f for f in fails_doc_bad)

    # Ordinary human author or fork repo on chore/docker-version-* is NOT exempted.
    ok_human_doc, fails_human_doc, _ = vh.evaluate_ci_gate_check(
        repo,
        base_sha=base_sha,
        head_sha=head_docker_ok,
        pr_author="alice",
        head_ref="chore/docker-version-v0.2.8",
    )
    assert ok_human_doc is False
    assert any("Verified-by" in f for f in fails_human_doc)

    ok_fork_doc, fails_fork_doc, _ = vh.evaluate_ci_gate_check(
        repo,
        base_sha=base_sha,
        head_sha=head_docker_ok,
        pr_author="github-actions[bot]",
        head_ref="chore/docker-version-v0.2.8",
        head_repo="attacker/dikw-core",
        base_repo="OpenDIKW/dikw-core",
    )
    assert ok_fork_doc is False
    assert any("Verified-by" in f for f in fails_fork_doc)


def test_review_regressions_git_c_file_post_commit_stop_and_merge_base(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    vh = _load_module()
    repo = _init_git_repo(tmp_path)
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()

    # 1) Relative `-F` resolves against Git's `-C` directory, not shell `command_cwd`.
    (repo / "hello.py").write_text("x = 10\n", encoding="utf-8")
    subprocess.run(["git", "add", "hello.py"], cwd=repo, check=True)
    _, vb = _write_valid_verification(vh, repo)
    msg_rel = Path(".verify") / "commit_msg.txt"
    (repo / msg_rel).write_text(f"feat: via -F\n\nVerified-by: {vb}\n", encoding="utf-8")
    # Put a decoy message WITHOUT trailer in `outside_dir` to prove `-C` wins.
    (outside_dir / ".verify").mkdir()
    (outside_dir / msg_rel).write_text("feat: decoy without trailer\n", encoding="utf-8")

    d_git_c = vh.evaluate_commit_gate(
        repo,
        command=f"git -C '{repo}' commit -F .verify/commit_msg.txt",
        mode="enforce",
        session_id="s-git-c-f",
        command_cwd=outside_dir,
    )
    assert d_git_c.allowed is True, d_git_c.message

    # 2) Post-commit Stop: session starts with dirty `hello.py` + untracked `notes.txt`,
    # edits & commits `hello.py` (moving HEAD), then runs Stop -> allows immediately!
    (repo / "notes.txt").write_text("scratch wip\n", encoding="utf-8")
    monkeypatch.setattr(
        sys, "stdin", io.StringIO(json.dumps({"session_id": "s-post-commit", "cwd": str(repo)}))
    )
    assert vh.main(["--repo-root", str(repo), "claude-session-start"]) == 0
    (repo / "hello.py").write_text("x = 11\n", encoding="utf-8")
    subprocess.run(["git", "add", "hello.py"], cwd=repo, check=True)
    _, vb2 = _write_valid_verification(vh, repo)
    commit_cmd = f"git commit -m 'feat: land hello' -m 'Verified-by: {vb2}'"
    pre_p = {
        "session_id": "s-post-commit",
        "cwd": str(repo),
        "tool_name": "Bash",
        "tool_input": {"command": commit_cmd},
    }
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(pre_p)))
    assert vh.main(["--repo-root", str(repo), "--mode", "enforce", "claude-pretool"]) == 0
    subprocess.run(
        ["git", "commit", "-q", "-m", "feat: land hello", "-m", f"Verified-by: {vb2}"],
        cwd=repo,
        check=True,
    )
    capsys.readouterr()
    monkeypatch.setattr(
        sys, "stdin", io.StringIO(json.dumps({"session_id": "s-post-commit", "cwd": str(repo)}))
    )
    assert vh.main(["--repo-root", str(repo), "--mode", "enforce", "claude-stop"]) == 0
    assert capsys.readouterr().out == ""
    assert not (repo / ".verify" / "NEEDS-HUMAN.md").exists()

    # 3) Removing baseline untracked WIP while HEAD stays unchanged MUST reach Stop verification.
    monkeypatch.setattr(
        sys, "stdin", io.StringIO(json.dumps({"session_id": "s-rm-wip", "cwd": str(repo)}))
    )
    assert vh.main(["--repo-root", str(repo), "claude-session-start"]) == 0
    rm_p = {
        "session_id": "s-rm-wip",
        "cwd": str(repo),
        "tool_name": "Bash",
        "tool_input": {"command": "rm notes.txt"},
    }
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(rm_p)))
    assert vh.main(["--repo-root", str(repo), "claude-pretool"]) == 0
    (repo / "notes.txt").unlink()
    (repo / ".verify" / "evidence.md").unlink(missing_ok=True)
    capsys.readouterr()
    monkeypatch.setattr(
        sys, "stdin", io.StringIO(json.dumps({"session_id": "s-rm-wip", "cwd": str(repo)}))
    )
    assert vh.main(["--repo-root", str(repo), "--mode", "enforce", "claude-stop"]) == 0
    assert json.loads(capsys.readouterr().out)["decision"] == "block"

    # 4) Codex without SessionStart baseline fails closed on unattributed dirty tree.
    (repo / "untracked_codex.py").write_text("z = 1\n", encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "stdin",
        io.StringIO(json.dumps({"session_id": "s-codex-nobase", "cwd": str(repo)})),
    )
    assert vh.main(["--repo-root", str(repo), "--mode", "enforce", "codex-stop"]) == 0
    assert json.loads(capsys.readouterr().out)["decision"] == "block"
    (repo / "untracked_codex.py").unlink()

    # 5) Earlier session B's touched_paths must NOT mask a later shell edit by session A.
    (repo / "shared.md").write_text("b1\n", encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "stdin",
        io.StringIO(
            json.dumps(
                {
                    "session_id": "sess-B",
                    "cwd": str(repo),
                    "tool_name": "Edit",
                    "tool_input": {"file_path": str(repo / "shared.md")},
                }
            )
        ),
    )
    assert vh.main(["--repo-root", str(repo), "claude-pretool"]) == 0
    monkeypatch.setattr(
        sys, "stdin", io.StringIO(json.dumps({"session_id": "sess-A", "cwd": str(repo)}))
    )
    assert vh.main(["--repo-root", str(repo), "claude-session-start"]) == 0
    monkeypatch.setattr(
        sys,
        "stdin",
        io.StringIO(
            json.dumps(
                {
                    "session_id": "sess-A",
                    "cwd": str(repo),
                    "tool_name": "Bash",
                    "tool_input": {"command": "python3 -c 'pass'"},
                }
            )
        ),
    )
    assert vh.main(["--repo-root", str(repo), "claude-pretool"]) == 0
    (repo / "shared.md").write_text("a2\n", encoding="utf-8")
    capsys.readouterr()
    monkeypatch.setattr(
        sys, "stdin", io.StringIO(json.dumps({"session_id": "sess-A", "cwd": str(repo)}))
    )
    assert vh.main(["--repo-root", str(repo), "--mode", "enforce", "claude-stop"]) == 0
    assert json.loads(capsys.readouterr().out)["decision"] == "block"
    (repo / "shared.md").unlink()

    # 6) pytest --junitxml / --junit-xml is mutating; normal pytest is read-only.
    assert vh._is_readonly_shell_segment(["pytest", "-q"]) is True
    assert vh._is_readonly_shell_segment(["pytest", "--junitxml=report.xml"]) is False
    assert vh._is_readonly_shell_segment(["pytest", "--junit-xml", "report.xml"]) is False
    assert vh._is_readonly_shell_segment(["python3", "-m", "pytest", "--junit-xml=out.xml"]) is False

    # 7) Backtick-quoted proof path with spaces is preserved intact.
    (repo / "src" / "dikw_core").mkdir(parents=True, exist_ok=True)
    (repo / "src" / "dikw_core" / "app.py").write_text("ok = True\n", encoding="utf-8")
    vh.write_stamp(repo, stages=["ruff"])
    h_sp, fp_sp = vh.compute_tree_fingerprint(repo)
    fp12_sp = fp_sp[:12]
    spaced_proof = repo / ".verify" / "proof" / fp12_sp / "happy path.log"
    spaced_proof.parent.mkdir(parents=True, exist_ok=True)
    spaced_proof.write_text("200 OK\n", encoding="utf-8")
    (repo / ".verify" / "evidence.md").write_text(
        f"VERDICT: PASS\nHEAD-SHA: {h_sp}\nTREE-FINGERPRINT: {fp_sp}\n"
        f"TESTS: 10 passed, 0 failed\nTRIGGERED: secrets-hygiene: PASS\n"
        f"E2E:\n- `.verify/proof/{fp12_sp}/happy path.log` — verified spaced path\n"
        f"- `uv run python tools/check.py`\n"
        f"VERIFIED-BY: check.py,fp:{fp12_sp}\n",
        encoding="utf-8",
    )
    ok_sp, reason_sp = vh.verify_evidence(repo)
    assert ok_sp is True, reason_sp

    # 8) _write_needs_human failure returns False and logs stop-circuit-breaker-write-failed.
    (repo / "src" / "dikw_core" / "app.py").unlink()
    (repo / "src" / "dikw_core").rmdir()
    (repo / "src").rmdir()
    ro_parent = tmp_path / "ro_needs_human"
    ro_parent.mkdir()
    bad_repo = _init_git_repo(ro_parent)
    (bad_repo / ".verify" / "NEEDS-HUMAN.md").mkdir(parents=True)  # directory blocks atomic replace
    saved = vh._write_needs_human(
        bad_repo,
        head_sha="0" * 40,
        fingerprint="f" * 64,
        reasons=["missing stamp"],
        effective_delta={"hello.py"},
    )
    assert saved is False

    # 9) ci-gate-check compares pyproject.toml content against merge-base, not drifted main tip.
    mb_parent = tmp_path / "mb_repo"
    mb_parent.mkdir()
    mb_repo = _init_git_repo(mb_parent)
    (mb_repo / "pyproject.toml").write_text(
        "[project]\nname = 'demo'\ndescription = 'v1'\n\n[tool.pytest.ini_options]\naddopts = '-q'\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "pyproject.toml"], cwd=mb_repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init pyproject"], cwd=mb_repo, check=True)

    # Branch PR off initial main and change ONLY project.description.
    subprocess.run(["git", "checkout", "-q", "-b", "pr/meta"], cwd=mb_repo, check=True)
    (mb_repo / "pyproject.toml").write_text(
        "[project]\nname = 'demo'\ndescription = 'v2'\n\n[tool.pytest.ini_options]\naddopts = '-q'\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "pyproject.toml"], cwd=mb_repo, check=True)
    subprocess.run(
        ["git", "commit", "-q", "-m", "chore: desc\n\nVerified-by: check.py,fp:111122223333"],
        cwd=mb_repo,
        check=True,
    )
    pr_head = _git(mb_repo, "rev-parse", "HEAD")

    # Meanwhile main advances and changes [tool.pytest.ini_options].
    subprocess.run(["git", "checkout", "-q", "main"], cwd=mb_repo, check=True)
    (mb_repo / "pyproject.toml").write_text(
        "[project]\nname = 'demo'\ndescription = 'v1'\n\n[tool.pytest.ini_options]\naddopts = '-ra -q'\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "pyproject.toml"], cwd=mb_repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "main pytest opts"], cwd=mb_repo, check=True)
    drifted_main = _git(mb_repo, "rev-parse", "HEAD")

    ok_mb, fails_mb, _ = vh.evaluate_ci_gate_check(
        mb_repo,
        base_sha=drifted_main,
        head_sha=pr_head,
        pr_author="alice",
        head_ref="pr/meta",
        has_gate_change_label=False,
    )
    assert ok_mb is True, fails_mb
