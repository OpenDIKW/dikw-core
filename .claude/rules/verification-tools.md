---
paths:
  - "tools/**"
  - "tests/test_e2e_verify_*.py"
  - ".github/workflows/**"
  - ".pre-commit-config.yaml"
  - ".harness/**"
  - "scripts/harness-doctor"
  - "AGENTS.md"
---

# Local gate, verify hooks, and real-environment e2e

Read this rule before changing `tools/check.py`, `tools/e2e_verify.py`, `tools/verify_hook.py`, `.harness/**`, `scripts/harness-doctor`, `AGENTS.md`, or CI.

- **`tools/check.py` floor**: single pre-commit local gate mirroring CI order (`harness-doctor`, ruff, mypy, pytest), intentionally omitting `--cov` (flakes ASGI/CliRunner on Windows). Writes `.verify/.verify-stamp.json` only when all stages pass and the tree fingerprint stays unchanged.
- **Runtime state under `.verify/`**: gitignored per-worktree state (`.verify-stamp.json`, `sessions/<sid>.json`, `proof/<fp12>/`, `evidence.md`, `NEEDS-HUMAN.md`, `gate.log`). Gate mode is controlled solely by `--mode` or `DIKW_VERIFY_GATE_MODE` (`off` / `observe` / `enforce` [default]); never add a local file override.
- **`PreToolUse` & `Stop` gates (`tools/verify_hook.py`)**:
  - `PreToolUse` inspects `git commit` by the command's actual target worktree (never skipping `dikw-core` commits launched from another cwd, never blocking `dikw-web` commits) and requires a matching stamp, `VERDICT: PASS` `.verify/evidence.md`, and `Verified-by: ...,fp:<fp12>` trailer (parsed via `git interpret-trailers`, or explicit `Verified-by: none - <reason>` / `[skip-verify: <reason>]`). Non-commit git commands are not blocked by the commit gate, except `gh` attempts to add the `gate-change` PR label, which are always denied.
  - `Stop` compares current tree digests against the session baseline (`effective_delta`), subtracting other active sessions' `touched_paths` for safe Swarm/multi-workspace operation, refreshes the baseline on clean/PASS turns, accepts `VERDICT: BLOCKED` with matching `.verify/NEEDS-HUMAN.md`, and trips a 3-block circuit breaker.
  - In Codex, always use `git -C "<absolute worktree path>" commit`.
- **Tamper-resistant CI gates**: `.github/workflows/gate-integrity.yml` (Required Status Check `Gate integrity (no reward-hacking)`) and `.github/workflows/eval-gate.yml` run base-controlled scripts to verify `Verified-by:` trailers and require the human-applied `gate-change` PR label whenever locked gate files, `[tool.pytest.ini_options]`, or unannotated test skips change. Never switch them to run PR-side scripts.
- **Real-environment e2e (`tools/e2e_verify.py`)**: spins a throwaway server and asserts live Typer-tree coverage of every `dikw client` verb (new verbs must add an e2e step); real-provider legs run when the active profile's key vars are set in the process environment or `.env` (process env wins), else SKIP loudly. `--mode docker` builds from the local working tree.
- **Config & workflows**: ruff/mypy/pytest settings live in `pyproject.toml`; CI, gate integrity, nightly Docker e2e, and trusted PyPI release live in `.github/workflows/{ci,gate-integrity,e2e-nightly,release}.yml`.
