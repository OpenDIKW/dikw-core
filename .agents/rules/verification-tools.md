---
trigger: glob
globs: "**/tools/**,**/tests/test_e2e_verify_*.py,**/.github/workflows/**,**/.pre-commit-config.yaml"
---

# Local gate and real-environment e2e

Read this rule before changing `tools/check.py`, `tools/e2e_verify.py`, `tools/verify_hook.py`, or CI.

- **`tools/check.py` floor**: single pre-commit local gate mirroring CI order (`harness-doctor`, ruff, mypy, pytest), intentionally omitting `--cov` (flakes ASGI/CliRunner on Windows). Writes `.claude/.verify-stamp.json` only when all stages pass and the working tree stayed unchanged.
- **Commit hook (`tools/verify_hook.py`)**: controlled by `DIKW_VERIFY_GATE_MODE` (`off` / `observe` / `enforce` [default]); blocks unverified commits (exit 2) unless the stamp matches tree + staged content, `[skip-verify: <reason>]` is present, or the session hit the 2-block escape hatch. In Codex, always use `git -C "<absolute worktree path>" commit`.
- **Tamper-resistant eval gate**: `.github/workflows/eval-gate.yml` runs on `pull_request_target` with read-only `contents` permission, checking out the base commit and fetching PR diffs only so `tools/check_baselines.py` stays base-controlled (never switch it to run PR-side scripts).
- **Real-environment e2e (`tools/e2e_verify.py`)**: spins a throwaway server and asserts live Typer-tree coverage of every `dikw client` verb (new verbs must add an e2e step); real-provider legs run when the active profile's key vars are set in the process environment or `.env` (process env wins), else SKIP loudly. `--mode docker` builds from the local working tree.
- **Config & workflows**: ruff/mypy/pytest settings live in `pyproject.toml`; CI, nightly Docker e2e, and trusted PyPI release live in `.github/workflows/{ci,e2e-nightly,release}.yml`.
