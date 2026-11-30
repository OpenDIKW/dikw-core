# dikw-core contributor instructions

## Start each new session

The SessionStart hook runs the repository's compatibility check. If this session has no `harness-doctor: OK` receipt, run the following command from the current worktree root before working.

```sh
uv run --offline --no-project python scripts/harness-doctor check
```

If the check reports drift, inspect the named paths. Preserve intentional edits in `.harness/`, run the same command with `sync`, then repeat `check`. Reconcile unregistered files by hand. The check is read-only. A missing runtime or an untrusted hook needs a new check before claiming success.

Before designing or editing a file, run `uv run --offline --no-project python scripts/harness-doctor rules <path> [<path> ...]` from the root and read **every** returned file. Use this lookup for planned files and when the client omits automatic path rules. Edit the canonical bodies, scope patterns, agent definitions and hooks under `.harness/`. Regenerate and check the adapters in the same change.

## Working agreement

- Write plans and reports in Chinese. Use English for code, identifiers, commits and PR titles. Use `CONTEXT.md` for domain language.
- Read `docs/design.md` before changing the K or W layers. Use deterministic scoping for retrieval and probabilistic reasoning for synth. Existing Markdown, wikilinks and provenance edges are user-facing contracts.
- Preserve the client/server import boundaries and the Storage Protocol: `api.py` stays a thin re-export facade (place verb implementations in acyclic `api_*.py` modules that never import `api.py`), and `client/*` must never import `dikw_core.{api,storage,providers,server,eval}` (full module map in `docs/architecture.md`). New adapter behavior needs the shared storage contract and the real Postgres leg.
- Reproduce bugs with a failing test. K-layer and Retrieval changes require test-first work and a real-data entry in `evals/BASELINES.md`. For K, include the elon-musk baseline and seven synth metrics. For retrieval, compare packaged datasets. See `docs/eval-plan.md`.
- For a non-trivial change follow `dikw-core-delivery-workflow`, including the risk-tier reviews, resumable `.claude/delivery/<branch>.md`, and the PR's **Delivery receipt**. A high-risk design review starts with a fresh reviewer and the project's design-invariant rubric.
- State material assumptions. Keep the change scoped, verify evidence from this run, and continue until the requested completion condition. Ask when a decision blocks progress.
- The delivery workflow covers commit, push, PR, reviewed squash merge and branch cleanup. Never force-push. Keep real credentials in the local environment.
- Close reports with decisions needed, changes and findings.

## Done means proven (Verify)

- A task that modifies repository files is done only when `.verify/evidence.md` records `VERDICT: PASS` with `HEAD-SHA` and `TREE-FINGERPRINT` matching the current working tree — never when a change merely looks done.
- Before committing and before declaring any edit finished (including doc-only or `.harness/` edits), run the `dikw-core-verify` skill end-to-end:
  1. Run `uv run python tools/check.py` (`0 failed` required; writes `.verify/.verify-stamp.json`). Environment-gated skips (e.g., absent `DIKW_TEST_POSTGRES_DSN` or OS-specific tests) must be disclosed with counts and reasons in `evidence.md`, and are forbidden when the diff touches that subsystem (`storage/**` requires local Postgres contract tests to run and pass).
  2. Run `uv run --offline --no-project python tools/verify_hook.py triggers` and pass every check the diff triggers.
  3. Exercise the real system for runtime changes (`src/dikw_core/**`) via `dikw serve` / `dikw client` or `tools/e2e_verify.py` — covering the happy path plus at least 2 failure/edge cases, shutting down temporary servers cleanly — and save raw outputs under `.verify/proof/<fp12>/` (for non-runtime edits, save checker outputs there).
  4. Author `.verify/evidence.md` and validate it with `uv run --offline --no-project python tools/verify_hook.py evidence-check`.
- Never weaken assertions, add unapproved `skip`/`xfail` workarounds, forge `.verify/.verify-stamp.json` / `.verify/sessions/*`, edit `.harness/verify/`, `tools/verify_hook.py`, `tools/check.py`, `scripts/harness-doctor`, or hook/CI configs to force a pass, or attach the `gate-change` PR label yourself (authorized gate upgrades require `triggers --allow-gate-change`, a `GATE-CHANGE:` explanation in `evidence.md`, and asking the human maintainer to apply the `gate-change` label).
- If blocked by a genuine user decision (`<block-signals>`), missing external infrastructure, or 3 consecutive failed fix rounds on the same check, record the reproduction and decision needed in `.verify/NEEDS-HUMAN.md`, set `VERDICT: BLOCKED` in `.verify/evidence.md`, and surface it in your reply (commits remain blocked until `VERDICT: PASS`).
- Every `git commit` (use `git -C "<absolute worktree path>" commit` in Codex, and multi-`-m` or `--trailer` across shells) must carry the matching `Verified-by: ...,fp:<fp12>` trailer from `.verify/evidence.md` (or `Verified-by: none - <reason>` when explicitly exempted), mirrored into the PR's `## Delivery receipt`.
