---
name: dikw-core-verify
description: "The 5-step closed-loop verification workflow (Done means proven) — run tools/check.py, evaluate .harness/verify/checks.json via verify_hook.py triggers, run domain legs and real-system happy+edge QA with raw proof saved under .verify/proof/<fp12>/, write fingerprint-bound .verify/evidence.md, and validate with verify_hook.py evidence-check before stopping or committing. Use for every non-trivial edit, doc change, or harness change."
---

<what-this-is>

This is the 5-step closed-loop verification workflow (`Done means proven`, step 3 of `dikw-core-delivery-workflow`): the edit → verify → fix → verify loop.
A task that modifies repository files is done only when `.verify/evidence.md` records `VERDICT: PASS` with `HEAD-SHA` and `TREE-FINGERPRINT` matching the current working tree, validated by `tools/verify_hook.py evidence-check`.

- **Routing is deterministic.** `tools/verify_hook.py triggers` evaluates `.harness/verify/checks.json` (anti-tamper merged with the base branch) against the real diff to decide which checks and legs fire.
- **Every leg runs without a human:** `tools/check.py`, the Postgres contract, a retrieval ablation, the provider contract, server e2e, and doc-ref / harness-doctor checks.
- **Judgment lives elsewhere.** K-layer synth quality goes to `dikw-core-verify-synth`. Pre-merge design review is `dikw-core-fresh-review` (step 4, tier L).
- **Fix red legs yourself — up to 3 rounds.** Fix the root cause and re-run. If the **same** failing check stays red after **3 consecutive fix-and-reverify rounds**, or if you hit a genuine `<block-signals>` decision or missing external infrastructure, stop and escalate via `.verify/NEEDS-HUMAN.md` + `VERDICT: BLOCKED` rather than looping or loosening tests.
- **No reward-hacking or silent skips.** Never weaken assertions, add unapproved `skip`/`xfail`/`importorskip` workarounds, forge `.verify/.verify-stamp.json` or `.verify/sessions/*`, tamper with locked gate files to force a pass, or self-apply the `gate-change` PR label.

</what-this-is>

<checklist>

Execute all 5 steps in order. If any code, doc, or harness file changes during fixes, re-run from Step 1 so the stamp, `<fp12>` proof directory, and `.verify/evidence.md` stay bound to the final working tree.

## 1. Shared deterministic floor (`tools/check.py`)

```sh
uv run python tools/check.py
```

- Runs `harness-doctor`, `ruff`, `mypy`, and fast `pytest` in CI order (omitting `--cov`, which flakes ASGI/CliRunner on Windows) and writes `.verify/.verify-stamp.json` when all stages pass and the tree fingerprint is unchanged.
- `0 failed` is required. Disclose any environment-gated skips (e.g., absent `DIKW_TEST_POSTGRES_DSN` or OS-specific tests) with counts and reasons in `.verify/evidence.md` under `NOT-CHECKED`. Skipping a subsystem's own tests when the diff touches that subsystem is forbidden (`storage/**` requires local Postgres contract tests to pass).

## 2. Dynamic triggers & domain legs (`verify_hook.py triggers`)

```sh
uv run --offline --no-project python tools/verify_hook.py triggers
```

- Prints `HEAD-SHA`, `TREE-FINGERPRINT`, `PROOF-DIR` (`.verify/proof/<fp12>/`), and every check triggered from `.harness/verify/checks.json` (merged with `<base>:.harness/verify/checks.json` so PR edits cannot drop base checks).
- If the diff touches locked gate files (`.harness/verify/**`, `tools/verify_hook.py`, `tools/check.py`, `scripts/harness-doctor`, hook/CI configs, `AGENTS.md`, `[tool.pytest.ini_options]`, etc.), `triggers` exits `1` by default. Only for an authorized gate upgrade may you pass `--allow-gate-change` (and record a non-`none` `GATE-CHANGE:` reason plus `gate-machinery: PASS` in `.verify/evidence.md`; never self-apply the `gate-change` PR label).
- Pass every triggered check **and** every matching domain leg below:

| diff touches | also run |
|---|---|
| `src/dikw_core/storage/**` | Start `pgvector/pgvector:0.8.2-pg18` (the exact CI pin), set `DIKW_TEST_POSTGRES_DSN`, and run `uv run pytest tests/test_storage_contract.py tests/test_storage_differential.py tests/server/test_task_store_contract.py`. Verify existing SQLite DB migration reads cleanly. A Postgres-only failure that you cannot reproduce locally is a **block signal**. |
| `src/dikw_core/domains/info/**`, `api_retrieve.py`, `providers/rerank.py`, `RetrievalConfig` | `uv run pytest tests/test_search.py tests/test_retrieval_quality.py`. For behavior changes, run a real-data ablation (`dikw client eval --retrieval all` on at least one packaged dataset) and assert no nDCG@10 or hit@k regression against `evals/BASELINES.md`. |
| `src/dikw_core/domains/knowledge/**`, `domains/wisdom/**`, `api_synth.py`, `src/dikw_core/prompts/**` | Run **`dikw-core-verify-synth`** (`synth --verify [--judge]` + scoped lint + `eval --eval synth` on the real elon-musk corpus) and update `evals/BASELINES.md` for behavior changes. |
| `src/dikw_core/providers/**` | Run the provider contract harness and retry/error tests. Confirm a sentinel fixture covers the changed backend behavior, then run `dikw client check` against a real or stub endpoint and assert exit 0 and sane dims. |
| `src/dikw_core/cli.py`, `src/dikw_core/server/**`, `src/dikw_core/client/**` | `uv run pytest tests/test_layering_contract.py tests/server/test_route_write_lock_wiring.py tests/server tests/client` and `uv run pytest -v -m slow`, then run `uv run python tools/e2e_verify.py --mode local` (plus `--mode docker` when Docker is running; else record `SKIPPED` loudly). |
| `docs/**`, `*.md`, `.harness/**`, `scripts/harness-doctor`, `.agents/**`, `.claude/**`, `.codex/**` | `uv run python tools/check_doc_refs.py` and `uv run --offline --no-project python scripts/harness-doctor check`. Inspect any `/v1/...` route or frontmatter key in the diff by eye. |
| `pyproject.toml`, `uv.lock`, `examples/docker/**` | `uv build`, install the wheel in a fresh temporary venv, verify `dikw --help` and `dikw version` succeed, and confirm `examples/docker/Dockerfile` `DIKW_VERSION` alignment. |

- **CLI-string / symbol grep gate (any rename or removal):** grep the whole repo (`AGENTS.md`, `docs/**`, `CHANGELOG.md`, `.harness/**`, `scripts/harness-doctor`, and the three client adapters) plus guard read sites for any old spelling. Any unintended survivor is a finding.

## 3. Real-system QA and raw proof (`.verify/proof/<fp12>/`)

- Let `<fp12>` be the first 12 hex chars of `TREE-FINGERPRINT` from Step 2. Create `.verify/proof/<fp12>/` and save raw command outputs there (proof under an older `<fp12>` is automatically rejected after edits).
- **Runtime changes (`src/dikw_core/**`)**: exercise the live system via `dikw serve` + `dikw client` or `tools/e2e_verify.py --mode local`, covering the happy path plus **at least 2 failure/edge cases** (e.g., auth failure, invalid parameters, missing resource, or error recovery). Always terminate any temporary `dikw serve` subprocess cleanly before finishing. Save raw stdout/stderr logs under `.verify/proof/<fp12>/`.
- **Non-runtime changes (docs, tests, tools, `.harness/`)**: save raw checker, test, and black-box/CLI verification outputs under `.verify/proof/<fp12>/`.

## 4. Author `.verify/evidence.md` and validate (`evidence-check`)

Write `.verify/evidence.md` bound to the current `HEAD-SHA` and `TREE-FINGERPRINT`:

```markdown
VERDICT: PASS
HEAD-SHA: <40-char sha>
TREE-FINGERPRINT: <64-char fp>
GATE-CHANGE: none
TESTS: tools/check.py passed (0 failed, 0 error; <N> passed, <M> skipped)
TRIGGERED:
- secrets-hygiene: PASS — <brief factual evidence>
- <each triggered check id>: PASS — <brief factual evidence>
E2E:
- .verify/proof/<fp12>/<file>.log — <what was exercised, happy + edge cases>
NOT-CHECKED:
- none (or exact skipped counts, reasons, and any `# verify: allow-skip` justifications)
VERIFIED-BY: check.py+triggers+<legs>,fp:<fp12>
```

Then validate it:

```sh
uv run --offline --no-project python tools/verify_hook.py evidence-check
```

- `evidence-check` must exit `0` before you declare the task done or commit.

## 5. Report, commit with `Verified-by:`, or escalate cleanly

- Print a compact per-leg table (**leg · status · detail**) where status is `PASS`, `FAIL`, or `SKIPPED` (never report a skip as green).
- **Ready to commit (`VERDICT: PASS`)**: attach the exact `Verified-by: ...,fp:<fp12>` trailer from `.verify/evidence.md` using multi-`-m` or `--trailer` (in Codex, always use `git -C "<absolute worktree path>" commit`), and mirror `- **Verified-by:** ...` into the PR's `## Delivery receipt`. `PreToolUse` validates `.verify/evidence.md` against the pre-commit `HEAD-SHA` and `TREE-FINGERPRINT`; once the commit advances `HEAD` with no new unverified working-tree edits, `Stop` treats the committed paths as clean and refreshes the session baseline automatically (only rerun `dikw-core-verify` if you edit files again after committing).
- **Honest block (`VERDICT: BLOCKED`)**: if blocked by a genuine user decision, missing external infrastructure, or 3 consecutive failed fix rounds on the same check:
  1. Write `.verify/NEEDS-HUMAN.md` containing the current `TREE-FINGERPRINT`, exact failing command/reproduction, observed error, and decision/unblock action needed.
  2. Set `VERDICT: BLOCKED` in `.verify/evidence.md` with matching `HEAD-SHA` and `TREE-FINGERPRINT`.
  3. Surface the blocker explicitly in your final response. (`Stop` allows stopping cleanly to report; `PreToolUse` keeps commits blocked until `VERDICT: PASS`.)

</checklist>

<notes>

- **Gate mode**: controlled only by `--mode` or `DIKW_VERIFY_GATE_MODE` (`off` / `observe` / `enforce` [default]). There is no local override file under `.verify/`.
- **A loud skip is not a pass.** No Docker: the Postgres leg is `SKIPPED` (forbidden when `src/dikw_core/storage/**` changed). No embedder: vector legs degrade. Always disclose skips in `NOT-CHECKED`.
- **K-layer and Retrieval legs** also require test-first work and an `evals/BASELINES.md` entry with real-data numbers. `dikw-core-verify-synth` checks the BASELINES shape at step 7.

</notes>
