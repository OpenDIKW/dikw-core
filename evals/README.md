# evals

Retrieval-quality evaluation for `dikw-core`. Datasets live here as a
filesystem convention; `dikw client eval` runs any of them.

## The three-file contract

Any subdirectory of `evals/datasets/` with these three things is a valid
dataset:

```
evals/datasets/<name>/
├── dataset.yaml       # name, description, thresholds
├── corpus/            # *.md — the docs to ingest
└── queries.yaml       # {q, expect_any: [doc_stem, …]} pairs
```

Missing any piece → `dikw client eval` prints a specific error and exits 2.

Each dataset YAML file (`dataset.yaml`, `queries.yaml`, `targets.yaml`, or
`expected.yaml`) may contain up to 4 MiB of UTF-8 input and 100,000 YAML
nodes. A dataset may contain up to 14,000 queries, each with at most 8,192
characters in `q`. Eval rejects an over-limit dataset before embedding.

### `dataset.yaml`

```yaml
name: mvp
description: short human-readable summary
thresholds:
  hit_at_3: 0.80        # optional; runner only asserts on metrics you list
  hit_at_10: 0.80
  mrr: 0.60
```

Supported retrieval metric keys: `hit_at_3`, `hit_at_10`, `mrr`,
`ndcg_at_10`, `recall_at_100` (the latter two are used by the BEIR/CMTEB
calibration datasets such as scifact / cmteb-t2-subset). K-layer synth
thresholds use the `synth/<metric>` namespace, and granularity views may
be namespaced as `chunk/<metric>` / `asset/<metric>`. Unknown keys reject
the dataset. Omitting `thresholds:` entirely is fine — the runner still
computes metrics but `report.passed` is always True (useful for
exploratory datasets you haven't calibrated yet).

### `corpus/`

Any `*.md` under this directory is ingested; subdirectories are fine. File stem (filename without extension) becomes the doc's
identity in `expect_any`.

### `queries.yaml`

```yaml
queries:
  - q: "What does Karpathy mean by deterministic scoping?"
    expect_any: [karpathy-gist, design]   # hit if any stem is in top-k
  - q: "How do I init a wiki?"
    expect_any: [getting-started, README]
```

Semantics: a query is a "hit at k" if *any* stem in `expect_any` appears
in the top-k retrieval result. Paraphrases often live in multiple docs,
and requiring *all* stems would be artificially punitive.

Mark an out-of-domain query with `expect_none: true` (and no `expect_any`).
Doc-level retrieval never abstains, so rank order carries no robustness
signal for these — instead each report row (positive **and** negative)
exposes two absolute-relevance numbers (which describe *different* chunks
once a reranker is active, by design):

- `top1_vec_cosine` — the cosine of the **best text-vector match anywhere in
  the corpus** (max cosine, not necessarily the top-*ranked* hit), so it
  answers "is any chunk close to this query?". This is the OOD signal: with a
  **real** embedder a covered query scores high (~0.7) and an off-corpus one
  low (~0.2). Caveats: text-vector only (the multimodal/asset leg isn't
  probed); `None` for a pure `--retrieval bm25` run (kept embedder-free); and
  under the hermetic `FakeEmbeddings` the cosine is lexical bag-of-words and
  won't separate OOD cleanly — use a real embedder to calibrate.
- `top1_score` — the **top-ranked** hit's fused `Hit.score` (the cross-encoder
  rerank score when the rerank leg ran; otherwise the rank-based RRF score,
  which is ~constant across queries and does *not* encode absolute relevance).

## Usage

```bash
uv run dikw client eval                         # run every packaged dataset
uv run dikw client eval --dataset mvp           # run by name (under evals/datasets/)
uv run dikw client eval --dataset ./my-corpus   # run an arbitrary directory
```

Exit codes: `0` all passed, `1` any threshold failed, `2` bad spec /
dataset not found / no datasets to run.

### Real-vector mode

`dikw client eval` scores against the embedder the **server** is
configured with: the eval runner builds `build_embedder(cfg.provider)`
from the served base's `dikw.yml`, so eval uses the same vector space
the live engine does. Point `dikw serve` (or `serve-and-run`) at a base
whose `dikw.yml` carries a real provider, export the key var its
`provider.embedding_api_key_env` names (e.g. `GITEE_API_KEY`), then run eval
against it:

```bash
uv run --env-file .env dikw client serve-and-run --base ./my-base -- eval --dataset mvp
```

Gotchas around batch size, dimensions, and dim-locking apply — see
[`../docs/providers.md`](../docs/providers.md). (The hermetic
`FakeEmbeddings` path — deterministic bag-of-words, 64 dim, no network —
is the pytest gate's default in `tests/test_retrieval_quality.py`, not a
client flag.)

## Adding a dataset

Three steps:

1. `mkdir -p evals/datasets/<name>/{corpus,}`
2. Drop markdown files into `corpus/`; write `queries.yaml` with 5-20
   Q/A pairs (4 exact-fact + 3 paraphrase + 3 synthesis is a reasonable
   mix for retrieval).
3. First run: `uv run dikw client eval --dataset <name>` — skip thresholds in
   `dataset.yaml` or leave them loose. Observe the numbers, then edit
   `dataset.yaml` to leave ~1-2 queries of slack below the observed
   values so corpus tweaks don't flake the gate while a real regression
   still fails it.

## Public benchmarks

Two converters under [`tools/`](./tools/) materialise public bundles
into the three-file shape above. Once the directory exists,
`dikw client eval` picks it up automatically — there is no runtime format
plugin.

### BEIR (English) — e.g., SciFact

Bundle source: <https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/>

```bash
curl -L https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip \
    -o /tmp/scifact.zip
unzip /tmp/scifact.zip -d /tmp/scifact-src/
uv run python evals/tools/convert_beir.py \
    --source /tmp/scifact-src/scifact/ \
    --out evals/datasets/scifact/ \
    --baseline-bm25-ndcg10 0.665   # BEIR paper baseline; printed in dataset.yaml
```

The committed `evals/datasets/scifact/dataset.yaml` carries the
`published_baselines` block and the regen command; `corpus/` and
`queries.yaml` are gitignored — re-run the converter locally.

### CMTEB (Chinese) — e.g., T2Retrieval subset

CMTEB corpora are huge (T2Retrieval ~2.3M passages); the converter
adds **stratified sampling** that always preserves every passage
referenced by a positive qrel:

```bash
huggingface-cli download C-MTEB/T2Retrieval --repo-type dataset \
    --local-dir /tmp/t2-src/
# Convert any parquet shards to BEIR-shape JSONL first if needed
# (one-liner with pandas.to_json).
uv run python evals/tools/convert_cmteb.py \
    --source /tmp/t2-src/ \
    --out evals/datasets/cmteb-t2-subset/ \
    --sample-size 5000 \
    --random-seed 42
```

The seed and source totals land in the generated `dataset.yaml`'s
`_sampling` block so re-runs against the same source bundle reproduce
the same sample.

### Running with real embeddings + ablation

After conversion, run all three retrieval modes for an apples-to-apples
comparison against published BM25 baselines:

```bash
uv run --env-file scratch-bench-base/.env \
    dikw client serve-and-run --base ./scratch-bench-base -- \
    eval --dataset scifact --retrieval all
```

See [`docs/providers.md`](../docs/providers.md#public-benchmark-calibration-with-gitee-ai)
for the donor-base setup against Gitee AI (the cheapest currently-tested
embedder for benchmark-scale work).

### Tuning RRF for your corpus

Tune the fusion weights by editing the `retrieval:` block in your
base's `dikw.yml`, then re-run `dikw client eval --dataset <name>
--retrieval all` to compare. These are **search-time** knobs, read live
each run, so re-running under the default `--cache read_write` is safe and
fast (the snapshot is reused, only the ranking is recomputed). The one
exception is `cjk_tokenizer`: it is **ingest-time** (baked into the FTS
index), so it is part of the snapshot cache key — changing it
automatically forces a fresh snapshot. Pin the winning combination:

```yaml
retrieval:
  rrf_k: 60
  bm25_weight: 0.5          # raise for keyword-heavy corpora
  vector_weight: 1.0
  cjk_tokenizer: jieba      # required for CJK — see providers.md gotcha #7
```

See [`docs/providers.md`](../docs/providers.md#tuning-rrf-weights-for-your-corpus)
for the step-by-step and [`BASELINES.md`](./BASELINES.md) for the
SciFact sweep that picked the shipped defaults. (`evals/tools/sweep_rrf.py`
re-fuses cached rankings offline, but the raw dump it consumes is no
longer emitted by `dikw client eval` — the `--dump-raw` flag was dropped
in the client/server migration.) The CMTEB v1 baseline lists the CJK
tokenizer gap; re-runs under `cjk_tokenizer: jieba` are expected to lift
BM25 from 0.03 toward the published 0.5 range.

### Proving a synth-quality change (A/B)

`synth` is non-deterministic (the LLM), so one before/after eval can't tell a
real gain from ±0.05 run-to-run noise. `evals/tools/ab_experiment.py` runs the
same `--eval synth` run N times per arm and compares the two arms with a Welch
two-sample t-test + a direction-aware ship gate (`p < p_max` **and**
`improvement > effect_min`). Drive the git state yourself — the harness can't
rebuild the code:

```bash
# on the baseline commit:
uv run python evals/tools/ab_experiment.py collect \
    --base <base> --dataset mvp --arm baseline --runs 3 --exp evals/experiments/<name>
# check out the intervention commit, then:
uv run python evals/tools/ab_experiment.py collect \
    --base <base> --dataset mvp --arm intervention --runs 3 --exp evals/experiments/<name>
# offline pure stats → writes result.json + prints the ship/regress table:
uv run python evals/tools/ab_experiment.py compare --exp evals/experiments/<name>
```

`collect` needs a live LLM in the base's `dikw.yml`; `compare` is offline. The
verdict (`result.json` `shipped` / `regressed`) is what an optimization PR cites
in `BASELINES.md`. Developer tooling — not on any CI gate.

### Comparing models horizontally

A/B above proves *one code change* on a fixed model. To instead pick **between
models** — `bge-m3` vs `Qwen3-Embedding-0.6B`, DeepSeek vs MiniMax —
`evals/tools/compare_models.py` runs the same dataset against N "arms" and
prints an arm-by-metric matrix (best per metric marked, direction-aware). Each
arm carries its **own** full `provider:` block, so two arms on the same
protocol resolve distinct keys via their `*_api_key_env` — no `os.environ`
juggling.

```bash
# Embedding comparison via retrieval eval (deterministic, 1 run/arm):
uv run --env-file .env python evals/tools/compare_models.py compare \
    --spec embed-arms.yaml --exp evals/experiments/embed-bgem3-vs-qwen

# LLM comparison via synth eval (N runs/arm + Welch t-test vs the first arm):
uv run --env-file .env python evals/tools/compare_models.py compare-synth \
    --spec llm-arms.yaml --exp evals/experiments/llm-deepseek-vs-minimax --runs 5
```

The arms-spec (`dataset` / `mode` / `runs` / `judge` / `arms[]`, first arm =
baseline) and worked example specs live in
[`../docs/providers.md`](../docs/providers.md#horizontal-model-comparison).
`compare` needs `mode: retrieval`; `compare-synth` needs `mode: synth` on a
dataset that declares the synth mode (the packaged `mvp` set does). An
`openai_codex` arm is rejected (OAuth, no env key). Developer tooling — not on
any CI gate.

### Comparability caveats

These numbers are **calibration**, not exact reproduction. See
[`docs/eval-plan.md`](../docs/eval-plan.md#公开-benchmark-校准) for
the full list (chunking at 900 tokens, FTS5 vs Anserini BM25, RRF
weights tuned per-corpus, embedding dimension choice). The useful
signal is the *trend* — does dikw's bm25 land near published BM25,
does hybrid actually win — not the third decimal place.

## See also

- [`docs/eval-plan.md`](../docs/eval-plan.md) — why retrieval-only Phase
  A, when to revisit LLM-as-judge.
- [`docs/providers.md`](../docs/providers.md) — per-vendor config for
  real-vector eval.
- `src/dikw_core/eval/` — the runner, metrics, and dataset loader.
