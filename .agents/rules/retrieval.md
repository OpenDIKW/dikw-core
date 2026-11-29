---
trigger: glob
globs: "**/src/dikw_core/domains/info/**,**/src/dikw_core/api_retrieve.py,**/src/dikw_core/providers/rerank.py,**/src/dikw_core/eval/**,**/src/dikw_core/server/routes_retrieve.py,**/src/dikw_core/config.py,**/tests/test_search*.py,**/tests/test_retrieval*.py,**/tests/test_rerank*.py,**/tests/test_sweep_rrf*.py,**/tests/test_eval*.py,**/evals/*.md"
---

# Retrieval: Karpathy's rule and the rerank stage

Read these rules before changing search, fusion, rerank, retrieval config, or eval.

- **Karpathy's rule on read path** (`docs/adr/0006-reranker-deterministic-scoping.md`): scoping is deterministic; generative reasoning is probabilistic and forbidden on the read path. `retrieve` returns ranked chunks + page refs only (no answer synthesis), and W layer is hand-written. Cross-encoder reranking is deterministic `(query, chunk) -> relevance` scoring; **LLM-as-reranker is forbidden**.
- **Rerank stage contract**: reorder fused candidates inside `HybridSearcher.search` only **after** RRF fusion + source-diversity penalty and **before** `[:limit]` truncation (window `max(rerank_candidate_k, limit)`, reusing materialized chunk records; `Hit.score` becomes the rerank score). Keep storage adapters and `retrieve` response shape unchanged. Batch by `rerank_batch_size`; build per call (`api.retrieve` / `eval/runner.py`) and close in `finally`. `rerank_enabled` defaults `True` (`provider.rerank` is opt-in; `False` is the eval kill switch). Wiring and vendor defaults: `docs/providers.md`.
- **Read-path error classification**: in hybrid mode, transient rerank or query-embedding failures (`TransientProviderError`: 5xx, 408/429, timeout, connect drop) degrade to the remaining legs (fused order or FTS + graph) and log at **ERROR** (no 500). Single-leg `vector`/`bm25` ablations must re-raise to preserve eval purity. Permanent `ProviderError` (401/403/404, bad model/key) always propagates.
- **Silent-off visibility**: when `rerank_enabled=True` but `provider.rerank` is unset, log one **WARNING** per retrieve so the inactive leg is visible.
