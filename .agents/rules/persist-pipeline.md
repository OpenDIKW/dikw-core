---
trigger: glob
globs: "**/src/dikw_core/domains/data/**,**/src/dikw_core/domains/trash.py,**/src/dikw_core/domains/wisdom/persist.py,**/src/dikw_core/domains/knowledge/page_index.py,**/src/dikw_core/domains/knowledge/synthesize.py,**/src/dikw_core/domains/knowledge/lint_fix.py,**/src/dikw_core/domains/info/embed.py,**/src/dikw_core/domains/info/chunk.py,**/src/dikw_core/api_core.py,**/src/dikw_core/api_ingest.py,**/src/dikw_core/api_synth.py,**/src/dikw_core/api_lint.py,**/src/dikw_core/api_wisdom.py,**/src/dikw_core/api_delete.py,**/src/dikw_core/server/ingest_op.py,**/src/dikw_core/server/wisdom_op.py,**/src/dikw_core/server/delete_op.py,**/src/dikw_core/storage/base.py,**/src/dikw_core/storage/sqlite.py,**/src/dikw_core/storage/postgres.py,**/tests/test_ingest*.py,**/tests/test_embed*.py,**/tests/test_persist*.py,**/tests/test_write_path*.py,**/tests/test_synth_persist*.py,**/tests/test_trash*.py,**/tests/test_delete_page*.py"
---

# Write paths: persist pipeline, soft delete, and recovery

Read before changing D/K/W write paths, embedding, soft delete, trash, or `Storage.delete_document`.

## Write and embed pipeline

- **Idempotent ingest**: skip unchanged content hashes unless stored `mtime <= 0` (self-heal once); fall back to wall-clock if unusable, keeping existing positive mtime on unchanged re-persist.
- **Single write entry**: `persist_source` (D), `persist_knowledge` (K), `persist_wisdom` (W) own `upsert_document` -> `chunk_markdown` -> `replace_chunks` -> inline embed -> `replace_links_from` / `replace_provenance_from`. `api.ingest` scans `<base>/sources/` only, bulk-embeds at end, and runs one cross-layer `list_chunks_missing_embedding` resume scan.
- **Embed version isolation**: only `ingest` may register/activate `embed_versions`. `synth`, `lint apply`, and `write_wisdom_page` inline-embed only when wired and active `(provider, model)` matches `cfg.provider` (unless `no_embed=True`); defer on drift instead of mixing vector spaces.
- **Error classification**: retry/skip per batch only on `TransientProviderError` (5xx/408/429/timeout/connect/parse; retry WARNING, exhausted ERROR, `chunks_pending_embedding > 0`). Permanent `ProviderError` (401/403/404, bad key/model) fails fast. Deferring embed logs one WARNING.
- **Commit marker & cancel safety**: `documents.active=True` is valid only after full completion. All four write entries (`api.ingest`, `write_wisdom_page`, `synth`, `lint_apply`) must `deactivate_document(doc_id)` on hard exceptions and in `except asyncio.CancelledError:` (then re-raise); transient embed skips stay `active=True`. Exclude failed pages from success counts (`persist_errors`); synth also logs `synth_source_failed` (last-writer-wins) invalidating `synth_source_done`. See `docs/architecture.md`.

## Soft delete, trash, and recovery

- **Purge-first soft delete**: every delete (K lint `delete_page`, D/K/W `api.delete_page` / `dikw client delete`) calls `storage.delete_document(doc_id)` **first**, then `move_to_trash` (`domains/trash.py`) to `<base>/trash/<rel_path>` with `trashed: {at, reason[, proposal_id]}` frontmatter (`.tmp` atomic replace + rollback; `.<UTC-timestamp>[.NNN]` suffix). `api.delete_page` raises `PageNotFound` if unregistered, sets `trashed_to=None` if gone, and reports `inbound_broken`.
- **Virtual tables & inbound edges**: `Storage.delete_document(doc_id)` explicitly cleans SQLite virtual tables (`documents_fts`, `vec_chunks_v*`); Postgres uses FK cascade + explicit `links`/`provenance` deletes. Never cascade-edit referring pages; dangling links stay `broken_wikilink`.
- **Offline edits & recovery** (`docs/adr/0005-filesystem-source-of-truth-reconciliation-and-deletion.md`): hand-edited, deactivated, or restored K/W files re-index via `stale_index` / `untracked_file` lint (`dikw client lint propose` -> `dikw client lint apply`), no synth; D sources self-heal on `dikw client ingest`. Out-of-order wikilinks (`A` before `[[B]]`) stay stale until `A` re-projects.
