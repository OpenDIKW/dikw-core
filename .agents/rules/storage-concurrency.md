---
trigger: glob
globs: "**/src/dikw_core/storage/**,**/src/dikw_core/server/runtime.py,**/src/dikw_core/server/tasks/**,**/src/dikw_core/server/*_op.py,**/src/dikw_core/server/routes_tasks.py,**/src/dikw_core/server/routes_import.py,**/tests/server/test_route_write_lock_wiring.py,**/tests/test_storage_contract.py,**/tests/server/test_task_store_contract.py"
---

# Storage adapters and write serialization

Read this rule before adding a storage method, a server task, or any concurrent base mutation.

- **Per-adapter serialization (`SQLiteStorage`)**: one `sqlite3.Connection` is shared across `asyncio.to_thread` workers; every method except lifecycle (`_open`, `initialize_jieba`, `conn.close`) must run through `self._locked(_run)` backed by a per-instance `threading.RLock`. **Never use `asyncio.Lock`** here (`_run` runs off the event loop and deadlocks long-poll `Condition`), and omitting `_locked` trips `sqlite3.InterfaceError` under `asyncio.gather`. Keep `busy_timeout=30000` and `connect(timeout=30)` for WAL writers.
- **Base-level write lock (`ServerRuntime.ingest_lock`)**: every base-mutating task (`ingest`, `import`, `wisdom write`, `delete`, `synth`, `lint apply`) must acquire `ServerRuntime.ingest_lock` (`asyncio.Lock`), since multi-step writes share deterministic `doc_id`s without an enclosing transaction. Read paths must not take it.
- **Known boundary**: `ingest_lock` is single-process only; cross-replica Postgres document locking is not yet implemented. Server concurrency details: `docs/server.md`.
