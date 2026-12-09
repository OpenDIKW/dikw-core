"""Admission limits across pending writes, active runners and HTTP task routes."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest

from dikw_core import api as api_module
from dikw_core.domains.info.search import HybridSearcher
from dikw_core.schemas import EmbeddingVersion, RetrieveResult
from dikw_core.server import ndjson, routes_import, routes_retrieve, routes_sync, routes_tasks
from dikw_core.server.errors import ApiError
from dikw_core.server.runtime import ServerRuntime
from dikw_core.server.tasks import SqliteTaskStore, TaskManager, TaskRow, TaskStatus
from dikw_core.storage.base import NotSupported

from ..fakes import FakeEmbeddings
from ._import_helpers import packages_manifest, tar_bytes
from .conftest import wait_event_tape_final


@pytest.fixture(autouse=True)
def small_task_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DIKW_SERVER_MAX_INFLIGHT_TASKS", "2")


async def test_submit_counts_pending_writes(
    manager_only: tuple[TaskManager, SqliteTaskStore], monkeypatch: pytest.MonkeyPatch
) -> None:
    manager, store = manager_only
    create = store.create
    both_pending = asyncio.Event()
    release = asyncio.Event()
    writes: list[str] = []

    async def paused_create(row: TaskRow) -> None:
        writes.append(row.op)
        if len(writes) == 2:
            both_pending.set()
        await release.wait()
        await create(row)

    monkeypatch.setattr(store, "create", paused_create)
    runner = AsyncMock(return_value={})
    async with asyncio.TaskGroup() as group:
        for op in ("ingest", "delete"):
            group.create_task(manager.submit(op=op, runner=runner))
        try:
            async with asyncio.timeout(5):
                await both_pending.wait()
                with pytest.raises(ApiError) as exc:
                    await manager.submit(op="synth", runner=runner)
                assert exc.value.status_code == 429
                assert sorted(writes) == ["delete", "ingest"]
                runner.assert_not_awaited()
        finally:
            release.set()
    await manager.shutdown()
    assert len(await store.list_tasks()) == 2


async def test_eval_and_synth_share_http_limit(
    server_client: httpx.AsyncClient, runtime: ServerRuntime, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = asyncio.Event()

    async def hold(_reporter: Any) -> dict[str, Any]:
        await release.wait()
        return {}

    eval_runner = AsyncMock(side_effect=hold)
    synth_runner = AsyncMock(side_effect=hold)
    monkeypatch.setattr(routes_tasks, "make_eval_runner", lambda **kw: eval_runner)
    monkeypatch.setattr(routes_tasks, "make_synth_runner", lambda **kw: synth_runner)
    try:
        first = await server_client.post("/v1/eval", json={})
        assert first.status_code == 200
        second_eval = await server_client.post("/v1/eval", json={})
        assert second_eval.status_code == 429
        assert second_eval.json()["error"]["code"] == "task_limit_reached"

        synth = await server_client.post("/v1/synth", json={})
        assert synth.status_code == 200
        for route in ("/v1/synth", "/v1/eval"):
            response = await server_client.post(route, json={})
            assert response.status_code == 429
            assert response.json()["error"]["code"] == "task_limit_reached"
        listed = (await server_client.get("/v1/tasks")).json()["tasks"]
        assert {r["task_id"] for r in listed} == {
            first.json()["task_id"], synth.json()["task_id"]
        }
    finally:
        release.set()

    for row in listed:
        await wait_event_tape_final(server_client, row["task_id"])
    eval_runner.assert_awaited_once()
    synth_runner.assert_awaited_once()
    # The final event is visible before the runner has finished its cleanup.
    async with asyncio.timeout(5):
        while runtime.manager.is_running(first.json()["task_id"]):
            await asyncio.sleep(0)
    retry = await server_client.post("/v1/eval", json={})
    assert retry.status_code == 200
    await wait_event_tape_final(server_client, retry.json()["task_id"])


async def test_failed_store_write_releases_eval_slot(
    manager_only: tuple[TaskManager, SqliteTaskStore], monkeypatch: pytest.MonkeyPatch
) -> None:
    manager, store = manager_only
    runner = AsyncMock(return_value={})
    with monkeypatch.context() as patch:
        patch.setattr(store, "create", AsyncMock(side_effect=OSError("write failed")))
        with pytest.raises(OSError, match="write failed"):
            await manager.submit(op="eval", runner=runner)
    runner.assert_not_awaited()
    row = await manager.submit(op="eval", runner=runner)
    assert await store.get(row.task_id) is not None


async def test_cancel_during_insert_keeps_slot_until_cleanup(
    manager_only: tuple[TaskManager, SqliteTaskStore], monkeypatch: pytest.MonkeyPatch
) -> None:
    manager, store = manager_only
    create = store.create
    inserting: asyncio.Future[str] = asyncio.get_running_loop().create_future()
    release = asyncio.Event()

    async def paused_create(row: TaskRow) -> None:
        if not inserting.done():
            inserting.set_result(row.task_id)
        await release.wait()
        await create(row)

    monkeypatch.setattr(store, "create", paused_create)
    runner = AsyncMock(return_value={})
    submission = asyncio.create_task(manager.submit(op="eval", runner=runner))
    try:
        async with asyncio.timeout(5):
            task_id = await inserting
            submission.cancel()
            with pytest.raises(asyncio.CancelledError):
                await submission
            with pytest.raises(ApiError) as exc:
                await manager.submit(op="eval", runner=runner)
            assert exc.value.status_code == 429
    finally:
        release.set()
    async with asyncio.timeout(5):
        while manager.is_running(task_id):
            await asyncio.sleep(0)
    [cancelled] = await store.list_tasks()
    assert cancelled.status == TaskStatus.CANCELLED
    assert (await store.list_events(cancelled.task_id))[-1]["status"] == "cancelled"
    runner.assert_not_awaited()
    retry = await manager.submit(op="eval", runner=runner)
    assert retry.task_id != cancelled.task_id


async def test_cancel_before_submit_returns_does_not_start_runner(
    manager_only: tuple[TaskManager, SqliteTaskStore], monkeypatch: pytest.MonkeyPatch
) -> None:
    manager, store = manager_only
    create = store.create

    async def cancel_at_handoff(row: TaskRow) -> None:
        await create(row)
        asyncio.get_running_loop().call_soon(submission.cancel)

    monkeypatch.setattr(store, "create", cancel_at_handoff)
    runner = AsyncMock(return_value={})
    submission = asyncio.create_task(manager.submit(op="eval", runner=runner))
    with pytest.raises(asyncio.CancelledError):
        await submission
    [row] = await store.list_tasks()
    async with asyncio.timeout(5):
        while manager.is_running(row.task_id):
            await asyncio.sleep(0)
    [row] = await store.list_tasks()
    assert row.status == TaskStatus.CANCELLED
    runner.assert_not_awaited()


async def test_check_shares_inflight_limit_with_tasks(
    server_client: httpx.AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    both_entered = asyncio.Event()
    release = asyncio.Event()
    calls = 0

    async def slow_check(
        _root: Any, *, llm_only: bool = False, embed_only: bool = False
    ) -> api_module.CheckReport:
        nonlocal calls
        calls += 1
        if calls == 2:
            both_entered.set()
        await release.wait()
        return api_module.CheckReport(
            llm=None if embed_only else api_module.ProbeResult(ok=True, target="stub", detail="0ms"),
            embed=None if llm_only else api_module.ProbeResult(ok=True, target="stub", detail="0ms"),
            prompts=[],
        )

    synth_runner = AsyncMock(return_value={})
    monkeypatch.setattr(api_module, "check_providers", slow_check)
    monkeypatch.setattr(routes_tasks, "make_synth_runner", lambda **kw: synth_runner)

    req1 = asyncio.create_task(server_client.post("/v1/check", json={"llm_only": True}))
    req2 = asyncio.create_task(server_client.post("/v1/check", json={"embed_only": True}))
    try:
        async with asyncio.timeout(5):
            await both_entered.wait()
            overflow_check = await server_client.post("/v1/check", json={"llm_only": True})
            assert overflow_check.status_code == 429
            assert overflow_check.json()["error"]["code"] == "task_limit_reached"

            overflow_task = await server_client.post("/v1/synth", json={})
            assert overflow_task.status_code == 429
            assert overflow_task.json()["error"]["code"] == "task_limit_reached"

            overflow_search = await server_client.post(
                "/v1/doc/search", json={"q": "hello", "mode": "bm25"}
            )
            assert overflow_search.status_code == 429
            assert overflow_search.json()["error"]["code"] == "task_limit_reached"

            overflow_retrieve = await server_client.post(
                "/v1/retrieve", json={"q": "hello", "limit": 3}
            )
            assert overflow_retrieve.status_code == 429
            assert overflow_retrieve.json()["error"]["code"] == "task_limit_reached"

            assert calls == 2
            synth_runner.assert_not_awaited()
            assert (await server_client.get("/v1/tasks")).json()["tasks"] == []
    finally:
        release.set()

    resp1, resp2 = await asyncio.gather(req1, req2)
    assert resp1.status_code == 200
    assert resp2.status_code == 200

    # Slots are freed after completion; another check succeeds.
    after = await server_client.post("/v1/check", json={"llm_only": True})
    assert after.status_code == 200
    assert calls == 3

    # Exception inside check_providers must also release its slot (cap=2, so 3 calls prove no leak).
    async def broken_check(
        _root: Any, *, llm_only: bool = False, embed_only: bool = False
    ) -> api_module.CheckReport:
        raise ApiError("provider down", code="provider_error", status_code=502)

    monkeypatch.setattr(api_module, "check_providers", broken_check)
    for _ in range(3):
        err_resp = await server_client.post("/v1/check", json={"llm_only": True})
        assert err_resp.status_code == 502
        assert err_resp.json()["error"]["code"] == "provider_error"


async def test_doc_search_shares_inflight_limit_and_releases_on_error(
    server_client: httpx.AsyncClient,
    runtime: ServerRuntime,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task_release = asyncio.Event()
    search_entered = asyncio.Event()
    search_release = asyncio.Event()
    search_calls = 0

    async def hold_task(_reporter: Any) -> dict[str, Any]:
        await task_release.wait()
        return {}

    async def slow_search(self: Any, *args: Any, **kwargs: Any) -> list[Any]:
        nonlocal search_calls
        search_calls += 1
        search_entered.set()
        await search_release.wait()
        return []

    synth_runner = AsyncMock(side_effect=hold_task)
    monkeypatch.setattr(routes_tasks, "make_synth_runner", lambda **kw: synth_runner)
    monkeypatch.setattr(
        routes_sync,
        "build_embedder",
        lambda _cfg, *, dim_override=None: FakeEmbeddings(),
    )
    monkeypatch.setattr(HybridSearcher, "search", slow_search)

    task_resp = await server_client.post("/v1/synth", json={})
    assert task_resp.status_code == 200
    task_id = task_resp.json()["task_id"]

    search_req = asyncio.create_task(
        server_client.post("/v1/doc/search", json={"q": "alpha", "limit": 5, "mode": "vector"})
    )
    try:
        async with asyncio.timeout(5):
            await search_entered.wait()
            for path, payload in (
                ("/v1/doc/search", {"q": "beta", "limit": 5, "mode": "vector"}),
                ("/v1/check", {"llm_only": True}),
                ("/v1/retrieve", {"q": "beta", "limit": 3}),
                ("/v1/synth", {}),
            ):
                resp = await server_client.post(path, json=payload)
                assert resp.status_code == 429, f"expected 429 for {path}, got {resp.status_code}"
                assert resp.json()["error"]["code"] == "task_limit_reached"
            assert search_calls == 1
    finally:
        search_release.set()
        task_release.set()

    assert (await search_req).status_code == 200
    await wait_event_tape_final(server_client, task_id)
    async with asyncio.timeout(5):
        while runtime.manager.is_running(task_id):
            await asyncio.sleep(0)

    # Error inside doc_search must also release the slot.
    def fail_embedder(_cfg: Any, *, dim_override: int | None = None) -> Any:
        raise RuntimeError("embedder boom")

    monkeypatch.setattr(routes_sync, "build_embedder", fail_embedder)
    for _ in range(3):
        err_resp = await server_client.post(
            "/v1/doc/search", json={"q": "gamma", "limit": 5, "mode": "vector"}
        )
        assert err_resp.status_code == 400
        assert err_resp.json()["error"]["code"] == "embedder_unavailable"


async def test_retrieve_shares_inflight_limit_and_releases_slot(
    server_client: httpx.AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    both_entered = asyncio.Event()
    release = asyncio.Event()
    retrieve_calls = 0

    async def slow_retrieve(*_args: Any, **_kwargs: Any) -> RetrieveResult:
        nonlocal retrieve_calls
        retrieve_calls += 1
        if retrieve_calls == 2:
            both_entered.set()
        await release.wait()
        return RetrieveResult(chunks=[], page_refs=[])

    monkeypatch.setattr(api_module, "retrieve", slow_retrieve)

    async def run_stream() -> list[dict[str, Any]]:
        async with server_client.stream(
            "POST", "/v1/retrieve", json={"q": "scoping", "limit": 3}
        ) as resp:
            assert resp.status_code == 200
            return [
                json.loads(line)
                for line in [ln async for ln in resp.aiter_lines()]
                if line.strip()
            ]

    s1 = asyncio.create_task(run_stream())
    s2 = asyncio.create_task(run_stream())
    try:
        async with asyncio.timeout(5):
            await both_entered.wait()
            overflow_retrieve = await server_client.post(
                "/v1/retrieve", json={"q": "extra", "limit": 3}
            )
            assert overflow_retrieve.status_code == 429
            assert overflow_retrieve.json()["error"]["code"] == "task_limit_reached"

            overflow_check = await server_client.post("/v1/check", json={"llm_only": True})
            assert overflow_check.status_code == 429
            assert overflow_check.json()["error"]["code"] == "task_limit_reached"

            overflow_synth = await server_client.post("/v1/synth", json={})
            assert overflow_synth.status_code == 429
            assert overflow_synth.json()["error"]["code"] == "task_limit_reached"

            assert retrieve_calls == 2
    finally:
        release.set()

    events1, events2 = await asyncio.gather(s1, s2)
    assert events1[-1]["status"] == "succeeded"
    assert events2[-1]["status"] == "succeeded"

    # Immediately after streams complete, slots must be released.
    after_events = await run_stream()
    assert after_events[-1]["status"] == "succeeded"
    assert retrieve_calls == 3

    # Worker error (final{failed}) must also release its slot (cap=2, 3 calls prove no leak).
    async def broken_retrieve(*_args: Any, **_kwargs: Any) -> RetrieveResult:
        raise RuntimeError("retrieve boom")

    monkeypatch.setattr(api_module, "retrieve", broken_retrieve)
    for _ in range(3):
        err_events = await run_stream()
        assert err_events[-1]["status"] == "failed"
        assert err_events[-1]["error"]["code"] == "engine_error"


async def test_retrieve_disconnect_after_first_event_cancels_worker_and_frees_slot(
    server_client: httpx.AsyncClient,
    runtime: ServerRuntime,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Disconnecting right after ``retrieve_started`` (before ``queue.get()``)
    or before ASGI iterates the body must still cancel the worker and release
    the shared admission slot."""
    from fastapi import FastAPI
    from fastapi.routing import APIRoute

    from dikw_core.server.routes_retrieve import RetrieveRequest, make_router

    entered = asyncio.Event()
    cancelled = asyncio.Event()

    async def hanging_retrieve(*_args: Any, **_kwargs: Any) -> RetrieveResult:
        entered.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            cancelled.set()
            raise
        raise AssertionError("unreachable")

    monkeypatch.setattr(api_module, "retrieve", hanging_retrieve)

    # Drive the route directly so we can close the body_iterator right after
    # reading the first ``retrieve_started`` chunk (ASGITransport buffers the
    # full response and would advance past the first yield).
    app = FastAPI()
    app.state.runtime = runtime
    router = make_router(auth_dep=lambda: None)
    [route] = [r for r in router.routes if isinstance(r, APIRoute) and r.path == "/v1/retrieve"]

    class _FakeRequest:
        def __init__(self, app_obj: FastAPI) -> None:
            self.app = app_obj

    resp = await route.endpoint(
        request=_FakeRequest(app),
        body=RetrieveRequest(q="first-frame-disconnect", limit=3),
    )
    first_chunk = await anext(resp.body_iterator)
    assert json.loads(first_chunk.decode("utf-8"))["type"] == "retrieve_started"
    await entered.wait()
    await resp.body_iterator.aclose()
    assert cancelled.is_set()

    # Also exercise ASGI abort BEFORE the body iterator is ever iterated.
    entered.clear()
    cancelled.clear()
    resp_abort = await route.endpoint(
        request=_FakeRequest(app),
        body=RetrieveRequest(q="pre-iter-abort", limit=3),
    )

    async def failing_send(_message: dict[str, Any]) -> None:
        raise RuntimeError("client disconnected before headers")

    async def noop_receive() -> dict[str, Any]:
        return {"type": "http.disconnect"}

    with pytest.raises(RuntimeError, match="client disconnected before headers"):
        await resp_abort({"type": "http"}, noop_receive, failing_send)

    # Cap is 2: 2 concurrent checks prove 0 slots leaked across both aborts.
    both_entered = asyncio.Event()
    release = asyncio.Event()
    calls = 0

    async def ok_check(
        _root: Any, *, llm_only: bool = False, embed_only: bool = False
    ) -> api_module.CheckReport:
        nonlocal calls
        calls += 1
        if calls == 2:
            both_entered.set()
        await release.wait()
        return api_module.CheckReport(
            llm=api_module.ProbeResult(ok=True, target="stub", detail="0ms"),
            embed=None,
            prompts=[],
        )

    monkeypatch.setattr(api_module, "check_providers", ok_check)
    c1 = asyncio.create_task(server_client.post("/v1/check", json={"llm_only": True}))
    c2 = asyncio.create_task(server_client.post("/v1/check", json={"llm_only": True}))
    try:
        async with asyncio.timeout(5):
            await both_entered.wait()
    finally:
        release.set()
    r1, r2 = await asyncio.gather(c1, c2)
    assert r1.status_code == 200
    assert r2.status_code == 200


async def test_retrieve_disconnect_releases_inflight_slot(
    server_client: httpx.AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entered = asyncio.Event()
    cancelled = asyncio.Event()

    async def hanging_retrieve(*_args: Any, **_kwargs: Any) -> RetrieveResult:
        entered.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            cancelled.set()
            raise
        raise AssertionError("unreachable")

    monkeypatch.setattr(api_module, "retrieve", hanging_retrieve)

    req_task = asyncio.create_task(
        server_client.post("/v1/retrieve", json={"q": "cancel-me", "limit": 3})
    )
    async with asyncio.timeout(5):
        await entered.wait()
        req_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await req_task
        await cancelled.wait()

    # Cap is 2: running 2 concurrent retrieves after disconnect proves 0 slots leaked.
    both_entered = asyncio.Event()
    release = asyncio.Event()
    active = 0

    async def concurrent_retrieve(*_args: Any, **_kwargs: Any) -> RetrieveResult:
        nonlocal active
        active += 1
        if active == 2:
            both_entered.set()
        await release.wait()
        return RetrieveResult(chunks=[], page_refs=[])

    monkeypatch.setattr(api_module, "retrieve", concurrent_retrieve)

    async def run_one() -> list[dict[str, Any]]:
        async with server_client.stream(
            "POST", "/v1/retrieve", json={"q": "after-cancel", "limit": 3}
        ) as resp:
            assert resp.status_code == 200
            return [json.loads(ln) async for ln in resp.aiter_lines() if ln.strip()]

    t1 = asyncio.create_task(run_one())
    t2 = asyncio.create_task(run_one())
    try:
        async with asyncio.timeout(5):
            await both_entered.wait()
    finally:
        release.set()
    r1, r2 = await asyncio.gather(t1, t2)
    assert r1[-1]["status"] == "succeeded"
    assert r2[-1]["status"] == "succeeded"


async def test_doc_search_handles_not_supported_and_active_embed_version(
    server_client: httpx.AsyncClient,
    runtime: ServerRuntime,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cover ``doc_search`` when storage raises ``NotSupported`` on
    ``get_active_embed_version`` and when an active text version is pinned."""
    captured: dict[str, Any] = {}

    class _StubStorage:
        def __init__(self, active: EmbeddingVersion | None, *, unsupported: bool = False) -> None:
            self._active = active
            self._unsupported = unsupported
            self.closed = False

        async def get_active_embed_version(self, *, modality: str) -> EmbeddingVersion | None:
            assert modality == "text"
            if self._unsupported:
                raise NotSupported("no embed version table")
            return self._active

        async def close(self) -> None:
            self.closed = True

    async def fake_search(self: Any, *args: Any, **kwargs: Any) -> list[Any]:
        return []

    monkeypatch.setattr(HybridSearcher, "search", fake_search)

    # 1. NotSupported falls back cleanly to active_text=None.
    unsupported_storage = _StubStorage(None, unsupported=True)

    async def with_unsupported(_root: Any) -> tuple[Any, Any, Any]:
        return runtime.cfg, runtime.root, unsupported_storage

    monkeypatch.setattr(api_module, "_with_storage", with_unsupported)
    resp_unsup = await server_client.post(
        "/v1/doc/search", json={"q": "alpha", "limit": 5, "mode": "bm25"}
    )
    assert resp_unsup.status_code == 200
    assert resp_unsup.json() == []
    assert unsupported_storage.closed is True

    # 2. Active text EmbeddingVersion pins version_id, model, and dim_override.
    active = EmbeddingVersion(
        version_id=7,
        provider="openai_compat",
        model="pinned-embed-model",
        dim=64,
        normalize=True,
        distance="cosine",
        modality="text",
    )
    active_storage = _StubStorage(active)

    async def with_active(_root: Any) -> tuple[Any, Any, Any]:
        return runtime.cfg, runtime.root, active_storage

    def stub_embedder(_cfg: Any, *, dim_override: int | None = None) -> Any:
        captured["dim_override"] = dim_override
        return FakeEmbeddings()

    orig_from_config = HybridSearcher.from_config

    def spy_from_config(
        storage: Any,
        embedder: Any,
        retrieval_cfg: Any,
        *,
        embedding_model: str,
        text_version_id: int | None = None,
    ) -> HybridSearcher:
        captured["embedding_model"] = embedding_model
        captured["text_version_id"] = text_version_id
        return orig_from_config(
            storage,
            embedder,
            retrieval_cfg,
            embedding_model=embedding_model,
            text_version_id=text_version_id,
        )

    monkeypatch.setattr(api_module, "_with_storage", with_active)
    monkeypatch.setattr(routes_sync, "build_embedder", stub_embedder)
    monkeypatch.setattr(HybridSearcher, "from_config", spy_from_config)

    resp_active = await server_client.post(
        "/v1/doc/search", json={"q": "beta", "limit": 5, "mode": "hybrid"}
    )
    assert resp_active.status_code == 200
    assert resp_active.json() == []
    assert active_storage.closed is True
    assert captured == {
        "dim_override": 64,
        "embedding_model": "pinned-embed-model",
        "text_version_id": 7,
    }


async def test_retrieve_api_error_emits_failed_event_and_releases_slot(
    server_client: httpx.AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``ApiError`` raised inside ``api.retrieve`` lands as ``final{failed}``
    with its code/detail and releases the admission slot."""

    async def failing_retrieve(*_args: Any, **_kwargs: Any) -> RetrieveResult:
        raise ApiError(
            "upstream unavailable",
            code="retrieve_denied",
            detail={"retryable": True},
            status_code=503,
        )

    monkeypatch.setattr(api_module, "retrieve", failing_retrieve)

    # Cap is 2: 3 consecutive calls prove 0 slot leaks on ApiError.
    for _ in range(3):
        async with server_client.stream(
            "POST", "/v1/retrieve", json={"q": "failing", "limit": 3}
        ) as resp:
            assert resp.status_code == 200
            events = [json.loads(ln) async for ln in resp.aiter_lines() if ln.strip()]
        final = events[-1]
        assert final["type"] == "final"
        assert final["status"] == "failed"
        assert final["error"] == {
            "code": "retrieve_denied",
            "message": "upstream unavailable",
            "detail": {"retryable": True},
        }


async def test_retrieve_setup_failure_after_acquire_releases_slot(
    server_client: httpx.AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An exception after ``acquire_slot`` and before returning the streaming
    response must immediately release the slot."""
    from fastapi.responses import StreamingResponse

    orig_reporter = routes_retrieve._RetrieveStreamReporter
    raised_once = False

    def flaky_reporter(queue: Any) -> Any:
        nonlocal raised_once
        if not raised_once:
            raised_once = True
            raise RuntimeError("reporter setup failed")
        return orig_reporter(queue)

    monkeypatch.setattr(routes_retrieve, "_RetrieveStreamReporter", flaky_reporter)

    with pytest.raises(RuntimeError, match="reporter setup failed"):
        await server_client.post("/v1/retrieve", json={"q": "boom", "limit": 3})

    # Cap is 2: running 2 concurrent retrieves immediately afterwards proves 0 leaked slots.
    both_entered = asyncio.Event()
    release = asyncio.Event()
    active = 0

    async def concurrent_retrieve(*_args: Any, **_kwargs: Any) -> RetrieveResult:
        nonlocal active
        active += 1
        if active == 2:
            both_entered.set()
        await release.wait()
        return RetrieveResult(chunks=[], page_refs=[])

    monkeypatch.setattr(api_module, "retrieve", concurrent_retrieve)

    async def run_one() -> list[dict[str, Any]]:
        async with server_client.stream(
            "POST", "/v1/retrieve", json={"q": "after-setup-error", "limit": 3}
        ) as resp:
            assert resp.status_code == 200
            return [json.loads(ln) async for ln in resp.aiter_lines() if ln.strip()]

    t1 = asyncio.create_task(run_one())
    t2 = asyncio.create_task(run_one())
    try:
        async with asyncio.timeout(5):
            await both_entered.wait()
    finally:
        release.set()
    r1, r2 = await asyncio.gather(t1, t2)
    assert r1[-1]["status"] == "succeeded"
    assert r2[-1]["status"] == "succeeded"

    # Also exercise default ``stream_response`` path (without ``on_teardown``).
    async def empty_stream() -> Any:
        if False:
            yield b""

    plain_resp = ndjson.stream_response(empty_stream())
    assert type(plain_resp) is StreamingResponse
    assert plain_resp.media_type == "application/x-ndjson"
    assert plain_resp.headers["x-accel-buffering"] == "no"


async def test_import_shares_inflight_limit_and_skips_spooling_when_full(
    server_client: httpx.AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``POST /v1/import`` shares ``DIKW_SERVER_MAX_INFLIGHT_TASKS`` and rejects
    excess parallel imports with 429 before reading or spooling their body."""
    both_entered = asyncio.Event()
    release = asyncio.Event()
    orig_save = routes_import._save_payload
    active = 0

    async def paused_save(payload: Any, dest: Any, max_bytes: int) -> int:
        nonlocal active
        active += 1
        if active == 2:
            both_entered.set()
        await release.wait()
        return await orig_save(payload, dest, max_bytes)

    monkeypatch.setattr(routes_import, "_save_payload", paused_save)

    def _make_import_kwargs(name: str) -> dict[str, Any]:
        files = {f"sources/{name}.md": f"# {name}\nhello\n".encode()}
        manifest = packages_manifest(
            files, [{"md_path": f"sources/{name}.md", "asset_paths": []}]
        )
        return {
            "files": {"payload": ("u.tar.gz", tar_bytes(files), "application/gzip")},
            "data": {"manifest": json.dumps(manifest)},
        }

    req1 = asyncio.create_task(server_client.post("/v1/import", **_make_import_kwargs("one")))
    req2 = asyncio.create_task(server_client.post("/v1/import", **_make_import_kwargs("two")))
    try:
        async with asyncio.timeout(5):
            await both_entered.wait()

            async def never_read() -> AsyncIterator[bytes]:
                pytest.fail("rejected 429 import must not read or spool body")
                yield b""  # pragma: no cover

            overflow_import = await server_client.post(
                "/v1/import",
                headers={"content-type": "multipart/form-data; boundary=overflow"},
                content=never_read(),
            )
            assert overflow_import.status_code == 429
            assert overflow_import.json()["error"]["code"] == "task_limit_reached"

            overflow_task = await server_client.post("/v1/synth", json={})
            assert overflow_task.status_code == 429
            assert overflow_task.json()["error"]["code"] == "task_limit_reached"

            overflow_check = await server_client.post("/v1/check", json={"llm_only": True})
            assert overflow_check.status_code == 429
            assert overflow_check.json()["error"]["code"] == "task_limit_reached"
    finally:
        release.set()

    resp1, resp2 = await asyncio.gather(req1, req2)
    assert resp1.status_code == 200
    assert resp2.status_code == 200

    # Slots are freed after imports complete; another import succeeds.
    retry = await server_client.post("/v1/import", **_make_import_kwargs("three"))
    assert retry.status_code == 200


async def test_import_blocked_when_tasks_fill_inflight_limit_and_413_frees_slot(
    server_client: httpx.AsyncClient,
    runtime: ServerRuntime,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tasks filling ``DIKW_SERVER_MAX_INFLIGHT_TASKS`` reject ``POST /v1/import``
    with 429 before reading the upload stream, and 413/400/408 rejections release slots."""
    release = asyncio.Event()

    async def hold(_reporter: Any) -> dict[str, Any]:
        await release.wait()
        return {}

    monkeypatch.setattr(routes_tasks, "make_synth_runner", lambda **kw: hold)

    t1 = await server_client.post("/v1/synth", json={})
    t2 = await server_client.post("/v1/synth", json={})
    assert t1.status_code == 200
    assert t2.status_code == 200
    t1_id = t1.json()["task_id"]
    t2_id = t2.json()["task_id"]
    try:
        async def never_read() -> AsyncIterator[bytes]:
            pytest.fail("429 import must not read body while tasks fill quota")
            yield b""  # pragma: no cover

        rejected = await server_client.post(
            "/v1/import",
            headers={"content-type": "multipart/form-data; boundary=full"},
            content=never_read(),
        )
        assert rejected.status_code == 429
        assert rejected.json()["error"]["code"] == "task_limit_reached"
    finally:
        release.set()

    await wait_event_tape_final(server_client, t1_id)
    await wait_event_tape_final(server_client, t2_id)
    async with asyncio.timeout(5):
        while runtime.manager.is_running(t1_id) or runtime.manager.is_running(t2_id):
            await asyncio.sleep(0)

    # Cap is 2: repeated Content-Length 413, chunked 413, malformed 400, and
    # idle-timeout 408 rejections must all release their inflight slot cleanly.
    with monkeypatch.context() as patch:
        patch.setenv("DIKW_SERVER_MAX_IMPORT_BYTES", "64")
        for _ in range(3):
            r = await server_client.post(
                "/v1/import",
                headers={
                    "content-type": "multipart/form-data; boundary=small",
                    "content-length": "512",
                },
                content=b"",
            )
            assert r.status_code == 413
            assert r.json()["error"]["code"] == "import_too_large"

        for _ in range(3):
            async def over_chunked() -> AsyncIterator[bytes]:
                yield b"--chk\r\n" + b"x" * 100

            rc = await server_client.post(
                "/v1/import",
                headers={"content-type": "multipart/form-data; boundary=chk"},
                content=over_chunked(),
            )
            assert rc.status_code == 413
            assert rc.json()["error"]["code"] == "import_too_large"

    for _ in range(3):
        rm = await server_client.post(
            "/v1/import",
            headers={"content-type": "multipart/form-data; boundary=bad"},
            content=b"garbage-multipart",
        )
        assert rm.status_code == 400
        assert rm.json()["error"]["code"] == "invalid_multipart"

    with monkeypatch.context() as patch:
        patch.setattr(routes_import, "_IMPORT_RECEIVE_IDLE_TIMEOUT_S", 0.05)
        for _ in range(3):
            async def stalled() -> AsyncIterator[bytes]:
                await asyncio.Event().wait()
                yield b""  # pragma: no cover

            rt_resp = await server_client.post(
                "/v1/import",
                headers={"content-type": "multipart/form-data; boundary=stall"},
                content=stalled(),
            )
            assert rt_resp.status_code == 408
            assert rt_resp.json()["error"]["code"] == "import_timeout"

    files = {"sources/after.md": b"# after\n"}
    manifest = packages_manifest(
        files, [{"md_path": "sources/after.md", "asset_paths": []}]
    )
    ok = await server_client.post(
        "/v1/import",
        files={"payload": ("u.tar.gz", tar_bytes(files), "application/gzip")},
        data={"manifest": json.dumps(manifest)},
    )
    assert ok.status_code == 200
