"""Admission limits across pending writes, active runners and HTTP task routes."""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest

from dikw_core.server import routes_tasks
from dikw_core.server.errors import ApiError
from dikw_core.server.runtime import ServerRuntime
from dikw_core.server.tasks import SqliteTaskStore, TaskManager, TaskRow, TaskStatus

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
