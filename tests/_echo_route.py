"""Test-only ``POST /v1/echo`` router for task-lifecycle and transport tests.

Mounted exclusively on test FastAPI apps by ``tests/client/conftest.py`` and
``tests/server/conftest.py`` — never by production ``build_app`` or
``build_app_from_disk``. Even in tests, ``count`` and ``delay_ms`` are bounded
so a mistaken parameter cannot wedge the event loop or grow the task store.
"""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, Depends, FastAPI, Request
from pydantic import BaseModel, Field

from dikw_core.server.auth import AuthConfig, make_dependency
from dikw_core.server.routes_tasks import TaskHandle
from dikw_core.server.runtime import ServerRuntime, get_runtime
from dikw_core.server.tasks import TaskRow, TaskRunner

MAX_ECHO_COUNT = 50
MAX_ECHO_DELAY_MS = 10_000


async def _echo_runner(
    reporter: Any, *, count: int = 5, delay_ms: int = 0
) -> dict[str, Any]:
    """Mock op for end-to-end task-lifecycle testing."""
    for i in range(1, count + 1):
        reporter.cancel_token().raise_if_cancelled()
        await reporter.progress(
            phase="echo",
            current=i,
            total=count,
            detail={"step": i},
        )
        if delay_ms > 0:
            await asyncio.sleep(delay_ms / 1000)
        else:
            await asyncio.sleep(0.0)
    await reporter.partial("echo_done", {"count": count})
    return {"echoed": count}


class EchoSubmit(BaseModel):
    """Test-only submit body for ``POST /v1/echo``."""

    count: int = Field(default=5, ge=1, le=MAX_ECHO_COUNT)
    delay_ms: int = Field(default=0, ge=0, le=MAX_ECHO_DELAY_MS)


def _task_handle(row: TaskRow) -> TaskHandle:
    base = f"/v1/tasks/{row.task_id}"
    return TaskHandle(
        task_id=row.task_id,
        op=row.op,
        status=row.status,
        created_at=row.created_at,
        links={
            "self": base,
            "events": f"{base}/events",
            "result": f"{base}/result",
            "cancel": f"{base}/cancel",
        },
    )


def mount_echo_route(app: FastAPI, *, auth: AuthConfig) -> None:
    """Attach the test-only ``POST /v1/echo`` endpoint to a test FastAPI app."""
    router = APIRouter(
        prefix="/v1",
        dependencies=[Depends(make_dependency(auth))],
    )

    @router.post("/echo", response_model=TaskHandle)
    async def submit_echo(
        request: Request,
        body: EchoSubmit | None = None,
    ) -> TaskHandle:
        rt: ServerRuntime = get_runtime(request.app)
        payload = body or EchoSubmit()
        count = payload.count
        delay_ms = payload.delay_ms

        async def _runner(reporter: Any) -> dict[str, Any]:
            return await _echo_runner(reporter, count=count, delay_ms=delay_ms)

        runner: TaskRunner = _runner
        row = await rt.manager.submit(
            op="echo",
            runner=runner,
            params={"count": count, "delay_ms": delay_ms},
            base_id=rt.base_id,
        )
        return _task_handle(row)

    app.include_router(router)
