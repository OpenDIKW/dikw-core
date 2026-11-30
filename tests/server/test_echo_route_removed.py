"""Guard tests against ``POST /v1/echo`` being mounted in production.

``/v1/echo`` is a test-only mock op used by task-lifecycle and client-transport
tests. Mounting it on the production FastAPI app (``build_app`` /
``build_app_from_disk``) exposes an unnecessary task-submission surface that
can grow the persisted task-event tape and occupy the event loop.

These tests verify:
  * Production ``build_app`` and ``build_app_from_disk`` do not mount
    ``/v1/echo`` (returns 404, absent from ``/openapi.json``), both without
    auth on loopback and with a valid bearer token.
  * The test-only ``/v1/echo`` router mounted on the test fixtures enforces
    strict bounds on ``count`` (``1 <= count <= 50``) and rejects out-of-range
    values with HTTP 422 without creating any task.
"""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from dikw_core.server.app import build_app, build_app_from_disk
from dikw_core.server.auth import AuthConfig
from dikw_core.server.runtime import (
    ServerRuntime,
    build_runtime,
    teardown_runtime,
)


@pytest.mark.asyncio
async def test_production_build_app_does_not_mount_echo(
    runtime: ServerRuntime,
) -> None:
    async def _factory() -> ServerRuntime:
        return runtime

    app = build_app(runtime_factory=_factory, auth=runtime.auth)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://test"
    ) as client:
        async with app.router.lifespan_context(app):
            resp = await client.post("/v1/echo", json={"count": 1})
            assert resp.status_code == 404, (
                f"/v1/echo must not be mounted in production build_app, got {resp.status_code}"
            )
            openapi = await client.get("/openapi.json")
            assert openapi.status_code == 200
            paths = list(openapi.json().get("paths", {}).keys())
            echo_paths = [p for p in paths if "/v1/echo" in p]
            assert echo_paths == [], (
                f"/v1/echo must be absent from production OpenAPI, found: {echo_paths}"
            )


@pytest.mark.asyncio
async def test_production_build_app_with_token_does_not_mount_echo(
    base_root: Path,
) -> None:
    auth = AuthConfig(host="127.0.0.1", token="s3cret")
    rt = await build_runtime(root=base_root, auth=auth)

    async def _factory() -> ServerRuntime:
        return rt

    app = build_app(runtime_factory=_factory, auth=auth)
    transport = httpx.ASGITransport(app=app)
    try:
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            async with app.router.lifespan_context(app):
                resp = await client.post(
                    "/v1/echo",
                    json={"count": 1},
                    headers={"Authorization": "Bearer s3cret"},
                )
                assert resp.status_code == 404, (
                    f"/v1/echo must return 404 even with valid token, got {resp.status_code}"
                )
    finally:
        await teardown_runtime(rt)


@pytest.mark.asyncio
async def test_build_app_from_disk_does_not_mount_echo(
    base_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("DIKW_SERVER_TOKEN", raising=False)
    app = build_app_from_disk(base_root=base_root, host="127.0.0.1")
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://test"
    ) as client:
        async with app.router.lifespan_context(app):
            resp = await client.post("/v1/echo", json={"count": 1})
            assert resp.status_code == 404, (
                f"/v1/echo must not be mounted by build_app_from_disk, got {resp.status_code}"
            )
            openapi = await client.get("/openapi.json")
            assert openapi.status_code == 200
            paths = list(openapi.json().get("paths", {}).keys())
            echo_paths = [p for p in paths if "/v1/echo" in p]
            assert echo_paths == [], (
                f"/v1/echo must be absent from disk-built OpenAPI, found: {echo_paths}"
            )


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_count", [-1, 0, 51, 500])
async def test_test_fixture_echo_rejects_out_of_range_count(
    server_client: httpx.AsyncClient,
    bad_count: int,
) -> None:
    """Even the test-only ``/v1/echo`` helper enforces ``1 <= count <= 50``."""
    resp = await server_client.post("/v1/echo", json={"count": bad_count})
    assert resp.status_code == 422, (
        f"expected 422 for count={bad_count}, got {resp.status_code}: {resp.text}"
    )
    tasks_resp = await server_client.get("/v1/tasks")
    assert tasks_resp.status_code == 200
    assert tasks_resp.json()["tasks"] == []
