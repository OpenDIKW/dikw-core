"""Client-test fixtures that opt into the test-only ``POST /v1/echo`` route."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest

from dikw_core.client.config import ClientConfig
from dikw_core.client.transport import Transport
from dikw_core.server.app import build_app
from dikw_core.server.auth import AuthConfig
from dikw_core.server.runtime import ServerRuntime, build_runtime, teardown_runtime

from .._echo_route import mount_echo_route


@pytest.fixture()
async def echo_transport(client_base: Path) -> AsyncIterator[Transport]:
    """``Transport`` bound to a test ASGI app with the test-only ``/v1/echo``
    route mounted.

    Production ``build_app`` does not mount ``/v1/echo``; client tests that
    need a deterministic synthetic task runner for follow/paging assertions
    opt into this fixture explicitly.
    """
    auth = AuthConfig(host="127.0.0.1", token=None)
    rt = await build_runtime(root=client_base, auth=auth)

    async def _factory() -> ServerRuntime:
        return rt

    app = build_app(runtime_factory=_factory, auth=auth)
    mount_echo_route(app, auth=auth)
    transport = httpx.ASGITransport(app=app)
    try:
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            async with app.router.lifespan_context(app):
                cfg = ClientConfig(server_url="http://test", token=None)
                yield Transport.from_config(cfg, client=client)
    finally:
        await teardown_runtime(rt)
