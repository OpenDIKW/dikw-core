"""Size limits on JSON submit and retrieve requests."""

from __future__ import annotations

from collections.abc import AsyncIterator

import httpx
import pytest

from dikw_core import schemas
from dikw_core.server.routes_retrieve import RetrieveRequest


async def test_wisdom_body_byte_limit(
    server_client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(schemas, "MAX_WISDOM_BODY_BYTES", 4)
    payload = {"slug": "tiny", "title": "Tiny", "body": "éé", "no_embed": True}
    assert (await server_client.post("/v1/base/wisdom", json=payload)).status_code == 200
    payload["body"] = "ééa"
    response = await server_client.post("/v1/base/wisdom", json=payload)
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "body"]
    assert schemas.WisdomWriteSubmit.model_json_schema()["properties"]["body"]["maxLength"] == 2**20


async def test_retrieve_query_length(server_client: httpx.AsyncClient) -> None:
    limit = 4096
    assert RetrieveRequest(q="q" * limit).q
    response = await server_client.post("/v1/retrieve", json={"q": "q" * (limit + 1)})
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "q"]


@pytest.mark.parametrize("path", ["/v1/base/wisdom", "/v1/retrieve", "/v1/doc/search"])
async def test_json_wire_limit(
    path: str, server_client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dikw_core.server import json_route

    monkeypatch.setattr(json_route, "MAX_JSON_BYTES", 16)
    headers = {"content-type": "application/json"}
    # Exactly 16 bytes reaches schema validation (missing required fields).
    data = b"{}" + b" " * 14
    assert (await server_client.post(path, content=data, headers=headers)).status_code == 422
    assert (await server_client.post(path, content=data + b" ", headers=headers)).status_code == 413

    async def stream() -> AsyncIterator[bytes]:
        yield data
        yield b" "
        pytest.fail("read past the request limit")

    response = await server_client.post(path, content=stream(), headers=headers)
    assert response.status_code == 413
