"""Safe HTTP-level regression tests for YAML alias/anchor/merge-key rejection
and front-matter JSON caps on ``POST /v1/import`` and ``GET /v1/base/pages/{path}``.

All fixtures are tiny and use lowered budgets via monkeypatching — no large
expansions or YAML bombs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from dikw_core import api as api_module
from dikw_core import api_pages, yaml_safe
from dikw_core.domains.data.backends.base import ParsedDocument

from ..fakes import FakeEmbeddings
from ._import_helpers import packages_manifest, tar_bytes

_ALIAS_MD = (
    "---\n"
    "title: Alias test\n"
    "a: &a [x, y]\n"
    "b: [*a, *a]\n"
    "---\n\n"
    "# Alias test\n\nBody text.\n"
)

_ANCHOR_ONLY_MD = (
    "---\n"
    "title: &t Anchor test\n"
    "---\n\n"
    "# Anchor test\n\nBody text.\n"
)

_MERGE_KEY_MD = (
    "---\n"
    "title: Merge test\n"
    "meta:\n"
    "  <<: {k: v}\n"
    "---\n\n"
    "# Merge test\n\nBody text.\n"
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload", [_ALIAS_MD, _ANCHOR_ONLY_MD, _MERGE_KEY_MD]
)
async def test_import_route_rejects_yaml_aliases_and_does_not_commit(
    server_client: httpx.AsyncClient,
    base_root: Path,
    payload: str,
) -> None:
    files = {"sources/evil.md": payload.encode("utf-8")}
    manifest = packages_manifest(
        files, [{"md_path": "sources/evil.md", "asset_paths": []}]
    )
    resp = await server_client.post(
        "/v1/import",
        files={"payload": ("u.tar.gz", tar_bytes(files), "application/gzip")},
        data={"manifest": json.dumps(manifest)},
    )
    assert resp.status_code == 400, resp.text
    assert resp.json()["error"]["code"] == "import_frontmatter_unsafe"
    assert not (base_root / "sources" / "evil.md").exists()


@pytest.mark.asyncio
async def test_import_route_rejects_oversized_frontmatter_with_lowered_budget(
    server_client: httpx.AsyncClient,
    base_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(yaml_safe, "DEFAULT_MAX_FRONTMATTER_JSON_BYTES", 64)
    md_bytes = (
        f"---\ntitle: big\nnote: {'x' * 120}\n---\n\n# Big\n\nBody.\n"
    ).encode()
    files = {"sources/big.md": md_bytes}
    manifest = packages_manifest(
        files, [{"md_path": "sources/big.md", "asset_paths": []}]
    )
    resp = await server_client.post(
        "/v1/import",
        files={"payload": ("u.tar.gz", tar_bytes(files), "application/gzip")},
        data={"manifest": json.dumps(manifest)},
    )
    assert resp.status_code == 400, resp.text
    assert resp.json()["error"]["code"] == "import_frontmatter_unsafe"
    assert not (base_root / "sources" / "big.md").exists()


@pytest.mark.asyncio
async def test_get_page_route_fails_closed_when_disk_file_gets_yaml_alias(
    server_client: httpx.AsyncClient,
    base_root: Path,
) -> None:
    """Even if an already-ingested page is overwritten on disk with a YAML
    alias front-matter block, ``GET /v1/base/pages/{path}`` must fail closed
    with HTTP 422 rather than expanding or silently serving it."""
    rel = "sources/notes/safe.md"
    abs_path = base_root / rel
    abs_path.parent.mkdir(parents=True, exist_ok=True)
    abs_path.write_text(
        "---\ntitle: Safe\n---\n\n# Safe\n\nBody.\n", encoding="utf-8"
    )
    await api_module.ingest(base_root, embedder=FakeEmbeddings())

    abs_path.write_text(_ALIAS_MD, encoding="utf-8")

    resp = await server_client.get(f"/v1/base/pages/{rel}")
    assert resp.status_code == 422, resp.text
    assert resp.json()["error"]["code"] == "frontmatter_unsafe"


@pytest.mark.asyncio
async def test_get_page_route_fails_closed_on_oversized_frontmatter_at_json_boundary(
    server_client: httpx.AsyncClient,
    base_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Defense-in-depth at the HTTP/JSON boundary: even if ``parse_any``
    returned a dict with shared references exceeding the JSON byte budget,
    ``GET /v1/base/pages/{path}`` fails closed with HTTP 422 before JSON
    encoding runs."""
    rel = "sources/notes/boundary.md"
    abs_path = base_root / rel
    abs_path.parent.mkdir(parents=True, exist_ok=True)
    abs_path.write_text(
        "---\ntitle: Boundary\n---\n\n# Boundary\n\nBody.\n", encoding="utf-8"
    )
    await api_module.ingest(base_root, embedder=FakeEmbeddings())

    leaf = ["abcd", "efgh"]
    shared_fm: dict[str, Any] = {"items": [leaf, leaf, leaf, leaf]}

    def _fake_parse_any(path: Path, *, rel_path: str) -> ParsedDocument:
        return ParsedDocument(
            path=rel_path,
            title="Boundary",
            body="# Boundary\n\nBody.\n",
            frontmatter=shared_fm,
            hash="deadbeef",
            mtime=1.0,
        )

    monkeypatch.setattr(yaml_safe, "DEFAULT_MAX_FRONTMATTER_JSON_BYTES", 32)
    monkeypatch.setattr(api_pages, "parse_any", _fake_parse_any)

    resp = await server_client.get(f"/v1/base/pages/{rel}")
    assert resp.status_code == 422, resp.text
    assert resp.json()["error"]["code"] == "frontmatter_unsafe"


@pytest.mark.asyncio
async def test_import_route_rejects_hex_bigint_frontmatter(
    server_client: httpx.AsyncClient,
    base_root: Path,
) -> None:
    """Hex big-integers exceeding Python's int_max_str_digits must fail closed
    on ``POST /v1/import`` rather than being swallowed and committed."""
    md_bytes = (f"---\nn: 0x{'f' * 4000}\n---\n\n# BigInt\n\nBody.\n").encode()
    files = {"sources/bigint.md": md_bytes}
    manifest = packages_manifest(
        files, [{"md_path": "sources/bigint.md", "asset_paths": []}]
    )
    resp = await server_client.post(
        "/v1/import",
        files={"payload": ("u.tar.gz", tar_bytes(files), "application/gzip")},
        data={"manifest": json.dumps(manifest)},
    )
    assert resp.status_code == 400, resp.text
    assert resp.json()["error"]["code"] == "import_frontmatter_unsafe"
    assert not (base_root / "sources" / "bigint.md").exists()


@pytest.mark.asyncio
async def test_get_page_route_rejects_binary_nul_expansion_and_preserves_syntax_fallback(
    server_client: httpx.AsyncClient,
    base_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``!!binary`` NUL-byte JSON escape expansion fails closed with HTTP 422,
    while ordinary malformed YAML syntax still degrades gracefully to 200."""
    import base64

    rel = "sources/notes/binary-and-syntax.md"
    abs_path = base_root / rel
    abs_path.parent.mkdir(parents=True, exist_ok=True)
    abs_path.write_text(
        "---\ntitle: OK\n---\n\n# OK\n\nBody.\n", encoding="utf-8"
    )
    await api_module.ingest(base_root, embedder=FakeEmbeddings())

    b64 = base64.b64encode(b"\x00" * 50).decode()
    abs_path.write_text(
        f"---\nb: !!binary {b64}\n---\n\n# OK\n\nBody.\n", encoding="utf-8"
    )
    monkeypatch.setattr(yaml_safe, "DEFAULT_MAX_FRONTMATTER_JSON_BYTES", 100)
    resp = await server_client.get(f"/v1/base/pages/{rel}")
    assert resp.status_code == 422, resp.text
    assert resp.json()["error"]["code"] == "frontmatter_unsafe"

    # Ordinary malformed YAML syntax degrades gracefully (200, empty frontmatter & anchors).
    abs_path.write_text(
        "---\ntitle: : :\n - bad: indent\n---\n\nBody readable.\n",
        encoding="utf-8",
    )
    resp2 = await server_client.get(f"/v1/base/pages/{rel}")
    assert resp2.status_code == 200, resp2.text
    body2 = resp2.json()
    assert body2["frontmatter"] == {}
    assert body2["anchors"] == []


@pytest.mark.asyncio
async def test_import_and_get_page_allow_normal_frontmatter(
    server_client: httpx.AsyncClient,
    base_root: Path,
) -> None:
    """Normal front-matter (scalar/list/custom keys, no aliases) imports,
    ingests, and reads cleanly through the HTTP boundary."""
    md_bytes = (
        b"---\n"
        b"title: Normal Note\n"
        b"tags: [alpha, beta]\n"
        b"custom:\n"
        b"  owner: ops\n"
        b"---\n\n"
        b"# Normal Note\n\nSafe body text.\n"
    )
    files = {"sources/normal.md": md_bytes}
    manifest = packages_manifest(
        files, [{"md_path": "sources/normal.md", "asset_paths": []}]
    )
    imp = await server_client.post(
        "/v1/import",
        files={"payload": ("u.tar.gz", tar_bytes(files), "application/gzip")},
        data={"manifest": json.dumps(manifest)},
    )
    assert imp.status_code == 200, imp.text
    assert imp.json()["committed"] == [0]

    await api_module.ingest(base_root, embedder=FakeEmbeddings())
    page_resp = await server_client.get("/v1/base/pages/sources/normal.md")
    assert page_resp.status_code == 200, page_resp.text
    payload = page_resp.json()
    assert payload["frontmatter"] == {
        "title": "Normal Note",
        "tags": ["alpha", "beta"],
        "custom": {"owner": "ops"},
    }
