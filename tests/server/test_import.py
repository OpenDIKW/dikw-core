"""HTTP-level tests for ``POST /v1/import`` — infrastructure layer.

This file covers the wire-format invariants that hold regardless of
the per-package commit model:

* tar.gz shape (path traversal, symlinks, allowed top dirs)
* manifest schema (json well-formed, files-vs-tarball mismatch)
* size limits

Per-package semantics (``packages``, ``package_sha256``, per-package
reject, commit-to-sources) live in ``test_import_packages.py``.
"""

from __future__ import annotations

import asyncio
import io
import json
import tarfile
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from dikw_core.server.errors import BadRequest
from dikw_core.server.routes_import import (
    Manifest,
    ManifestEntry,
    PackageEntry,
    _extract_safely,
    _verify_markdown_refs,
)

from ._import_helpers import packages_manifest, sha256, tar_bytes

# ---- happy path --------------------------------------------------------


@pytest.mark.asyncio
async def test_import_commits_into_sources(
    server_client: httpx.AsyncClient,
    base_root: Any,
) -> None:
    """Single-package import commits the md straight into
    ``<base>/sources/`` and returns committed=[0]."""
    files = {"sources/notes/x.md": b"# x\nhello\n"}
    manifest = packages_manifest(
        files,
        [{"md_path": "sources/notes/x.md", "asset_paths": []}],
    )
    payload = tar_bytes(files)
    resp = await server_client.post(
        "/v1/import",
        files={"payload": ("u.tar.gz", payload, "application/gzip")},
        data={"manifest": json.dumps(manifest)},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["committed"] == [0]
    assert body["rejected"] == []
    assert (base_root / "sources" / "notes" / "x.md").read_bytes() == files[
        "sources/notes/x.md"
    ]


# ---- manifest validation -----------------------------------------------


@pytest.mark.asyncio
async def test_manifest_missing_file_rejected(
    server_client: httpx.AsyncClient,
) -> None:
    """A manifest entry pointing to a path that isn't in the tar fails
    schema validation — no per-package machinery can recover from it."""
    files = {"sources/x.md": b"hello"}
    manifest = packages_manifest(
        files, [{"md_path": "sources/x.md", "asset_paths": []}]
    )
    manifest["files"].append(
        {"path": "sources/ghost.md", "size": 5, "sha256": "0" * 64}
    )
    payload = tar_bytes(files)
    resp = await server_client.post(
        "/v1/import",
        files={"payload": ("u.tar.gz", payload, "application/gzip")},
        data={"manifest": json.dumps(manifest)},
    )
    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == "manifest_missing_files"


@pytest.mark.asyncio
async def test_manifest_extra_file_rejected(
    server_client: httpx.AsyncClient,
) -> None:
    """A file in the tar but not in the manifest's ``files`` list is a
    schema-level error (every tar member must be declared)."""
    files = {"sources/x.md": b"hello", "sources/y.md": b"world"}
    manifest = packages_manifest(
        {"sources/x.md": files["sources/x.md"]},
        [{"md_path": "sources/x.md", "asset_paths": []}],
    )
    payload = tar_bytes(files)
    resp = await server_client.post(
        "/v1/import",
        files={"payload": ("u.tar.gz", payload, "application/gzip")},
        data={"manifest": json.dumps(manifest)},
    )
    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == "manifest_extra_files"


@pytest.mark.asyncio
async def test_manifest_invalid_json_rejected(
    server_client: httpx.AsyncClient,
) -> None:
    payload = tar_bytes({"sources/x.md": b"hello"})
    resp = await server_client.post(
        "/v1/import",
        files={"payload": ("u.tar.gz", payload, "application/gzip")},
        data={"manifest": "{not json"},
    )
    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == "manifest_malformed"


# ---- tarball shape validation -------------------------------------------


@pytest.mark.asyncio
async def test_tar_path_traversal_rejected(
    server_client: httpx.AsyncClient,
) -> None:
    """A literal ``../escape.md`` member must never write outside the
    staging root. Build the tar by hand because tarfile's high-level
    API normalises leading separators — we want the literal escape."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        ti = tarfile.TarInfo("../escape.md")
        body = b"nope"
        ti.size = len(body)
        tf.addfile(ti, io.BytesIO(body))
    payload = buf.getvalue()
    files = {"../escape.md": b"nope"}
    manifest = {
        "files": [
            {
                "path": "../escape.md",
                "size": 4,
                "sha256": sha256(b"nope"),
            }
        ],
        "packages": [],
        "total_bytes": 4,
    }
    _ = files
    resp = await server_client.post(
        "/v1/import",
        files={"payload": ("u.tar.gz", payload, "application/gzip")},
        data={"manifest": json.dumps(manifest)},
    )
    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == "tar_path_traversal"


@pytest.mark.asyncio
async def test_tar_outside_allowed_top_dirs_rejected(
    server_client: httpx.AsyncClient,
) -> None:
    """``sources/`` is the only allowed top-level dir in the new
    packages model (assets get co-located under ``sources/`` to
    preserve sibling-of-md asset resolution)."""
    files = {"knowledge/index.md": b"# index"}
    payload = tar_bytes(files)
    manifest = {
        "files": [
            {
                "path": "knowledge/index.md",
                "size": len(files["knowledge/index.md"]),
                "sha256": sha256(files["knowledge/index.md"]),
            }
        ],
        "packages": [],
        "total_bytes": len(files["knowledge/index.md"]),
    }
    resp = await server_client.post(
        "/v1/import",
        files={"payload": ("u.tar.gz", payload, "application/gzip")},
        data={"manifest": json.dumps(manifest)},
    )
    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == "tar_unexpected_path"


@pytest.mark.asyncio
async def test_tar_with_symlink_rejected(
    server_client: httpx.AsyncClient,
) -> None:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        ti = tarfile.TarInfo("sources/link.md")
        ti.type = tarfile.SYMTYPE
        ti.linkname = "/etc/passwd"
        tf.addfile(ti)
    payload = buf.getvalue()
    resp = await server_client.post(
        "/v1/import",
        files={"payload": ("u.tar.gz", payload, "application/gzip")},
        data={
            "manifest": json.dumps(
                {"files": [], "packages": [], "total_bytes": 0}
            )
        },
    )
    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == "tar_link_forbidden"


@pytest.mark.asyncio
async def test_import_too_large_rejected(
    server_client: httpx.AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DIKW_SERVER_MAX_IMPORT_BYTES", "256")
    big = b"a" * 4096
    files = {"sources/big.md": big}
    manifest = packages_manifest(
        files, [{"md_path": "sources/big.md", "asset_paths": []}]
    )
    payload = tar_bytes(files)
    resp = await server_client.post(
        "/v1/import",
        files={"payload": ("u.tar.gz", payload, "application/gzip")},
        data={"manifest": json.dumps(manifest)},
    )
    assert resp.status_code == 413
    assert resp.headers.get("connection") == "close"
    body = resp.json()
    assert body["error"]["code"] == "import_too_large"
    assert body["error"]["detail"]["max_bytes"] == 256


@pytest.mark.asyncio
async def test_import_oversized_content_length_rejected_before_multipart_spool(
    server_client: httpx.AsyncClient,
    base_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An oversized ``Content-Length`` must be rejected with 413 before
    Starlette's multipart parser runs or reads any request body bytes."""
    import starlette.formparsers

    monkeypatch.setenv("DIKW_SERVER_MAX_IMPORT_BYTES", "512")

    parse_called = False
    orig_parse = starlette.formparsers.MultiPartParser.parse

    async def spy_parse(self: Any) -> Any:
        nonlocal parse_called
        parse_called = True
        return await orig_parse(self)

    monkeypatch.setattr(starlette.formparsers.MultiPartParser, "parse", spy_parse)

    async def never_read() -> AsyncIterator[bytes]:
        pytest.fail("body stream must not be read when Content-Length exceeds quota")
        yield b""  # pragma: no cover

    resp = await server_client.post(
        "/v1/import",
        headers={
            "content-type": "multipart/form-data; boundary=testboundary",
            "content-length": "4096",
        },
        content=never_read(),
    )
    assert resp.status_code == 413
    assert resp.headers.get("connection") == "close"
    body = resp.json()
    assert body["error"]["code"] == "import_too_large"
    assert body["error"]["detail"]["max_bytes"] == 512
    assert not parse_called
    staging_parent = base_root / ".dikw" / "staging"
    assert not staging_parent.exists() or list(staging_parent.iterdir()) == []


@pytest.mark.asyncio
async def test_import_chunked_body_aborts_before_spooling_past_quota(
    server_client: httpx.AsyncClient,
    base_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A chunked multipart upload with no ``Content-Length`` must abort mid-stream
    as soon as received ASGI bytes exceed ``DIKW_SERVER_MAX_IMPORT_BYTES``,
    closing any partially opened spool file immediately."""
    import starlette.formparsers

    monkeypatch.setenv("DIKW_SERVER_MAX_IMPORT_BYTES", "1024")

    opened_spools: list[Any] = []
    orig_spool = starlette.formparsers.SpooledTemporaryFile

    def tracked_spool(*args: Any, **kwargs: Any) -> Any:
        fh = orig_spool(*args, **kwargs)
        opened_spools.append(fh)
        return fh

    monkeypatch.setattr(starlette.formparsers, "SpooledTemporaryFile", tracked_spool)

    boundary = b"testboundary"
    part_header = (
        b"--" + boundary + b"\r\n"
        b'Content-Disposition: form-data; name="payload"; filename="u.tar.gz"\r\n'
        b"Content-Type: application/gzip\r\n\r\n"
    )
    chunks_sent = 0

    async def stream() -> AsyncIterator[bytes]:
        nonlocal chunks_sent
        chunks_sent += 1
        yield part_header
        chunks_sent += 1
        yield b"x" * 512  # starts spooling file part; still under 1024 bytes
        chunks_sent += 1
        yield b"y" * 512  # pushes received bytes past 1024 -> must abort here
        pytest.fail("read past the import wire limit")

    resp = await server_client.post(
        "/v1/import",
        headers={"content-type": f"multipart/form-data; boundary={boundary.decode()}"},
        content=stream(),
    )
    assert resp.status_code == 413
    assert resp.headers.get("connection") == "close"
    body = resp.json()
    assert body["error"]["code"] == "import_too_large"
    assert body["error"]["detail"]["max_bytes"] == 1024
    assert chunks_sent == 3
    assert opened_spools
    assert all(fh.closed for fh in opened_spools)
    staging_parent = base_root / ".dikw" / "staging"
    assert not staging_parent.exists() or list(staging_parent.iterdir()) == []


@pytest.mark.asyncio
async def test_import_lying_content_length_aborts_at_wire_quota(
    server_client: httpx.AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A small or malformed ``Content-Length`` header cannot bypass the receive
    byte counter."""
    monkeypatch.setenv("DIKW_SERVER_MAX_IMPORT_BYTES", "512")

    boundary = b"lyingboundary"
    part_header = (
        b"--" + boundary + b"\r\n"
        b'Content-Disposition: form-data; name="payload"; filename="u.tar.gz"\r\n'
        b"Content-Type: application/gzip\r\n\r\n"
    )

    for bad_cl in ("100", "not-a-number"):

        async def stream() -> AsyncIterator[bytes]:
            yield part_header
            yield b"z" * 450  # crosses 512 bytes
            pytest.fail("read past the import wire limit")

        resp = await server_client.post(
            "/v1/import",
            headers={
                "content-type": f"multipart/form-data; boundary={boundary.decode()}",
                "content-length": bad_cl,
            },
            content=stream(),
        )
        assert resp.status_code == 413
        assert resp.json()["error"]["code"] == "import_too_large"


@pytest.mark.asyncio
async def test_import_unauthenticated_rejected_before_reading_body(
    server_client_with_token: tuple[httpx.AsyncClient, str],
) -> None:
    """When auth is enabled, an unauthenticated ``POST /v1/import`` must fail
    with 401 before reading or spooling any request body bytes."""
    client, _token = server_client_with_token

    async def never_read() -> AsyncIterator[bytes]:
        pytest.fail("body must not be read for unauthenticated import")
        yield b""  # pragma: no cover

    resp = await client.post(
        "/v1/import",
        headers={"content-type": "multipart/form-data; boundary=authboundary"},
        content=never_read(),
    )
    assert resp.status_code == 401


@pytest.mark.asyncio
async def test_import_rejects_bad_content_type_and_missing_multipart_parts(
    server_client: httpx.AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-multipart requests, malformed multipart bodies (including
    ``python-multipart`` ``FormParserError`` and truncated uploads), and missing
    required parts return clean 4xx ``ApiError`` envelopes without leaking spool files."""
    import starlette.formparsers

    opened_spools: list[Any] = []
    orig_spool = starlette.formparsers.SpooledTemporaryFile

    def tracked_spool(*args: Any, **kwargs: Any) -> Any:
        fh = orig_spool(*args, **kwargs)
        opened_spools.append(fh)
        return fh

    monkeypatch.setattr(starlette.formparsers, "SpooledTemporaryFile", tracked_spool)

    # Wrong Content-Type rejected before reading body.
    async def never_read() -> AsyncIterator[bytes]:
        pytest.fail("non-multipart body should not be read")
        yield b""  # pragma: no cover

    bad_ct = await server_client.post(
        "/v1/import",
        headers={"content-type": "application/json"},
        content=never_read(),
    )
    assert bad_ct.status_code == 400
    assert bad_ct.json()["error"]["code"] == "invalid_content_type"

    # Missing boundary -> 400 invalid_multipart.
    no_boundary = await server_client.post(
        "/v1/import",
        headers={"content-type": "multipart/form-data"},
        content=b"",
    )
    assert no_boundary.status_code == 400
    assert no_boundary.json()["error"]["code"] == "invalid_multipart"

    # Malformed body mismatching declared boundary -> 400 invalid_multipart (not 500).
    bad_body = await server_client.post(
        "/v1/import",
        headers={"content-type": "multipart/form-data; boundary=testboundary"},
        content=b"not-a-valid-multipart-body",
    )
    assert bad_body.status_code == 400
    assert bad_body.json()["error"]["code"] == "invalid_multipart"

    # Overlong boundary (>256 bytes) -> 400 invalid_multipart (not 500).
    overlong_boundary = await server_client.post(
        "/v1/import",
        headers={"content-type": f"multipart/form-data; boundary={'a' * 300}"},
        content=b"",
    )
    assert overlong_boundary.status_code == 400
    assert overlong_boundary.json()["error"]["code"] == "invalid_multipart"

    # Valid file part followed by malformed second part header -> 400 + spool closed.
    opened_spools.clear()
    bad_second_header = (
        b"--hb\r\n"
        b'Content-Disposition: form-data; name="payload"; filename="u.tar.gz"\r\n'
        b"Content-Type: application/gzip\r\n\r\n"
        b"partial-data\r\n"
        b"--hb\r\n"
        b"Bad Header: 1\r\n\r\n"
    )
    bad_hdr_resp = await server_client.post(
        "/v1/import",
        headers={"content-type": "multipart/form-data; boundary=hb"},
        content=bad_second_header,
    )
    assert bad_hdr_resp.status_code == 400
    assert bad_hdr_resp.json()["error"]["code"] == "invalid_multipart"
    assert opened_spools
    assert all(fh.closed for fh in opened_spools)

    # Truncated multipart upload (file part opened, EOF without closing boundary)
    # -> 400 invalid_multipart and spool file closed immediately.
    opened_spools.clear()
    truncated_body = (
        b"--trunc\r\n"
        b'Content-Disposition: form-data; name="payload"; filename="u.tar.gz"\r\n'
        b"Content-Type: application/gzip\r\n\r\n"
        b"unterminated-bytes"
    )
    trunc_resp = await server_client.post(
        "/v1/import",
        headers={"content-type": "multipart/form-data; boundary=trunc"},
        content=truncated_body,
    )
    assert trunc_resp.status_code == 400
    assert trunc_resp.json()["error"]["code"] == "invalid_multipart"
    assert opened_spools
    assert all(fh.closed for fh in opened_spools)

    # Truncated multipart AFTER complete payload + manifest parts (trailing
    # unfinished part with no closing --boundary--) -> must NOT commit; 400.
    opened_spools.clear()
    files = {"sources/trunc_after.md": b"# trunc\n"}
    manifest = packages_manifest(
        files, [{"md_path": "sources/trunc_after.md", "asset_paths": []}]
    )
    payload = tar_bytes(files)
    trunc_after_valid = (
        b"--ta\r\n"
        b'Content-Disposition: form-data; name="payload"; filename="u.tar.gz"\r\n'
        b"Content-Type: application/gzip\r\n\r\n"
        + payload
        + b"\r\n--ta\r\n"
        b'Content-Disposition: form-data; name="manifest"\r\n\r\n'
        + json.dumps(manifest).encode()
        + b"\r\n--ta\r\n"
        b'Content-Disposition: form-data; name="extra"\r\n\r\npartial'
    )
    trunc_after_resp = await server_client.post(
        "/v1/import",
        headers={"content-type": "multipart/form-data; boundary=ta"},
        content=trunc_after_valid,
    )
    assert trunc_after_resp.status_code == 400
    assert trunc_after_resp.json()["error"]["code"] == "invalid_multipart"
    assert opened_spools
    assert all(fh.closed for fh in opened_spools)

    # Invalid charset / UnicodeError during multipart field decode (e.g. punycode
    # raises bare UnicodeError, not UnicodeDecodeError) -> 400 invalid_multipart (not 500).
    bad_cs_body = (
        b"--cs\r\n"
        b'Content-Disposition: form-data; name="manifest"\r\n\r\n'
        b"zzzzzzzzz\r\n"
        b"--cs--\r\n"
    )
    cs_resp = await server_client.post(
        "/v1/import",
        headers={"content-type": "multipart/form-data; boundary=cs; charset=punycode"},
        content=bad_cs_body,
    )
    assert cs_resp.status_code == 400
    assert cs_resp.json()["error"]["code"] == "invalid_multipart"

    # Missing payload part -> 400 payload_missing.
    missing_payload = await server_client.post(
        "/v1/import",
        data={"manifest": json.dumps({"files": [], "packages": [], "total_bytes": 0})},
        files={"other": ("x.txt", b"hi", "text/plain")},
    )
    assert missing_payload.status_code == 400
    assert missing_payload.json()["error"]["code"] == "payload_missing"

    # Missing manifest part -> 400 manifest_missing.
    missing_manifest = await server_client.post(
        "/v1/import",
        files={"payload": ("u.tar.gz", tar_bytes({"sources/a.md": b"hi"}), "application/gzip")},
    )
    assert missing_manifest.status_code == 400
    assert missing_manifest.json()["error"]["code"] == "manifest_missing"


@pytest.mark.asyncio
async def test_import_stalled_upload_times_out_and_closes_spool(
    server_client: httpx.AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stalled upload must time out with 408 ``import_timeout``, close any
    partially opened spool file, and release its inflight slot."""
    import starlette.formparsers

    from dikw_core.server import routes_import

    monkeypatch.setattr(routes_import, "_IMPORT_RECEIVE_IDLE_TIMEOUT_S", 0.05)

    opened_spools: list[Any] = []
    orig_spool = starlette.formparsers.SpooledTemporaryFile

    def tracked_spool(*args: Any, **kwargs: Any) -> Any:
        fh = orig_spool(*args, **kwargs)
        opened_spools.append(fh)
        return fh

    monkeypatch.setattr(starlette.formparsers, "SpooledTemporaryFile", tracked_spool)

    stall = asyncio.Event()

    async def stalled_stream() -> AsyncIterator[bytes]:
        yield (
            b"--stall\r\n"
            b'Content-Disposition: form-data; name="payload"; filename="u.tar.gz"\r\n'
            b"Content-Type: application/gzip\r\n\r\n"
            b"abc"
        )
        await stall.wait()

    resp = await server_client.post(
        "/v1/import",
        headers={"content-type": "multipart/form-data; boundary=stall"},
        content=stalled_stream(),
    )
    assert resp.status_code == 408
    assert resp.json()["error"]["code"] == "import_timeout"
    assert opened_spools
    assert all(fh.closed for fh in opened_spools)


@pytest.mark.asyncio
async def test_import_trickle_upload_exceeds_total_timeout_and_closes_spool(
    server_client: httpx.AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A trickle-slow upload that keeps resetting the idle timer must still abort
    with 408 ``import_timeout`` once total receive time is exceeded."""
    import starlette.formparsers

    from dikw_core.server import routes_import

    monkeypatch.setattr(routes_import, "_IMPORT_RECEIVE_IDLE_TIMEOUT_S", 5.0)
    monkeypatch.setattr(routes_import, "_IMPORT_RECEIVE_TOTAL_TIMEOUT_S", 0.08)

    opened_spools: list[Any] = []
    orig_spool = starlette.formparsers.SpooledTemporaryFile

    def tracked_spool(*args: Any, **kwargs: Any) -> Any:
        fh = orig_spool(*args, **kwargs)
        opened_spools.append(fh)
        return fh

    monkeypatch.setattr(starlette.formparsers, "SpooledTemporaryFile", tracked_spool)

    async def trickle_stream() -> AsyncIterator[bytes]:
        yield (
            b"--trickle\r\n"
            b'Content-Disposition: form-data; name="payload"; filename="u.tar.gz"\r\n'
            b"Content-Type: application/gzip\r\n\r\n"
        )
        for _ in range(20):
            await asyncio.sleep(0.02)
            yield b"a"

    resp = await server_client.post(
        "/v1/import",
        headers={"content-type": "multipart/form-data; boundary=trickle"},
        content=trickle_stream(),
    )
    assert resp.status_code == 408
    assert resp.json()["error"]["code"] == "import_timeout"
    assert opened_spools
    assert all(fh.closed for fh in opened_spools)


@pytest.mark.asyncio
async def test_import_client_disconnect_returns_400_and_closes_spool(
    runtime: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mid-upload ``http.disconnect`` closes any opened spool file and returns
    a clean 400 ``client_disconnected`` response without an unhandled 500."""
    import starlette.formparsers

    from dikw_core.server.app import build_app

    opened_spools: list[Any] = []
    orig_spool = starlette.formparsers.SpooledTemporaryFile

    def tracked_spool(*args: Any, **kwargs: Any) -> Any:
        fh = orig_spool(*args, **kwargs)
        opened_spools.append(fh)
        return fh

    monkeypatch.setattr(starlette.formparsers, "SpooledTemporaryFile", tracked_spool)

    async def _factory() -> Any:
        return runtime

    app = build_app(runtime_factory=_factory, auth=runtime.auth)
    messages = iter(
        [
            {
                "type": "http.request",
                "body": (
                    b"--disc\r\n"
                    b'Content-Disposition: form-data; name="payload"; filename="u.tar.gz"\r\n'
                    b"Content-Type: application/gzip\r\n\r\n"
                    b"partial"
                ),
                "more_body": True,
            },
            {"type": "http.disconnect"},
        ]
    )

    async def receive() -> dict[str, Any]:
        return next(messages, {"type": "http.disconnect"})

    sent: list[dict[str, Any]] = []

    async def send(msg: dict[str, Any]) -> None:
        sent.append(msg)

    scope: dict[str, Any] = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/import",
        "raw_path": b"/v1/import",
        "query_string": b"",
        "headers": [(b"content-type", b"multipart/form-data; boundary=disc")],
        "client": ("127.0.0.1", 12345),
        "server": ("127.0.0.1", 8765),
    }

    async with app.router.lifespan_context(app):
        await app(scope, receive, send)

    start_msg = next(m for m in sent if m["type"] == "http.response.start")
    body_bytes = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
    assert start_msg["status"] == 400
    assert json.loads(body_bytes)["error"]["code"] == "client_disconnected"
    assert opened_spools
    assert all(fh.closed for fh in opened_spools)


@pytest.mark.asyncio
async def test_import_openapi_declares_multipart_request_body(
    server_client: httpx.AsyncClient,
) -> None:
    """``/openapi.json`` must continue advertising the multipart ``payload`` and
    ``manifest`` fields for ``POST /v1/import``."""
    resp = await server_client.get("/openapi.json")
    assert resp.status_code == 200
    op = resp.json()["paths"]["/v1/import"]["post"]
    schema = op["requestBody"]["content"]["multipart/form-data"]["schema"]
    assert set(schema["required"]) == {"payload", "manifest"}
    assert schema["properties"]["payload"]["format"] == "binary"
    assert schema["properties"]["manifest"]["type"] == "string"


@pytest.mark.asyncio
async def test_save_payload_enforces_defense_in_depth_quota(tmp_path: Path) -> None:
    """Direct callers of ``_save_payload`` still hit the 413 ``import_too_large`` cap."""
    from starlette.datastructures import UploadFile as StarletteUploadFile

    from dikw_core.server.errors import ApiError
    from dikw_core.server.routes_import import _save_payload

    upload = StarletteUploadFile(file=io.BytesIO(b"x" * 128), filename="u.tar.gz")
    try:
        with pytest.raises(ApiError) as exc_info:
            await _save_payload(upload, tmp_path / "out.tar.gz", max_bytes=64)
        assert exc_info.value.status_code == 413
        assert exc_info.value.code == "import_too_large"
    finally:
        await upload.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "md_body",
    [
        b"# pwn\n![](/abs/path/to/file.png)\n",
        b"# pwn\n![](../.dikw/auth.json)\n",
        b"# pwn\n![](../../outside.png)\n",
        b"# pwn\n![[../.dikw/auth.json]]\n",
        b"# pwn\n![[/etc/hosts|alias]]\n",
        b"# pwn\n![](file:///tmp/secret.png)\n",
        b"# pwn\n![](C:\\Windows\\win.ini)\n",
    ],
)
async def test_import_rejects_markdown_with_outside_root_image_ref(
    server_client: httpx.AsyncClient,
    base_root: Any,
    md_body: bytes,
) -> None:
    """Server import must mirror client-side containment and reject markdown
    containing absolute or escaping image references before committing."""
    files = {"sources/pwn.md": md_body}
    manifest = packages_manifest(
        files, [{"md_path": "sources/pwn.md", "asset_paths": []}]
    )
    payload = tar_bytes(files)
    resp = await server_client.post(
        "/v1/import",
        files={"payload": ("u.tar.gz", payload, "application/gzip")},
        data={"manifest": json.dumps(manifest)},
    )
    assert resp.status_code == 400, resp.text
    assert resp.json()["error"]["code"] == "import_asset_outside_root"
    assert not (base_root / "sources" / "pwn.md").exists()


@pytest.mark.asyncio
async def test_import_rejects_smuggled_markdown_in_asset_paths(
    server_client: httpx.AsyncClient,
    base_root: Any,
) -> None:
    """A malicious .md listed under ``asset_paths`` instead of ``md_path``
    must still be inspected and rejected before commit."""
    files = {
        "sources/benign.md": b"# ok\nbody\n",
        "sources/evil.md": b"# evil\n![](../.dikw/auth.json)\n",
    }
    manifest = packages_manifest(
        files,
        [{"md_path": "sources/benign.md", "asset_paths": ["sources/evil.md"]}],
    )
    payload = tar_bytes(files)
    resp = await server_client.post(
        "/v1/import",
        files={"payload": ("u.tar.gz", payload, "application/gzip")},
        data={"manifest": json.dumps(manifest)},
    )
    assert resp.status_code == 400, resp.text
    assert resp.json()["error"]["code"] == "import_asset_outside_root"
    assert not (base_root / "sources" / "benign.md").exists()
    assert not (base_root / "sources" / "evil.md").exists()


def test_verify_markdown_refs_skips_non_file_md_path(tmp_path: Path) -> None:
    """Defensive guard: ``_verify_markdown_refs`` ignores manifest markdown
    entries whose staged path is not a regular file."""
    staging = tmp_path / "staging"
    (staging / "sources").mkdir(parents=True)
    manifest = Manifest(
        files=[
            ManifestEntry(path="sources/missing.md", size=0, sha256="0" * 64)
        ],
        packages=[
            PackageEntry(
                id=0,
                md_path="sources/missing.md",
                asset_paths=[],
                package_sha256="0" * 64,
            )
        ],
        total_bytes=0,
    )
    _verify_markdown_refs(staging, manifest)


# ---- uncompressed import quota (gzip-bomb defence) ----------------------


@pytest.mark.asyncio
async def test_import_rejects_uncompressed_single_member_over_quota(
    server_client: httpx.AsyncClient,
    base_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A highly compressible payload under the compressed wire limit whose
    uncompressed member exceeds ``DIKW_SERVER_MAX_IMPORT_BYTES`` must be
    rejected with ``import_too_large`` without committing or leaking staging."""
    monkeypatch.setenv("DIKW_SERVER_MAX_IMPORT_BYTES", "4096")
    # 64 KiB of repeated bytes compresses to ~200 B (well under 4096 B).
    compressible = b"A" * (64 * 1024)
    files = {"sources/expand.md": compressible}
    payload = tar_bytes(files)
    assert len(payload) < 1024, "fixture must stay well below compressed quota"
    manifest = packages_manifest(
        files, [{"md_path": "sources/expand.md", "asset_paths": []}]
    )

    resp = await server_client.post(
        "/v1/import",
        files={"payload": ("u.tar.gz", payload, "application/gzip")},
        data={"manifest": json.dumps(manifest)},
    )
    assert resp.status_code == 400, resp.text
    assert resp.json()["error"]["code"] == "import_too_large"
    assert not (base_root / "sources" / "expand.md").exists()
    staging_parent = base_root / ".dikw" / "staging"
    assert not staging_parent.exists() or list(staging_parent.iterdir()) == []


@pytest.mark.asyncio
async def test_import_rejects_uncompressed_total_across_multiple_members(
    server_client: httpx.AsyncClient,
    base_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Several members each individually under the quota whose combined
    uncompressed size exceeds ``DIKW_SERVER_MAX_IMPORT_BYTES`` must be
    rejected with ``import_too_large``."""
    monkeypatch.setenv("DIKW_SERVER_MAX_IMPORT_BYTES", "4096")
    files = {
        "sources/part1.md": b"B" * 2048,
        "sources/part2.md": b"C" * 2048,
        "sources/part3.md": b"D" * 2048,
    }
    payload = tar_bytes(files)
    assert len(payload) < 1024
    manifest = packages_manifest(
        files,
        [
            {"md_path": "sources/part1.md", "asset_paths": []},
            {"md_path": "sources/part2.md", "asset_paths": []},
            {"md_path": "sources/part3.md", "asset_paths": []},
        ],
    )

    resp = await server_client.post(
        "/v1/import",
        files={"payload": ("u.tar.gz", payload, "application/gzip")},
        data={"manifest": json.dumps(manifest)},
    )
    assert resp.status_code == 400, resp.text
    assert resp.json()["error"]["code"] == "import_too_large"
    for name in ("part1.md", "part2.md", "part3.md"):
        assert not (base_root / "sources" / name).exists()


@pytest.mark.asyncio
async def test_import_accepts_uncompressed_payload_within_quota(
    server_client: httpx.AsyncClient,
    base_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A valid payload whose compressed AND uncompressed sizes fit within
    ``DIKW_SERVER_MAX_IMPORT_BYTES`` must still succeed even though tar
    framing headers push the raw tar stream above a small test quota."""
    monkeypatch.setenv("DIKW_SERVER_MAX_IMPORT_BYTES", "2048")
    body = b"# ok\n" + (b"x" * 1024) + b"\n"
    files = {"sources/within.md": body}
    payload = tar_bytes(files)
    manifest = packages_manifest(
        files, [{"md_path": "sources/within.md", "asset_paths": []}]
    )

    resp = await server_client.post(
        "/v1/import",
        files={"payload": ("u.tar.gz", payload, "application/gzip")},
        data={"manifest": json.dumps(manifest)},
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["committed"] == [0]
    assert (base_root / "sources" / "within.md").read_bytes() == body


def test_extract_safely_rejects_oversized_tarinfo_before_extracting(
    tmp_path: Path,
) -> None:
    """A tar member whose header declares a size above quota must fail
    immediately with ``import_too_large`` without extracting the file."""
    tar_path = tmp_path / "oversized.tar.gz"
    target = tmp_path / "stage"
    target.mkdir()
    tar_path.write_bytes(tar_bytes({"sources/big.md": b"Z" * 4096}))

    with pytest.raises(BadRequest) as exc_info:
        _extract_safely(tar_path, target, max_bytes=1024)
    assert exc_info.value.code == "import_too_large"
    assert not (target / "sources" / "big.md").exists()


def test_extract_safely_enforces_streaming_counter_when_tarinfo_lies(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Even if ``TarInfo.size`` under-reports the real byte count, the
    running stream-copy counter must abort with ``import_too_large`` without
    writing past the quota."""
    tar_path = tmp_path / "lying.tar.gz"
    target = tmp_path / "stage"
    target.mkdir()
    tar_path.write_bytes(tar_bytes({"sources/lie.md": b"tiny"}))

    real_extractfile = tarfile.TarFile.extractfile

    def lying_extractfile(
        self: tarfile.TarFile, member: str | tarfile.TarInfo
    ) -> Any:
        if isinstance(member, tarfile.TarInfo) and member.name == "sources/lie.md":
            return io.BytesIO(b"X" * 2048)
        return real_extractfile(self, member)

    monkeypatch.setattr(tarfile.TarFile, "extractfile", lying_extractfile)

    with pytest.raises(BadRequest) as exc_info:
        _extract_safely(tar_path, target, max_bytes=512)
    assert exc_info.value.code == "import_too_large"
    dest = target / "sources" / "lie.md"
    assert not dest.exists() or dest.stat().st_size <= 512


def test_extract_safely_rejects_non_regular_fifo_member(tmp_path: Path) -> None:
    """Special tar entries (e.g. FIFOs) must be rejected."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        ti = tarfile.TarInfo("sources/pipe")
        ti.type = tarfile.FIFOTYPE
        tf.addfile(ti)
    tar_path = tmp_path / "fifo.tar.gz"
    tar_path.write_bytes(buf.getvalue())
    target = tmp_path / "stage"
    target.mkdir()

    with pytest.raises(BadRequest) as exc_info:
        _extract_safely(tar_path, target, max_bytes=4096)
    assert exc_info.value.code == "tar_invalid"


def test_extract_safely_handles_directories_and_stream_quota(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Directory entries under ``sources/`` extract cleanly, while a
    decompressed tar stream exceeding the stream budget raises
    ``import_too_large``."""
    from dikw_core.server import routes_import

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        d = tarfile.TarInfo("sources/nested")
        d.type = tarfile.DIRTYPE
        tf.addfile(d)
        body = b"# nested\n"
        f = tarfile.TarInfo("sources/nested/doc.md")
        f.size = len(body)
        tf.addfile(f, io.BytesIO(body))
    tar_path = tmp_path / "nested.tar.gz"
    tar_path.write_bytes(buf.getvalue())

    target_ok = tmp_path / "stage_ok"
    target_ok.mkdir()
    _extract_safely(tar_path, target_ok, max_bytes=4096)
    assert (target_ok / "sources" / "nested" / "doc.md").read_bytes() == body

    # Lower the framing overhead in tests to prove the decompressed stream
    # cap surfaces as ``import_too_large`` with distinct limit metadata without
    # building a huge archive.
    monkeypatch.setattr(routes_import, "_MAX_TAR_FRAMING_BYTES", 0)
    target_cap = tmp_path / "stage_cap"
    target_cap.mkdir()
    with pytest.raises(BadRequest) as exc_info:
        _extract_safely(tar_path, target_cap, max_bytes=64)
    assert exc_info.value.code == "import_too_large"
    assert exc_info.value.detail is not None
    assert exc_info.value.detail["limit"] == "tar_stream_overhead"


def test_extract_safely_rejects_dir_file_collision(
    tmp_path: Path,
) -> None:
    """Conflicting dir/file entries in the same archive must be rejected."""
    # File followed by directory with the same name -> tar_invalid.
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        body = b"abc"
        f = tarfile.TarInfo("sources/collide")
        f.size = len(body)
        tf.addfile(f, io.BytesIO(body))
        d = tarfile.TarInfo("sources/collide")
        d.type = tarfile.DIRTYPE
        tf.addfile(d)
    tar_path = tmp_path / "collide.tar.gz"
    tar_path.write_bytes(buf.getvalue())
    target = tmp_path / "stage_collide"
    target.mkdir()
    with pytest.raises(BadRequest) as exc_info:
        _extract_safely(tar_path, target, max_bytes=4096)
    assert exc_info.value.code == "tar_invalid"

    # Directory followed by file with the same name -> tar_invalid.
    buf2 = io.BytesIO()
    with tarfile.open(fileobj=buf2, mode="w:gz") as tf:
        d = tarfile.TarInfo("sources/collide2")
        d.type = tarfile.DIRTYPE
        tf.addfile(d)
        body = b"abc"
        f = tarfile.TarInfo("sources/collide2")
        f.size = len(body)
        tf.addfile(f, io.BytesIO(body))
    tar_path2 = tmp_path / "collide2.tar.gz"
    tar_path2.write_bytes(buf2.getvalue())
    target2 = tmp_path / "stage_collide2"
    target2.mkdir()
    with pytest.raises(BadRequest) as exc_info2:
        _extract_safely(tar_path2, target2, max_bytes=4096)
    assert exc_info2.value.code == "tar_invalid"


def test_extract_safely_rejects_dir_symlink_escape(tmp_path: Path) -> None:
    """A pre-existing symlink under staging causing a directory member to
    escape must be rejected."""
    outside = tmp_path / "outside"
    outside.mkdir()
    target = tmp_path / "stage_sym"
    target.mkdir()
    try:
        (target / "sources").symlink_to(outside, target_is_directory=True)
    except (OSError, NotImplementedError) as e:  # pragma: no cover - Windows
        pytest.skip(f"symlinks unavailable in this environment: {e}")
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        d = tarfile.TarInfo("sources/escape_dir")
        d.type = tarfile.DIRTYPE
        tf.addfile(d)
    tar_path = tmp_path / "symdir.tar.gz"
    tar_path.write_bytes(buf.getvalue())
    with pytest.raises(BadRequest) as exc_info:
        _extract_safely(tar_path, target, max_bytes=4096)
    assert exc_info.value.code == "tar_path_traversal"


def test_extract_safely_rejects_oversized_pax_extended_header(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Oversized PAX extended headers must be rejected before ``tarfile``
    buffers the header payload into memory."""
    from dikw_core.server import routes_import

    monkeypatch.setattr(routes_import, "_MAX_TAR_EXTENDED_HEADER_BYTES", 512)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", format=tarfile.PAX_FORMAT) as tf:
        body = b"hi"
        ti = tarfile.TarInfo("sources/pax.md")
        ti.pax_headers = {"comment": "x" * 2048}
        ti.size = len(body)
        tf.addfile(ti, io.BytesIO(body))
    tar_path = tmp_path / "bigpax.tar.gz"
    tar_path.write_bytes(buf.getvalue())
    target = tmp_path / "stage_pax"
    target.mkdir()

    with pytest.raises(BadRequest) as exc_info:
        _extract_safely(tar_path, target, max_bytes=1024 * 1024)
    assert exc_info.value.code == "import_too_large"
    assert exc_info.value.detail is not None
    assert exc_info.value.detail["limit"] == "tar_extended_header"
    assert not (target / "sources" / "pax.md").exists()


def test_extract_safely_rejects_sparse_member(tmp_path: Path) -> None:
    """Sparse tar members are unsupported and must be rejected before
    parsing sparse maps or writing bytes."""
    from dikw_core.server.routes_import import _check_member

    ti = tarfile.TarInfo("sources/sparse.md")
    ti.sparse = [(0, 4096)]  # type: ignore[attr-defined]
    with pytest.raises(BadRequest) as exc_info:
        _check_member(ti, tmp_path)
    assert exc_info.value.code == "tar_invalid"

    # PAX GNU.sparse.major=1 / GNU.sparse.minor=0 rejected pre-parse.
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", format=tarfile.PAX_FORMAT) as tf:
        body = b"0\n"
        sp = tarfile.TarInfo("sources/pax_sparse.md")
        sp.pax_headers = {
            "GNU.sparse.major": "1",
            "GNU.sparse.minor": "0",
            "GNU.sparse.name": "sources/pax_sparse.md",
            "GNU.sparse.realsize": "4096",
        }
        sp.size = len(body)
        tf.addfile(sp, io.BytesIO(body))
    tar_path = tmp_path / "pax_sparse.tar.gz"
    tar_path.write_bytes(buf.getvalue())
    target = tmp_path / "stage_sparse"
    target.mkdir()
    with pytest.raises(BadRequest) as exc_info2:
        _extract_safely(tar_path, target, max_bytes=1024 * 1024)
    assert exc_info2.value.code == "tar_invalid"
    assert not (target / "sources" / "pax_sparse.md").exists()


def test_extract_safely_rejects_excessive_member_count(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Archives exceeding ``_MAX_TAR_MEMBERS`` must fail with
    ``import_too_large`` even when total file bytes are tiny."""
    from dikw_core.server import routes_import

    monkeypatch.setattr(routes_import, "_MAX_TAR_MEMBERS", 2)
    tar_path = tmp_path / "many.tar.gz"
    tar_path.write_bytes(
        tar_bytes(
            {
                "sources/a.md": b"a",
                "sources/b.md": b"b",
                "sources/c.md": b"c",
            }
        )
    )
    target = tmp_path / "stage_many"
    target.mkdir()
    with pytest.raises(BadRequest) as exc_info:
        _extract_safely(tar_path, target, max_bytes=1024 * 1024)
    assert exc_info.value.code == "import_too_large"
    assert exc_info.value.detail is not None
    assert exc_info.value.detail["limit"] == "tar_member_count"


def test_extract_safely_rejects_chained_pax_headers_ancestor_collision_and_nonzero_dir(
    tmp_path: Path,
) -> None:
    """Regression coverage for chained extended headers (no RecursionError),
    ancestor file/dir conflicts (400 tar_invalid instead of 500), and
    malformed DIRTYPE members with non-zero size."""
    import gzip

    # 1. Chained 0-byte XHDTYPE headers -> tar_invalid (never RecursionError).
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb") as gz:
        hdr = tarfile.TarInfo("PaxHeader")
        hdr.type = tarfile.XHDTYPE
        hdr.size = 0
        gz.write(hdr.tobuf(tarfile.USTAR_FORMAT) * 32)
        gz.write(b"\0" * 1024)
    p1 = tmp_path / "chained_pax.tar.gz"
    p1.write_bytes(buf.getvalue())
    t1 = tmp_path / "s1"
    t1.mkdir()
    with pytest.raises(BadRequest) as e1:
        _extract_safely(p1, t1, max_bytes=4096)
    assert e1.value.code == "tar_invalid"

    # 2. Ancestor regular file followed by nested child -> tar_invalid.
    buf2 = io.BytesIO()
    with tarfile.open(fileobj=buf2, mode="w:gz") as tf:
        f1 = tarfile.TarInfo("sources/a")
        f1.size = 1
        tf.addfile(f1, io.BytesIO(b"x"))
        f2 = tarfile.TarInfo("sources/a/b.md")
        f2.size = 1
        tf.addfile(f2, io.BytesIO(b"y"))
    p2 = tmp_path / "ancestor_file.tar.gz"
    p2.write_bytes(buf2.getvalue())
    t2 = tmp_path / "s2"
    t2.mkdir()
    with pytest.raises(BadRequest) as e2:
        _extract_safely(p2, t2, max_bytes=4096)
    assert e2.value.code == "tar_invalid"

    # 3. DIRTYPE member with non-zero size -> tar_invalid.
    buf3 = io.BytesIO()
    with gzip.GzipFile(fileobj=buf3, mode="wb") as gz:
        d3 = tarfile.TarInfo("sources/bigdir")
        d3.type = tarfile.DIRTYPE
        d3.size = 1024
        gz.write(d3.tobuf(tarfile.USTAR_FORMAT))
        gz.write(b"\0" * 1024)
        gz.write(b"\0" * 1024)
    p3 = tmp_path / "nonzero_dir.tar.gz"
    p3.write_bytes(buf3.getvalue())
    t3 = tmp_path / "s3"
    t3.mkdir()
    with pytest.raises(BadRequest) as e3:
        _extract_safely(p3, t3, max_bytes=4096)
    assert e3.value.code == "tar_invalid"


def test_extract_safely_gnu_longname_and_sparse_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GNU longname headers work within cap and fail over cap; all GNU
    sparse parser hooks reject before parsing sparse maps."""
    from dikw_core.server import routes_import

    long_rel = "sources/" + ("a" * 110) + ".md"
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", format=tarfile.GNU_FORMAT) as tf:
        body = b"# long\n"
        ti = tarfile.TarInfo(long_rel)
        ti.size = len(body)
        tf.addfile(ti, io.BytesIO(body))
    tar_path = tmp_path / "gnulong.tar.gz"
    tar_path.write_bytes(buf.getvalue())

    t_ok = tmp_path / "stage_ok"
    t_ok.mkdir()
    _extract_safely(tar_path, t_ok, max_bytes=4096)
    assert (t_ok / long_rel).read_bytes() == body

    monkeypatch.setattr(routes_import, "_MAX_TAR_EXTENDED_HEADER_BYTES", 32)
    t_cap = tmp_path / "stage_cap"
    t_cap.mkdir()
    with pytest.raises(BadRequest) as exc_cap:
        _extract_safely(tar_path, t_cap, max_bytes=4096)
    assert exc_cap.value.code == "import_too_large"

    # Direct verification of GNU sparse pre-parse hooks (old-style, 0.0, 0.1).
    bti = routes_import._BoundedTarInfo("sources/sp.md")
    with pytest.raises(routes_import._UnsupportedTarMember):
        bti._proc_sparse(None)  # type: ignore[arg-type]
    with pytest.raises(routes_import._UnsupportedTarMember):
        bti._proc_gnusparse_00(bti, [])
    with pytest.raises(routes_import._UnsupportedTarMember):
        bti._proc_gnusparse_01(bti, {})


def test_bounded_decompressed_stream_and_defensive_extract_branches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cover defensive extraction branches: pre-exceeded stream limit,
    negative member size, unreadable extractfile, and mkdir collisions."""
    import gzip

    from dikw_core.server import routes_import

    # 1. _BoundedDecompressedStream.read when already over limit (remaining < 0).
    gz_buf = io.BytesIO()
    with gzip.GzipFile(fileobj=gz_buf, mode="wb") as gz:
        gz.write(b"hello")
    gz_buf.seek(0)
    with gzip.GzipFile(fileobj=gz_buf, mode="rb") as gz:
        stream = routes_import._BoundedDecompressedStream(gz, limit=2)
        stream._read = 3
        with pytest.raises(routes_import._DecompressedQuotaExceeded):
            stream.read(1)

    # 2. Defensive guard when member.size < 0 -> tar_invalid.
    p_small = tmp_path / "small.tar.gz"
    p_small.write_bytes(tar_bytes({"sources/doc.md": b"hi"}))
    t_neg = tmp_path / "stage_neg"
    t_neg.mkdir()
    real_check_member = routes_import._check_member

    def _neg_size_check(member: tarfile.TarInfo, target: Path) -> Path:
        dest = real_check_member(member, target)
        member.size = -1
        return dest

    monkeypatch.setattr(routes_import, "_check_member", _neg_size_check)
    with pytest.raises(BadRequest) as e_neg:
        _extract_safely(p_small, t_neg, max_bytes=4096)
    assert e_neg.value.code == "tar_invalid"
    monkeypatch.undo()

    # 3. tf.extractfile returning None -> tar_invalid.
    t_none = tmp_path / "stage_none"
    t_none.mkdir()
    monkeypatch.setattr(tarfile.TarFile, "extractfile", lambda self, m: None)
    with pytest.raises(BadRequest) as e_none:
        _extract_safely(p_small, t_none, max_bytes=4096)
    assert e_none.value.code == "tar_invalid"
    monkeypatch.undo()

    # 4. dest.mkdir and dest.parent.mkdir raising NotADirectoryError -> tar_invalid.
    dir_buf = io.BytesIO()
    with tarfile.open(fileobj=dir_buf, mode="w:gz") as tf:
        d = tarfile.TarInfo("sources/sub")
        d.type = tarfile.DIRTYPE
        tf.addfile(d)
    p_dir = tmp_path / "dir.tar.gz"
    p_dir.write_bytes(dir_buf.getvalue())
    t_dir = tmp_path / "stage_dir"
    t_dir.mkdir()

    def _raise_not_dir(*args: Any, **kwargs: Any) -> None:
        raise NotADirectoryError("conflict")

    monkeypatch.setattr(Path, "mkdir", _raise_not_dir)
    with pytest.raises(BadRequest) as e_dir:
        _extract_safely(p_dir, t_dir, max_bytes=4096)
    assert e_dir.value.code == "tar_invalid"

    t_file = tmp_path / "stage_file"
    monkeypatch.undo()
    t_file.mkdir()
    monkeypatch.setattr(Path, "mkdir", _raise_not_dir)
    with pytest.raises(BadRequest) as e_file:
        _extract_safely(p_small, t_file, max_bytes=4096)
    assert e_file.value.code == "tar_invalid"


def test_extract_safely_preserves_filtered_mode_and_mtime(
    tmp_path: Path,
) -> None:
    """Streaming extraction must preserve data-filtered file permissions
    (e.g. keeping ``0o600`` private and stripping setuid/go+w bits) and
    original modification timestamps."""
    import stat
    import sys

    buf = io.BytesIO()
    target_mtime = 1700000000
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        priv = tarfile.TarInfo("sources/private.md")
        priv_body = b"# secret\n"
        priv.size = len(priv_body)
        priv.mode = 0o600
        priv.mtime = target_mtime
        tf.addfile(priv, io.BytesIO(priv_body))

        suid = tarfile.TarInfo("sources/suid.md")
        suid_body = b"# script\n"
        suid.size = len(suid_body)
        suid.mode = 0o4777
        suid.mtime = target_mtime + 10
        tf.addfile(suid, io.BytesIO(suid_body))

    tar_path = tmp_path / "meta.tar.gz"
    tar_path.write_bytes(buf.getvalue())
    target = tmp_path / "stage_meta"
    target.mkdir()

    _extract_safely(tar_path, target, max_bytes=4096)

    priv_st = (target / "sources" / "private.md").stat()
    assert int(priv_st.st_mtime) == target_mtime

    suid_st = (target / "sources" / "suid.md").stat()
    assert int(suid_st.st_mtime) == target_mtime + 10

    if sys.platform != "win32":
        assert stat.S_IMODE(priv_st.st_mode) == 0o600
        assert stat.S_IMODE(suid_st.st_mode) == 0o755
