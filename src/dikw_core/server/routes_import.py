"""Source import endpoint (multipart packages upload + per-package commit).

Wire format (``POST /v1/import``)::

    Content-Type: multipart/form-data
        payload  — tar.gz, every member's path must start with ``sources/``
        manifest — JSON ``{"files": [...], "packages": [...], "total_bytes": N}``

The server unpacks into a per-request staging directory under
``<base>/.dikw/staging/<import_id>/``, validates the manifest schema,
recomputes each file's sha256 and each package's ``package_sha256``,
then commits the well-formed packages straight into ``<base>/sources/``
(per-package via ``os.replace``) and ``rmtree``s the staging directory
before returning. Per-package failures (sha mismatch, commit error)
are reported in ``ImportResponse.rejected``; schema-level failures
(orphan file, missing packages, duplicate md_path) reject the whole
request.
"""

from __future__ import annotations

import asyncio
import contextlib
import gzip
import json
import logging
import os
import shutil
import tarfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, Request
from fastapi.routing import APIRoute
from pydantic import BaseModel, Field
from python_multipart.exceptions import FormParserError
from starlette.datastructures import FormData, UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser
from starlette.requests import ClientDisconnect
from starlette.types import Message, Receive, Scope, Send

from ..md_inspect import find_outside_root_refs, package_sha256, sha256_file
from ..yaml_safe import YAMLSecurityError
from ._time import isoformat_utc_ms
from .errors import ApiError, BadRequest
from .runtime import ServerRuntime, get_runtime

logger = logging.getLogger(__name__)


# ``DIKW_SERVER_MAX_IMPORT_BYTES`` overrides the default at process start.
# 1 GiB is generous for an md+assets bundle but avoids the worst-case
# wedge on a runaway tarball.
_DEFAULT_MAX_IMPORT_BYTES = 1 * 1024 * 1024 * 1024
# Maximum idle seconds waiting for the next ASGI ``http.request`` chunk and
# maximum total seconds receiving the body during ``POST /v1/import`` so a
# stalled or trickle-slow upload cannot pin a shared inflight slot indefinitely.
_IMPORT_RECEIVE_IDLE_TIMEOUT_S = 30.0
_IMPORT_RECEIVE_TOTAL_TIMEOUT_S = 300.0
_EXTRACT_CHUNK_BYTES = 64 * 1024
# Maximum bytes a single tar extended header (PAX / GNU longname / longlink)
# may declare before ``tarfile`` reads it into memory.
_MAX_TAR_EXTENDED_HEADER_BYTES = 64 * 1024
# Maximum consecutive chained PAX / GNU extended headers before a real member.
# Stops crafted 0-byte XHDTYPE chains from tripping ``RecursionError`` in
# ``tarfile._proc_pax`` / ``_proc_gnulong``.
_MAX_TAR_EXTENDED_HEADER_DEPTH = 16
# Maximum number of tar members accepted in a single import archive.
_MAX_TAR_MEMBERS = 100_000
# Independent budget for tar framing overhead (512-byte headers, PAX headers,
# block padding, EOF trailer). Enforced separately from ``max_bytes`` so
# headers/empty members cannot consume unused file-content quota, while
# batches of many small files still work under a tight file quota.
_MAX_TAR_FRAMING_BYTES = 64 * 1024 * 1024
_ALLOWED_TOP_DIRS = ("sources",)

STAGING_DIRNAME = ".dikw/staging"


# ---- request / response models ------------------------------------------


class ManifestEntry(BaseModel):
    path: str
    size: int = Field(ge=0)
    sha256: str  # lowercase hex


class PackageEntry(BaseModel):
    id: int = Field(ge=0)
    md_path: str
    asset_paths: list[str] = Field(default_factory=list)
    package_sha256: str


class Manifest(BaseModel):
    files: list[ManifestEntry]
    packages: list[PackageEntry]
    total_bytes: int = Field(ge=0)


class RejectedPackage(BaseModel):
    id: int
    code: str
    detail: dict[str, Any] | None = None


class ImportResponse(BaseModel):
    import_id: str
    files_count: int
    bytes: int
    applied_at: str  # ISO8601 UTC
    committed: list[int]
    rejected: list[RejectedPackage]


# ---- router -------------------------------------------------------------


def _import_too_large_error(
    max_bytes: int, *, content_length: int | None = None
) -> ApiError:
    msg = f"import payload exceeds {max_bytes} bytes"
    if content_length is not None:
        msg = f"{msg} (content-length={content_length})"
    return ApiError(
        msg,
        code="import_too_large",
        detail={"max_bytes": max_bytes},
        status_code=413,
    )


def _parse_content_length(raw: str | None) -> int | None:
    if raw is None:
        return None
    try:
        value = int(raw.strip())
    except ValueError:
        return None
    return value if value >= 0 else None


_IMPORT_OPENAPI_EXTRA: dict[str, Any] = {
    "requestBody": {
        "required": True,
        "content": {
            "multipart/form-data": {
                "schema": {
                    "type": "object",
                    "required": ["payload", "manifest"],
                    "properties": {
                        "payload": {
                            "type": "string",
                            "format": "binary",
                            "description": "tar.gz of sources/",
                        },
                        "manifest": {
                            "type": "string",
                            "description": "JSON Manifest body.",
                        },
                    },
                }
            }
        },
    }
}


def _close_spool_files(files: list[Any]) -> None:
    for fh in files:
        with contextlib.suppress(Exception):
            fh.close()


class _StrictMultiPartParser(MultiPartParser):
    """``MultiPartParser`` that records whether the closing boundary was seen."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.ended = False

    def on_end(self) -> None:
        self.ended = True


class _ImportRoute(APIRoute):
    """Bound ASGI ``http.request`` bytes and receive time on ``POST /v1/import``."""

    async def handle(self, scope: Scope, receive: Receive, send: Send) -> None:
        max_bytes = _resolve_max_bytes()
        received = 0
        body_done = False
        deadline = time.monotonic() + _IMPORT_RECEIVE_TOTAL_TIMEOUT_S

        async def bounded_receive() -> Message:
            nonlocal received, body_done
            if body_done:
                return await receive()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ApiError(
                    "import upload exceeded total receive time limit",
                    code="import_timeout",
                    status_code=408,
                )
            try:
                async with asyncio.timeout(
                    min(_IMPORT_RECEIVE_IDLE_TIMEOUT_S, remaining)
                ):
                    message = await receive()
            except TimeoutError:
                raise ApiError(
                    "import upload timed out waiting for request body",
                    code="import_timeout",
                    status_code=408,
                ) from None
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > max_bytes:
                    raise _import_too_large_error(max_bytes)
                if not message.get("more_body", False):
                    body_done = True
            return message

        async def close_on_early_reject(message: Message) -> None:
            # When rejecting before the request body has been fully drained,
            # send ``Connection: close`` so HTTP/1.1 servers (e.g. uvicorn's
            # httptools backend) close the socket instead of keeping an unread
            # body connection alive.
            if (
                not body_done
                and message["type"] == "http.response.start"
                and message.get("status", 200) >= 400
            ):
                headers = list(message.get("headers", []))
                if not any(k.lower() == b"connection" for k, _ in headers):
                    headers.append((b"connection", b"close"))
                message = {**message, "headers": headers}
            await send(message)

        await super().handle(scope, bounded_receive, close_on_early_reject)


async def _parse_import_form(request: Request) -> FormData:
    content_type = (
        request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    )
    if content_type != "multipart/form-data":
        raise BadRequest(
            "import requires multipart/form-data",
            code="invalid_content_type",
        )
    parser = _StrictMultiPartParser(request.headers, request.stream())
    try:
        form = await parser.parse()
    except (MultiPartException, FormParserError, UnicodeError, LookupError) as exc:
        # ``python_multipart`` raises ``FormParserError`` / ``MultipartParseError``
        # and declared charsets can raise ``UnicodeError`` / ``LookupError``,
        # none of which Starlette's ``MultiPartParser.parse`` catches or cleans
        # up. Close any already-opened spool files before surfacing a 400 error.
        _close_spool_files(parser._files_to_close_on_error)
        message = exc.message if isinstance(exc, MultiPartException) else str(exc)
        raise BadRequest(message, code="invalid_multipart") from exc
    except ClientDisconnect as exc:
        _close_spool_files(parser._files_to_close_on_error)
        raise BadRequest(
            "client disconnected while uploading import payload",
            code="client_disconnected",
        ) from exc
    except BaseException:
        # Starlette's ``MultiPartParser.parse`` only closes in-progress spool
        # files on ``(MultiPartException, OSError)``. Close them here too so an
        # ASGI receive abort (413 ``ApiError`` / 408 timeout) or cancellation
        # immediately releases any partially spooled temp files.
        _close_spool_files(parser._files_to_close_on_error)
        raise
    if not parser.ended:
        # Reject truncated multipart uploads that reached EOF without the
        # closing ``--boundary--`` delimiter, closing any opened spool files.
        _close_spool_files(parser._files_to_close_on_error)
        raise BadRequest(
            "multipart request body was truncated before closing boundary",
            code="invalid_multipart",
        )
    return form


def make_router(*, auth_dep: Any) -> APIRouter:
    router = APIRouter(
        prefix="/v1",
        dependencies=[Depends(auth_dep)],
        route_class=_ImportRoute,
    )

    @router.post(
        "/import",
        response_model=ImportResponse,
        openapi_extra=_IMPORT_OPENAPI_EXTRA,
    )
    async def import_sources(request: Request) -> ImportResponse:
        rt: ServerRuntime = get_runtime(request.app)
        max_bytes = _resolve_max_bytes()

        # Share TaskManager's in-flight admission budget before reading any
        # body bytes so parallel imports cannot amplify multipart spooling.
        async with rt.manager.inflight_slot(op="import"):
            # Cheap Content-Length pre-check before touching the body stream;
            # ``_ImportRoute``'s ASGI ``bounded_receive`` enforces the same
            # ``max_bytes`` cap on the wire for chunked or lying requests, and
            # ``_save_payload`` / ``_extract_safely`` enforce payload and
            # uncompressed quotas downstream.
            cl = _parse_content_length(request.headers.get("content-length"))
            if cl is not None and cl > max_bytes:
                raise _import_too_large_error(max_bytes, content_length=cl)

            form = await _parse_import_form(request)
            try:
                payload = form.get("payload")
                if not isinstance(payload, UploadFile):
                    raise BadRequest(
                        "missing or invalid 'payload' file part",
                        code="payload_missing",
                    )
                manifest = form.get("manifest")
                if not isinstance(manifest, str):
                    raise BadRequest(
                        "missing or invalid 'manifest' form field",
                        code="manifest_missing",
                    )

                manifest_obj = _parse_manifest(manifest)

                import_id = uuid.uuid4().hex[:12]
                staging_root = rt.root / STAGING_DIRNAME / import_id
                staging_root.parent.mkdir(parents=True, exist_ok=True)
                staging_root.mkdir(parents=True, exist_ok=False)

                try:
                    tarball_path = staging_root / "_payload.tar.gz"
                    written = await _save_payload(payload, tarball_path, max_bytes)
                    _extract_safely(tarball_path, staging_root, max_bytes=max_bytes)
                    os.unlink(tarball_path)
                    file_rejects = _verify_manifest(staging_root, manifest_obj)
                    _verify_markdown_refs(staging_root, manifest_obj)
                    # Mutating ``<base>/sources/`` must serialize with ingest
                    # (which scans that tree) and with other concurrent imports
                    # (which would otherwise race on the same archive paths).
                    # ``ingest_lock`` is the runtime-wide single-writer guard.
                    async with rt.ingest_lock:
                        committed, rejected = _commit_packages(
                            staging_root,
                            manifest_obj,
                            base_root=rt.root,
                            file_rejects=file_rejects,
                        )
                finally:
                    # staging is purely an internal staging area — clean it up
                    # whether the request succeeds or fails so we never leak
                    # disk. Per-package commit errors are already attributed
                    # to ``rejected`` above.
                    shutil.rmtree(staging_root, ignore_errors=True)
            finally:
                await form.close()

        return ImportResponse(
            import_id=import_id,
            files_count=len(manifest_obj.files),
            bytes=written,
            applied_at=isoformat_utc_ms(),
            committed=committed,
            rejected=rejected,
        )

    return router


# ---- helpers ------------------------------------------------------------


def _resolve_max_bytes() -> int:
    raw = os.environ.get("DIKW_SERVER_MAX_IMPORT_BYTES")
    if not raw:
        return _DEFAULT_MAX_IMPORT_BYTES
    try:
        return max(1, int(raw))
    except ValueError:
        return _DEFAULT_MAX_IMPORT_BYTES


def _parse_manifest(raw: str) -> Manifest:
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        raise BadRequest(
            f"manifest is not valid JSON: {e}", code="manifest_malformed"
        ) from e
    if not isinstance(data, dict) or "packages" not in data:
        raise BadRequest(
            "manifest must include a ``packages`` field; the legacy "
            "files-only shape is no longer supported",
            code="manifest_packages_missing",
        )
    try:
        return Manifest.model_validate(data)
    except Exception as e:
        raise BadRequest(
            f"manifest schema mismatch: {e}", code="manifest_invalid"
        ) from e


async def _save_payload(
    payload: UploadFile, dest: Path, max_bytes: int
) -> int:
    total = 0
    chunk_size = 1024 * 1024  # 1 MiB
    with dest.open("wb") as fh:
        while True:
            chunk = await payload.read(chunk_size)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise _import_too_large_error(max_bytes)
            fh.write(chunk)
    return total


class _DecompressedQuotaExceeded(Exception):
    """Raised when the raw decompressed tar stream or header exceeds its cap."""

    def __init__(self, limit_kind: str, limit_bytes: int) -> None:
        super().__init__(f"{limit_kind} exceeded {limit_bytes} bytes")
        self.limit_kind = limit_kind
        self.limit_bytes = limit_bytes


class _UnsupportedTarMember(Exception):
    """Raised before ``tarfile`` parses an unsupported member format (e.g. sparse)."""


class _BoundedTarInfo(tarfile.TarInfo):
    """``TarInfo`` that caps extended headers and rejects sparse maps before parsing."""

    def _check_extended_header_size(self) -> None:
        if self.size < 0 or self.size > _MAX_TAR_EXTENDED_HEADER_BYTES:
            raise _DecompressedQuotaExceeded(
                "tar_extended_header", _MAX_TAR_EXTENDED_HEADER_BYTES
            )

    def _enter_extended_header(self, tf: tarfile.TarFile) -> int:
        self._check_extended_header_size()
        depth = int(getattr(tf, "_dikw_ext_header_depth", 0)) + 1
        if depth > _MAX_TAR_EXTENDED_HEADER_DEPTH:
            raise _UnsupportedTarMember(
                f"tarball exceeds {_MAX_TAR_EXTENDED_HEADER_DEPTH} chained extended headers"
            )
        tf._dikw_ext_header_depth = depth  # type: ignore[attr-defined]
        return depth

    def _proc_pax(self, tarfile: tarfile.TarFile) -> Any:
        depth = self._enter_extended_header(tarfile)
        try:
            return super()._proc_pax(tarfile)  # type: ignore[misc]
        finally:
            tarfile._dikw_ext_header_depth = depth - 1  # type: ignore[attr-defined]

    def _proc_gnulong(self, tarfile: tarfile.TarFile) -> Any:
        depth = self._enter_extended_header(tarfile)
        try:
            return super()._proc_gnulong(tarfile)  # type: ignore[misc]
        finally:
            tarfile._dikw_ext_header_depth = depth - 1  # type: ignore[attr-defined]

    def _proc_sparse(self, tarfile: tarfile.TarFile) -> Any:
        raise _UnsupportedTarMember(
            f"tarball contains unsupported sparse member: {self.name!r}"
        )

    def _proc_gnusparse_00(self, next: tarfile.TarInfo, raw_headers: Any) -> Any:
        raise _UnsupportedTarMember(
            f"tarball contains unsupported sparse member: {next.name!r}"
        )

    def _proc_gnusparse_01(self, next: tarfile.TarInfo, pax_headers: Any) -> Any:
        raise _UnsupportedTarMember(
            f"tarball contains unsupported sparse member: {next.name!r}"
        )

    def _proc_gnusparse_10(
        self, next: tarfile.TarInfo, pax_headers: Any, tarfile: tarfile.TarFile
    ) -> Any:
        raise _UnsupportedTarMember(
            f"tarball contains unsupported sparse member: {next.name!r}"
        )


class _BoundedDecompressedStream:
    """File-like wrapper capping total bytes decompressed from a gzip stream."""

    def __init__(self, raw: gzip.GzipFile, limit: int) -> None:
        self._raw = raw
        self.limit = limit
        self._read = 0

    def read(self, size: int = -1) -> bytes:
        remaining = self.limit - self._read
        if remaining < 0:
            raise _DecompressedQuotaExceeded("tar_stream_overhead", self.limit)
        to_read = remaining + 1 if size < 0 else min(size, remaining + 1)
        data = self._raw.read(to_read)
        self._read += len(data)
        if self._read > self.limit:
            raise _DecompressedQuotaExceeded("tar_stream_overhead", self.limit)
        return data


def _extract_safely(
    tarball: Path,
    target: Path,
    *,
    max_bytes: int = _DEFAULT_MAX_IMPORT_BYTES,
) -> None:
    """Extract a tar.gz while enforcing path containment and uncompressed quota.

    Layers of defence:
      * streaming tar read over a bounded gzip reader (stops PAX-header or
        non-tar gzip bombs before decompressing unbounded data);
      * member safety check (rejects symlinks/hardlinks, non-regular/non-dir
        entries, ``..`` segments, absolute paths, backslashes, paths outside
        ``sources/``, and post-resolve escapes);
      * per-member and cumulative declared ``TarInfo.size`` cap against
        ``max_bytes`` before reading a member's body;
      * streaming chunk-copy with a running extracted-byte counter so a lying
        ``TarInfo.size`` cannot write past ``max_bytes``.
    """
    base = target.resolve()
    declared_total = 0
    extracted_total = 0
    member_count = 0

    try:
        with gzip.open(tarball, mode="rb") as gz:
            # Framing budget starts at ``_MAX_TAR_FRAMING_BYTES`` independent of
            # ``max_bytes`` so tar metadata/empty members cannot consume unused
            # file-content quota. It expands by each validated member's size
            # only while that member's body is read.
            bounded = _BoundedDecompressedStream(gz, _MAX_TAR_FRAMING_BYTES)
            with tarfile.open(
                fileobj=bounded,
                mode="r|",
                tarinfo=_BoundedTarInfo,
            ) as tf:  # type: ignore[call-overload]
                for member in tf:
                    member_count += 1
                    if member_count > _MAX_TAR_MEMBERS:
                        raise BadRequest(
                            f"import archive exceeds {_MAX_TAR_MEMBERS} members",
                            code="import_too_large",
                            detail={
                                "max_bytes": max_bytes,
                                "limit": "tar_member_count",
                                "max_members": _MAX_TAR_MEMBERS,
                            },
                        )
                    dest = _check_member(member, base)
                    try:
                        filtered = tarfile.data_filter(member, str(base))
                    except (
                        tarfile.FilterError,
                        FileExistsError,
                        NotADirectoryError,
                    ) as e:
                        raise BadRequest(
                            f"tarball member rejected by data filter: {e}",
                            code="tar_invalid",
                        ) from e
                    if member.isdir():
                        if member.size != 0:
                            raise BadRequest(
                                f"tarball directory has non-zero size: {member.name!r}",
                                code="tar_invalid",
                            )
                        if dest.exists() and not dest.is_dir():
                            raise BadRequest(
                                f"tarball directory conflicts with file: {member.name!r}",
                                code="tar_invalid",
                            )
                        try:
                            dest.mkdir(parents=True, exist_ok=True)
                        except (FileExistsError, NotADirectoryError) as e:
                            raise BadRequest(
                                f"tarball directory conflicts with file: {member.name!r}",
                                code="tar_invalid",
                            ) from e
                        tf.members.clear()
                        continue

                    if member.size < 0:
                        raise BadRequest(
                            f"tarball member has negative size: {member.name!r}",
                            code="tar_invalid",
                        )
                    if (
                        member.size > max_bytes
                        or declared_total + member.size > max_bytes
                    ):
                        raise BadRequest(
                            f"import uncompressed size exceeds {max_bytes} bytes",
                            code="import_too_large",
                            detail={"max_bytes": max_bytes},
                        )
                    declared_total += member.size
                    bounded.limit = (
                        extracted_total + member.size + _MAX_TAR_FRAMING_BYTES
                    )

                    src = tf.extractfile(member)
                    if src is None:
                        raise BadRequest(
                            f"tarball member is not readable: {member.name!r}",
                            code="tar_invalid",
                        )
                    try:
                        dest.parent.mkdir(parents=True, exist_ok=True)
                    except (FileExistsError, NotADirectoryError) as e:
                        raise BadRequest(
                            f"tarball path conflicts with existing file: {member.name!r}",
                            code="tar_invalid",
                        ) from e
                    if dest.is_symlink() or dest.is_dir():
                        raise BadRequest(
                            f"tarball path conflicts with existing entry: {member.name!r}",
                            code="tar_invalid",
                        )
                    flags = (
                        os.O_WRONLY
                        | os.O_CREAT
                        | os.O_TRUNC
                        | getattr(os, "O_BINARY", 0)
                    )
                    fd = os.open(dest, flags, 0o600)
                    with src, os.fdopen(fd, "wb") as dst:
                        while True:
                            remaining = max_bytes - extracted_total
                            chunk = src.read(
                                min(_EXTRACT_CHUNK_BYTES, remaining + 1)
                            )
                            if not chunk:
                                break
                            extracted_total += len(chunk)
                            if extracted_total > max_bytes:
                                raise BadRequest(
                                    f"import uncompressed size exceeds {max_bytes} bytes",
                                    code="import_too_large",
                                    detail={"max_bytes": max_bytes},
                                )
                            dst.write(chunk)
                    bounded.limit = extracted_total + _MAX_TAR_FRAMING_BYTES
                    if filtered.mode is not None:
                        with contextlib.suppress(OSError):
                            os.chmod(dest, filtered.mode)
                    if filtered.mtime is not None:
                        with contextlib.suppress(OSError):
                            os.utime(dest, (filtered.mtime, filtered.mtime))
                    # Drop processed TarInfo objects so large archives stay O(1)
                    # in worker memory during streaming extraction.
                    tf.members.clear()
    except _UnsupportedTarMember as e:
        raise BadRequest(str(e), code="tar_invalid") from e
    except _DecompressedQuotaExceeded as e:
        raise BadRequest(
            f"import archive {e.limit_kind} exceeds {e.limit_bytes} bytes",
            code="import_too_large",
            detail={
                "max_bytes": max_bytes,
                "limit": e.limit_kind,
                "limit_bytes": e.limit_bytes,
            },
        ) from e


def _check_member(member: tarfile.TarInfo, target: Path) -> Path:
    name = member.name
    if not name:
        raise BadRequest(
            "tarball contains an empty path", code="tar_invalid"
        )
    if member.issym() or member.islnk():
        raise BadRequest(
            f"tarball symlinks/hardlinks are not allowed: {name!r}",
            code="tar_link_forbidden",
        )
    # Reject Windows-style separators so a Windows-built tar can't ship
    # ``..\\..\\etc\\foo`` and slip past POSIX path-resolution.
    if "\\" in name:
        raise BadRequest(
            f"tarball path uses backslashes: {name!r}",
            code="tar_invalid",
        )
    parts = Path(name).parts
    if any(p == ".." for p in parts) or Path(name).is_absolute():
        raise BadRequest(
            f"tarball path escapes root: {name!r}",
            code="tar_path_traversal",
        )
    if not (member.isreg() or member.isdir()) or member.issparse():
        raise BadRequest(
            f"tarball contains unsupported member type: {name!r}",
            code="tar_invalid",
        )
    base = target.resolve()
    if member.isdir():
        resolved = (base / name).resolve()
        try:
            resolved.relative_to(base)
        except ValueError as e:
            raise BadRequest(
                f"tarball path escapes root after resolve: {name!r}",
                code="tar_path_traversal",
            ) from e
        return resolved
    top = parts[0] if parts else ""
    if top not in _ALLOWED_TOP_DIRS:
        raise BadRequest(
            f"tarball file outside sources/: {name!r}",
            code="tar_unexpected_path",
            detail={"allowed": list(_ALLOWED_TOP_DIRS)},
        )
    # Final resolved-path check.
    resolved = (base / name).resolve()
    try:
        resolved.relative_to(base)
    except ValueError as e:
        raise BadRequest(
            f"tarball path escapes root after resolve: {name!r}",
            code="tar_path_traversal",
        ) from e
    return resolved


def _verify_manifest(
    staging_root: Path, manifest: Manifest
) -> dict[str, list[int]]:
    """Schema + sha256 verification.

    Returns a mapping ``{archive_path: [package_id, ...]}`` of files
    whose sha256 didn't match the on-disk content. Callers reject every
    package referencing those files.

    Schema-level errors raise :class:`BadRequest` directly so the
    request fails before any commit attempt.
    """
    declared = {entry.path: entry for entry in manifest.files}

    # On-disk inventory.
    on_disk: dict[str, Path] = {}
    for path in staging_root.rglob("*"):
        if not path.is_file():
            continue
        if path.name == "_payload.tar.gz":
            continue
        rel = path.relative_to(staging_root).as_posix()
        on_disk[rel] = path

    missing = sorted(declared.keys() - on_disk.keys())
    if missing:
        raise BadRequest(
            f"manifest declares files not present in tarball: {missing}",
            code="manifest_missing_files",
            detail={"missing": missing[:10]},
        )
    extra = sorted(on_disk.keys() - declared.keys())
    if extra:
        raise BadRequest(
            f"tarball contains files not in manifest: {extra}",
            code="manifest_extra_files",
            detail={"extra": extra[:10]},
        )

    # Cross-reference: every package's md_path / asset_paths must
    # appear in declared.
    for pkg in manifest.packages:
        unknown = [
            p for p in [pkg.md_path, *pkg.asset_paths] if p not in declared
        ]
        if unknown:
            raise BadRequest(
                f"package {pkg.id} references files not in manifest: {unknown}",
                code="manifest_package_unknown_file",
                detail={"package_id": pkg.id, "unknown": unknown[:10]},
            )

    # Duplicate package id — must run before any per-pkg report keying
    # off id. Without this, two packages can share id=0 and the
    # response's ``committed`` / ``rejected`` lists become impossible
    # for the client to map back to its original packages.
    seen_id: set[int] = set()
    for pkg in manifest.packages:
        if pkg.id in seen_id:
            raise BadRequest(
                f"package id {pkg.id} appears in more than one package",
                code="manifest_duplicate_package_id",
                detail={"package_id": pkg.id},
            )
        seen_id.add(pkg.id)

    # Duplicate md_path.
    seen_md: dict[str, int] = {}
    for pkg in manifest.packages:
        if pkg.md_path in seen_md:
            raise BadRequest(
                f"md_path {pkg.md_path!r} appears in package "
                f"{seen_md[pkg.md_path]} and {pkg.id}",
                code="manifest_duplicate_md_path",
                detail={"md_path": pkg.md_path},
            )
        seen_md[pkg.md_path] = pkg.id

    # Orphan files: every declared file must belong to some package.
    referenced: set[str] = set()
    for pkg in manifest.packages:
        referenced.add(pkg.md_path)
        referenced.update(pkg.asset_paths)
    orphans = sorted(declared.keys() - referenced)
    if orphans:
        raise BadRequest(
            f"manifest contains files not referenced by any package: {orphans}",
            code="manifest_orphan_file",
            detail={"orphans": orphans[:10]},
        )

    # File-level sha verification → returns map of bad files →
    # affected package ids (per-package reject downstream).
    bad_files: dict[str, list[int]] = {}
    for rel, abs_path in on_disk.items():
        entry = declared[rel]
        if abs_path.stat().st_size != entry.size:
            bad_files[rel] = []
            continue
        h = sha256_file(abs_path)
        if h != entry.sha256.lower():
            bad_files[rel] = []
    # Backfill which packages each bad file belongs to.
    for pkg in manifest.packages:
        for f in (pkg.md_path, *pkg.asset_paths):
            if f in bad_files:
                bad_files[f].append(pkg.id)
    return bad_files


def _verify_markdown_refs(staging_root: Path, manifest: Manifest) -> None:
    """Reject staged markdown files containing local image references that
    escape ``sources/`` (absolute paths, ``..`` traversals, or ``.dikw/``).

    Mirrors the client importer's outside-root rejection on the server
    import path so a direct HTTP caller cannot commit markdown pointing at
    host files or internal base metadata into ``<base>/sources/``.
    """
    sources_root = staging_root / "sources"
    md_paths = {pkg.md_path for pkg in manifest.packages}
    for entry in manifest.files:
        if Path(entry.path).suffix.lower() in (".md", ".markdown"):
            md_paths.add(entry.path)
    for rel in sorted(md_paths):
        abs_md = staging_root / rel
        if not abs_md.is_file():
            continue
        try:
            outside = find_outside_root_refs(abs_md, project_root=sources_root)
        except YAMLSecurityError as e:
            raise BadRequest(
                f"markdown file {rel!r} has unsafe YAML front-matter: {e}",
                code="import_frontmatter_unsafe",
                detail={"md_path": rel},
            ) from e
        if outside:
            raise BadRequest(
                f"markdown file {rel!r} contains image references outside "
                f"the sources root: {outside}",
                code="import_asset_outside_root",
                detail={"md_path": rel, "refs": outside[:10]},
            )


def _commit_packages(
    staging_root: Path,
    manifest: Manifest,
    *,
    base_root: Path,
    file_rejects: dict[str, list[int]],
) -> tuple[list[int], list[RejectedPackage]]:
    """Per-package commit.

    For each package not flagged by ``file_rejects`` and whose
    recomputed ``package_sha256`` matches, ``os.replace`` moves the
    md + assets into ``<base_root>/sources/`` preserving the staging
    layout (``sources/<rel-path>``).

    Returns (committed_ids, rejected_entries).
    """
    # Aggregate file-reject affected packages.
    package_rejected_for_file: dict[int, str] = {}
    for path, pkg_ids in file_rejects.items():
        for pid in pkg_ids:
            package_rejected_for_file[pid] = path

    file_sha: dict[str, str] = {e.path: e.sha256.lower() for e in manifest.files}

    committed: list[int] = []
    rejected: list[RejectedPackage] = []
    # Files (esp. assets) shared across packages get moved once: the
    # first package to commit takes the file out of staging, subsequent
    # packages just skip it. That's safe because the second package
    # references the *same* archive path which is now already in the
    # knowledge tree.
    already_moved: set[str] = set()
    for pkg in manifest.packages:
        if pkg.id in package_rejected_for_file:
            rejected.append(
                RejectedPackage(
                    id=pkg.id,
                    code="manifest_sha256_mismatch",
                    detail={"file": package_rejected_for_file[pkg.id]},
                )
            )
            continue

        # Recompute package_sha256 from declared file shas.
        md_sha = file_sha[pkg.md_path]
        asset_shas = [file_sha[ap] for ap in pkg.asset_paths]
        recomputed = package_sha256(md_sha, asset_shas)
        if recomputed != pkg.package_sha256.lower():
            rejected.append(
                RejectedPackage(
                    id=pkg.id,
                    code="manifest_package_sha256_mismatch",
                    detail={
                        "expected": recomputed,
                        "declared": pkg.package_sha256,
                    },
                )
            )
            continue

        # Move files into the knowledge tree. ``os.replace`` is atomic
        # per-file but the package as a whole isn't — a mid-package
        # failure would leave a half-applied package on disk and let
        # ingest see a md without its assets. We honour the per-
        # package contract two ways:
        #   * net-new files get unlinked on failure (see _rollback);
        #   * pre-existing files get backed up before overwrite, so
        #     a failure can restore the original byte-identical copy.
        moved: list[_MovedFile] = []
        try:
            for archive_path in (pkg.md_path, *pkg.asset_paths):
                if archive_path in already_moved:
                    continue
                moved.append(
                    _commit_one_file(staging_root, archive_path, base_root)
                )
                already_moved.add(archive_path)
        except OSError as e:
            _rollback_moved_files(moved, already_moved)
            rejected.append(
                RejectedPackage(
                    id=pkg.id,
                    code="package_commit_failed",
                    detail={"error": str(e)},
                )
            )
            continue
        # Success — drop backups (kept until now in case a later
        # file in the same package failed and we needed to restore).
        for entry in moved:
            entry.discard_backup()

        committed.append(pkg.id)

    return committed, rejected


@dataclass
class _MovedFile:
    """One file successfully ``os.replace``d into the knowledge tree, plus the
    backup that lets us undo the overwrite if a later file in the same
    package fails."""

    archive_path: str
    dst: Path
    backup: Path | None  # ``None`` if dst didn't exist before the commit

    def discard_backup(self) -> None:
        if self.backup is None:
            return
        with contextlib.suppress(OSError):
            self.backup.unlink()
        self.backup = None

    def restore(self) -> None:
        """Best-effort undo: restore backup over dst, or unlink dst if
        it was net-new."""
        if self.backup is not None:
            with contextlib.suppress(OSError):
                os.replace(self.backup, self.dst)
            self.backup = None
        else:
            with contextlib.suppress(OSError):
                self.dst.unlink()


def _rollback_moved_files(
    moved: list[_MovedFile], already_moved: set[str]
) -> None:
    """Undo a partial per-package commit, in reverse order.

    Pre-existing destinations are restored from their per-file backup;
    net-new destinations are unlinked. Reverse iteration matters when
    a single package targets the same path multiple times (it can't,
    given manifest dedup, but the order is the safe choice anyway)."""
    for entry in reversed(moved):
        entry.restore()
        already_moved.discard(entry.archive_path)


_BACKUP_SUFFIX = ".bak.import"


def _commit_one_file(
    staging_root: Path, archive_path: str, base_root: Path
) -> _MovedFile:
    """Move ``staging_root/<archive_path>`` to ``base_root/<archive_path>``,
    backing up any pre-existing destination so a sibling file's later
    failure can restore the byte-identical original.

    ``os.replace`` is atomic per-file: same-filesystem rename is
    metadata-only, and the staging tree lives under ``<base>/.dikw/``
    so the default layout always satisfies that constraint.
    """
    src = staging_root / archive_path
    dst = base_root / archive_path
    dst.parent.mkdir(parents=True, exist_ok=True)
    backup: Path | None = None
    if dst.exists():
        # Use ``os.replace`` (rename) for the backup, not copy: it's
        # atomic and avoids reading the original bytes. The backup
        # path lives next to dst so it stays on the same filesystem.
        backup = dst.with_name(dst.name + _BACKUP_SUFFIX)
        os.replace(dst, backup)
    try:
        os.replace(src, dst)
    except OSError:
        # Couldn't put the new file in place — restore the backup
        # so dst is still in its pre-commit state, then re-raise
        # so the package-level handler sees the failure.
        if backup is not None:
            with contextlib.suppress(OSError):
                os.replace(backup, dst)
        raise
    return _MovedFile(archive_path=archive_path, dst=dst, backup=backup)


__all__ = [
    "STAGING_DIRNAME",
    "ImportResponse",
    "Manifest",
    "ManifestEntry",
    "PackageEntry",
    "RejectedPackage",
    "make_router",
]
