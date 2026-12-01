"""Hardened YAML and Markdown front-matter loading with bounded JSON checks.

Lives at the package root (next to ``schemas.py`` and ``md_inspect.py``) so
the client pre-flight inspector, server routes, D/K/W parsers, and eval
dataset loader can all share one implementation without crossing the
client/engine layering boundary.

Two layers of defense against YAML alias / anchor / merge-key expansion
and oversized front-matter payloads:

1. **Parse time** (:func:`safe_load_yaml`, :func:`load_frontmatter`): uses a
   pure-Python :class:`yaml.SafeLoader` subclass (never ``CSafeLoader``,
   which bypasses Python composer hooks) that unconditionally rejects YAML
   aliases (``*a``), anchors (``&a``), and merge keys (``<<:``), and caps
   raw input size, YAML nesting depth, and node count during composition.
   JSON front-matter (``{ ... }``) remains supported via a bounded JSON
   handler so existing indexed pages keep working safely.
2. **JSON response boundary** (:func:`validate_frontmatter_for_json`):
   incrementally bounds container nesting depth, circular references, and
   expanded serialized JSON byte size in O(budget) time and memory without
   ever materializing an oversized JSON string.
"""

from __future__ import annotations

import datetime as _dt
import json
import math
import re
import sys
from collections.abc import Mapping
from typing import Any

import frontmatter
import yaml
from yaml.events import AliasEvent

# Module-level defaults (kept mutable at module scope so tests can lower
# budgets safely via monkeypatch without building multi-megabyte payloads).
DEFAULT_MAX_YAML_DEPTH: int = 16
DEFAULT_MAX_YAML_NODES: int = 10_000
DEFAULT_MAX_YAML_RAW_BYTES: int = 2 * 1024 * 1024
DEFAULT_MAX_FRONTMATTER_RAW_BYTES: int = 256 * 1024
DEFAULT_MAX_FRONTMATTER_DEPTH: int = 16
DEFAULT_MAX_FRONTMATTER_JSON_BYTES: int = 64 * 1024

_YAML_MERGE_TAG = "tag:yaml.org,2002:merge"


class YAMLSecurityError(yaml.YAMLError):
    """Raised when YAML or front-matter input violates safety limits.

    Inherits from :class:`yaml.YAMLError` so existing ``except yaml.YAMLError``
    handlers catch it as invalid YAML, while security-sensitive boundaries
    (``POST /v1/import``, ``GET /v1/base/pages/{path}``) can catch it
    explicitly and fail closed instead of falling back.
    """


class _SafeNoAliasLoader(yaml.SafeLoader):
    """Pure-Python ``SafeLoader`` rejecting aliases, anchors, and merge keys,
    while capping composition depth and total node count."""

    def __init__(
        self,
        stream: str,
        *,
        max_depth: int,
        max_nodes: int | None,
    ) -> None:
        super().__init__(stream)
        self._max_depth = max_depth
        self._max_nodes = max_nodes
        self._depth = 0
        self._node_count = 0

    def compose_node(self, parent: Any, index: Any) -> Any:
        if self.check_event(AliasEvent):  # type: ignore[no-untyped-call]
            event = self.get_event()  # type: ignore[no-untyped-call]
            raise YAMLSecurityError(
                f"YAML aliases are not allowed (*{event.anchor})"
            )
        event = self.peek_event()  # type: ignore[no-untyped-call]
        anchor = getattr(event, "anchor", None)
        if anchor is not None:
            raise YAMLSecurityError(
                f"YAML anchors are not allowed (&{anchor})"
            )
        self._node_count += 1
        if self._max_nodes is not None and self._node_count > self._max_nodes:
            raise YAMLSecurityError(
                f"YAML node count exceeds limit ({self._max_nodes})"
            )
        self._depth += 1
        if self._depth > self._max_depth:
            raise YAMLSecurityError(
                f"YAML nesting depth exceeds limit ({self._max_depth})"
            )
        try:
            return super().compose_node(parent, index)
        finally:
            self._depth -= 1

    def flatten_mapping(self, node: yaml.MappingNode) -> None:
        for key_node, _value_node in node.value:
            if key_node.tag == _YAML_MERGE_TAG:
                raise YAMLSecurityError(
                    "YAML merge keys ('<<') are not allowed"
                )
        super().flatten_mapping(node)


def _check_raw_bytes(text: str, raw_limit: int, label: str) -> None:
    if len(text) > raw_limit or len(text.encode("utf-8")) > raw_limit:
        raise YAMLSecurityError(
            f"{label} exceeds raw size limit ({raw_limit} bytes)"
        )


def safe_load_yaml(
    text: str,
    *,
    max_depth: int | None = None,
    max_nodes: int | None = None,
    max_raw_bytes: int | None = None,
    enforce_size_limits: bool = True,
) -> Any:
    """Parse a single YAML document with aliases, anchors, merge keys, and
    excessive nesting unconditionally rejected at compose time.

    When ``enforce_size_limits=True`` (default), also caps raw input bytes
    and total YAML node count. Callers loading trusted linear-size bulk
    files (e.g. multi-thousand-query benchmark ``queries.yaml``) may pass
    ``enforce_size_limits=False`` while retaining full alias, anchor,
    merge-key, and nesting-depth protection.
    """
    if enforce_size_limits:
        raw_limit = (
            DEFAULT_MAX_YAML_RAW_BYTES
            if max_raw_bytes is None
            else max_raw_bytes
        )
        _check_raw_bytes(text, raw_limit, "YAML document")
        node_limit: int | None = (
            DEFAULT_MAX_YAML_NODES if max_nodes is None else max_nodes
        )
    else:
        if max_raw_bytes is not None:
            _check_raw_bytes(text, max_raw_bytes, "YAML document")
        node_limit = max_nodes
    depth_limit = (
        DEFAULT_MAX_YAML_DEPTH if max_depth is None else max_depth
    )
    loader = _SafeNoAliasLoader(
        text,
        max_depth=depth_limit,
        max_nodes=node_limit,
    )
    try:
        return loader.get_single_data()
    except ValueError as e:
        if "integer string conversion" in str(e) or "int_max_str_digits" in str(e):
            raise YAMLSecurityError(
                f"YAML integer exceeds decimal digit limit: {e}"
            ) from e
        raise
    finally:
        loader.dispose()  # type: ignore[no-untyped-call]


def _int_decimal_len(value: int, *, remaining: int, budget: int) -> int:
    """Return exact decimal string length of ``value``, rejecting oversized
    big-integers (e.g. hex/octal literals exceeding ``int_max_str_digits``)
    with :class:`YAMLSecurityError` before calling ``str``/``repr``."""
    bits = abs(value).bit_length()
    # Tight upper bound: log10(2) < 0.30103; add 1 for leading digit + 1 for '-'.
    max_digits = (bits * 30103) // 100_000 + 2
    int_str_limit = sys.get_int_max_str_digits()
    if int_str_limit > 0 and max_digits > int_str_limit:
        raise YAMLSecurityError(
            f"front-matter integer exceeds decimal digit limit ({int_str_limit})"
        )
    if max_digits > remaining + 2:
        raise YAMLSecurityError(
            f"front-matter serialized JSON size exceeds limit ({budget} bytes)"
        )
    try:
        return len(repr(value))
    except ValueError as e:
        raise YAMLSecurityError(
            f"front-matter integer cannot be serialized safely: {e}"
        ) from e


def _bytes_json_len(
    value: bytes | bytearray, *, remaining: int, budget: int
) -> int:
    """Compute serialized JSON UTF-8 byte length of ``bytes``/``bytearray``.

    Pydantic serializes UTF-8 ``bytes`` as a JSON string (escaping control
    characters such as ``\\x00`` to 6-byte ``\\u0000``). Non-UTF-8 bytes are
    charged the worst-case 6x escape bound so the check fails closed.
    """
    if len(value) + 2 > remaining:
        raise YAMLSecurityError(
            f"front-matter serialized JSON size exceeds limit ({budget} bytes)"
        )
    try:
        decoded = value.decode("utf-8")
    except UnicodeDecodeError:
        return len(value) * 6 + 2
    return len(json.dumps(decoded, ensure_ascii=False).encode("utf-8"))


def _measure_json_bytes(
    value: Any,
    *,
    depth: int,
    max_depth: int,
    budget: int,
    used: int,
    active_ids: set[int],
) -> int:
    """Incrementally compute the serialized JSON UTF-8 byte length of
    ``value``, aborting immediately with :class:`YAMLSecurityError` as soon
    as depth, cycle, or byte budget is exceeded."""
    if value is None:
        used += 4  # null
    elif isinstance(value, bool):
        used += 4 if value else 5  # true / false
    elif isinstance(value, int):
        used += _int_decimal_len(value, remaining=budget - used, budget=budget)
    elif isinstance(value, float):
        # Pydantic/FastAPI JSON encoding serializes non-finite floats as ``null`` (4 bytes).
        used += 4 if not math.isfinite(value) else len(repr(value))
    elif isinstance(value, str):
        # Fast pre-check so a huge string is rejected before json.dumps copies it.
        if len(value) + 2 > budget - used:
            raise YAMLSecurityError(
                f"front-matter serialized JSON size exceeds limit ({budget} bytes)"
            )
        used += len(json.dumps(value, ensure_ascii=False).encode("utf-8"))
    elif isinstance(value, (_dt.datetime, _dt.date)):
        used += len(value.isoformat()) + 2
    elif isinstance(value, (bytes, bytearray)):
        used += _bytes_json_len(value, remaining=budget - used, budget=budget)
    elif isinstance(value, (list, tuple, set, frozenset)):
        obj_id = id(value)
        if obj_id in active_ids:
            raise YAMLSecurityError(
                "front-matter contains a circular reference"
            )
        next_depth = depth + 1
        if next_depth > max_depth:
            raise YAMLSecurityError(
                f"front-matter nesting depth exceeds limit ({max_depth})"
            )
        used += 2  # []
        if used > budget:
            raise YAMLSecurityError(
                f"front-matter serialized JSON size exceeds limit ({budget} bytes)"
            )
        active_ids.add(obj_id)
        try:
            for idx, item in enumerate(value):
                if idx > 0:
                    used += 1  # ,
                    if used > budget:
                        raise YAMLSecurityError(
                            f"front-matter serialized JSON size exceeds limit ({budget} bytes)"
                        )
                used = _measure_json_bytes(
                    item,
                    depth=next_depth,
                    max_depth=max_depth,
                    budget=budget,
                    used=used,
                    active_ids=active_ids,
                )
        finally:
            active_ids.discard(obj_id)
    elif isinstance(value, Mapping):
        obj_id = id(value)
        if obj_id in active_ids:
            raise YAMLSecurityError(
                "front-matter contains a circular reference"
            )
        next_depth = depth + 1
        if next_depth > max_depth:
            raise YAMLSecurityError(
                f"front-matter nesting depth exceeds limit ({max_depth})"
            )
        used += 2  # {}
        if used > budget:
            raise YAMLSecurityError(
                f"front-matter serialized JSON size exceeds limit ({budget} bytes)"
            )
        active_ids.add(obj_id)
        try:
            for idx, (k, v) in enumerate(value.items()):
                if idx > 0:
                    used += 1  # ,
                if isinstance(k, str):
                    key_str = k
                elif isinstance(k, int) and not isinstance(k, bool):
                    _int_decimal_len(k, remaining=budget - used, budget=budget)
                    key_str = str(k)
                else:
                    try:
                        key_str = str(k)
                    except ValueError as e:
                        raise YAMLSecurityError(
                            f"front-matter key cannot be serialized safely: {e}"
                        ) from e
                if len(key_str) + 3 > budget - used:
                    raise YAMLSecurityError(
                        f"front-matter serialized JSON size exceeds limit ({budget} bytes)"
                    )
                used += (
                    len(json.dumps(key_str, ensure_ascii=False).encode("utf-8"))
                    + 1  # :
                )
                if used > budget:
                    raise YAMLSecurityError(
                        f"front-matter serialized JSON size exceeds limit ({budget} bytes)"
                    )
                used = _measure_json_bytes(
                    v,
                    depth=next_depth,
                    max_depth=max_depth,
                    budget=budget,
                    used=used,
                    active_ids=active_ids,
                )
        finally:
            active_ids.discard(obj_id)
    else:
        try:
            used += len(repr(value).encode("utf-8"))
        except ValueError as e:
            raise YAMLSecurityError(
                f"front-matter value cannot be serialized safely: {e}"
            ) from e

    if used > budget:
        raise YAMLSecurityError(
            f"front-matter serialized JSON size exceeds limit ({budget} bytes)"
        )
    return used


def _check_depth_and_cycles(
    value: Any,
    *,
    depth: int,
    max_depth: int,
    active_ids: set[int],
) -> None:
    """Bound container nesting depth and circular references without applying
    the HTTP JSON serialized-byte budget (e.g. for on-disk trash audit)."""
    if isinstance(value, (list, tuple, set, frozenset)):
        obj_id = id(value)
        if obj_id in active_ids:
            raise YAMLSecurityError(
                "front-matter contains a circular reference"
            )
        next_depth = depth + 1
        if next_depth > max_depth:
            raise YAMLSecurityError(
                f"front-matter nesting depth exceeds limit ({max_depth})"
            )
        active_ids.add(obj_id)
        try:
            for item in value:
                _check_depth_and_cycles(
                    item,
                    depth=next_depth,
                    max_depth=max_depth,
                    active_ids=active_ids,
                )
        finally:
            active_ids.discard(obj_id)
    elif isinstance(value, Mapping):
        obj_id = id(value)
        if obj_id in active_ids:
            raise YAMLSecurityError(
                "front-matter contains a circular reference"
            )
        next_depth = depth + 1
        if next_depth > max_depth:
            raise YAMLSecurityError(
                f"front-matter nesting depth exceeds limit ({max_depth})"
            )
        active_ids.add(obj_id)
        try:
            for v in value.values():
                _check_depth_and_cycles(
                    v,
                    depth=next_depth,
                    max_depth=max_depth,
                    active_ids=active_ids,
                )
        finally:
            active_ids.discard(obj_id)


def validate_frontmatter_for_json(
    data: Mapping[str, Any],
    *,
    max_depth: int | None = None,
    max_bytes: int | None = None,
) -> dict[str, Any]:
    """Validate that a parsed front-matter mapping fits within safe JSON
    nesting depth and serialized byte limits, failing closed with
    :class:`YAMLSecurityError` before JSON encoding runs."""
    depth_limit = (
        DEFAULT_MAX_FRONTMATTER_DEPTH if max_depth is None else max_depth
    )
    byte_limit = (
        DEFAULT_MAX_FRONTMATTER_JSON_BYTES if max_bytes is None else max_bytes
    )
    _measure_json_bytes(
        data,
        depth=0,
        max_depth=depth_limit,
        budget=byte_limit,
        used=0,
        active_ids=set(),
    )
    return dict(data)


class _SafeYAMLHandler(frontmatter.YAMLHandler):  # type: ignore[misc]
    """``python-frontmatter`` YAML handler backed by :func:`safe_load_yaml`."""

    def __init__(
        self,
        *,
        max_depth: int | None = None,
        max_nodes: int | None = None,
        max_raw_bytes: int | None = None,
    ) -> None:
        super().__init__()
        self._max_depth = max_depth
        self._max_nodes = max_nodes
        self._max_raw_bytes = max_raw_bytes

    def load(self, fm: str, **kwargs: object) -> Any:
        del kwargs
        raw_limit = (
            DEFAULT_MAX_FRONTMATTER_RAW_BYTES
            if self._max_raw_bytes is None
            else self._max_raw_bytes
        )
        _check_raw_bytes(fm, raw_limit, "YAML front-matter")
        return safe_load_yaml(
            fm,
            max_depth=self._max_depth,
            max_nodes=self._max_nodes,
            max_raw_bytes=raw_limit,
        )


class _SafeJSONHandler(frontmatter.JSONHandler):  # type: ignore[misc]
    """Bounded ``python-frontmatter`` JSON handler preserving JSON
    front-matter compatibility (including CRLF files) while capping raw size
    and recursion depth."""

    # Allow optional trailing CR so raw-byte callers reading CRLF files
    # detect JSON front-matter identically to text-mode callers.
    FM_BOUNDARY = re.compile(r"^(?:{|})\r?$", re.MULTILINE)

    def __init__(self, *, max_raw_bytes: int | None = None) -> None:
        super().__init__()
        self._max_raw_bytes = max_raw_bytes

    def load(self, fm: str, **kwargs: object) -> Any:
        del kwargs
        raw_limit = (
            DEFAULT_MAX_FRONTMATTER_RAW_BYTES
            if self._max_raw_bytes is None
            else self._max_raw_bytes
        )
        _check_raw_bytes(fm, raw_limit, "JSON front-matter")
        try:
            return json.loads(fm)
        except RecursionError as e:
            raise YAMLSecurityError(
                "JSON front-matter nesting depth exceeds limit"
            ) from e
        except ValueError as e:
            if "integer string conversion" in str(e) or "int_max_str_digits" in str(e):
                raise YAMLSecurityError(
                    f"JSON integer exceeds decimal digit limit: {e}"
                ) from e
            raise


def load_frontmatter(
    text: str,
    *,
    max_depth: int | None = None,
    max_nodes: int | None = None,
    max_raw_bytes: int | None = None,
    max_json_bytes: int | None = None,
    enforce_json_budget: bool = True,
) -> frontmatter.Post:
    """Parse Markdown text with optional YAML or JSON front-matter safely.

    Checks opening boundaries (``---`` for YAML, ``{`` for JSON) before
    passing the custom handler to :func:`frontmatter.loads`, so horizontal
    rules inside a front-matter-free body are never mistaken for front-matter
    delimiters. Also enforces depth/cycle checks and (when
    ``enforce_json_budget=True``) the JSON serialization byte budget on the
    resulting metadata dict.
    """
    yaml_handler = _SafeYAMLHandler(
        max_depth=max_depth,
        max_nodes=max_nodes,
        max_raw_bytes=max_raw_bytes,
    )
    json_handler = _SafeJSONHandler(max_raw_bytes=max_raw_bytes)
    stripped = text.strip()
    handler: Any
    if yaml_handler.detect(stripped):
        handler = yaml_handler
    elif json_handler.detect(stripped):
        handler = json_handler
    else:
        return frontmatter.Post(stripped)
    # Use ``frontmatter.parse`` + ``post.metadata.update`` rather than
    # ``frontmatter.loads`` (which unpacks ``**metadata`` into ``Post(...)``
    # and raises ``TypeError`` on ``content``/``handler`` keys before budget
    # validation runs).
    metadata, content = frontmatter.parse(text, handler=handler)
    if metadata:
        if enforce_json_budget:
            validate_frontmatter_for_json(
                metadata,
                max_depth=max_depth,
                max_bytes=max_json_bytes,
            )
        else:
            depth_limit = (
                DEFAULT_MAX_FRONTMATTER_DEPTH
                if max_depth is None
                else max_depth
            )
            _check_depth_and_cycles(
                metadata,
                depth=0,
                max_depth=depth_limit,
                active_ids=set(),
            )
    post = frontmatter.Post(content, handler)
    post.metadata.update(metadata)
    return post


__all__ = [
    "DEFAULT_MAX_FRONTMATTER_DEPTH",
    "DEFAULT_MAX_FRONTMATTER_JSON_BYTES",
    "DEFAULT_MAX_FRONTMATTER_RAW_BYTES",
    "DEFAULT_MAX_YAML_DEPTH",
    "DEFAULT_MAX_YAML_NODES",
    "DEFAULT_MAX_YAML_RAW_BYTES",
    "YAMLSecurityError",
    "load_frontmatter",
    "safe_load_yaml",
    "validate_frontmatter_for_json",
]
