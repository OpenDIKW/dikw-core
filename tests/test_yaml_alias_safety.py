"""Safe regression tests for YAML alias/anchor/merge-key rejection and
bounded front-matter serialization across import preflight, ingest,
page read, trash, and eval dataset loading.

Every fixture here is intentionally tiny (a few dozen bytes) and uses
lowered budgets via monkeypatching where size/depth limits are tested —
never multi-megabyte expansions or YAML bombs.
"""

from __future__ import annotations

import base64
import datetime as dt
import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from dikw_core import api as api_module
from dikw_core import yaml_safe
from dikw_core.domains.data.backends.markdown import parse_text
from dikw_core.domains.knowledge.lint_fix import (
    FixOperation,
    FixProposal,
    FixProposalReport,
    _preflight_proposal,
    file_sha256,
    run_lint_apply,
)
from dikw_core.domains.knowledge.page import (
    build_page,
    write_page,
)
from dikw_core.domains.knowledge.page import (
    read_page as read_knowledge_page,
)
from dikw_core.domains.knowledge.synthesize import (
    SynthesisError,
    _parse_one_page_block,
)
from dikw_core.domains.trash import move_to_trash
from dikw_core.eval.dataset import DatasetError, load_dataset
from dikw_core.md_inspect import find_outside_root_refs, inspect_markdown
from dikw_core.progress import NoopReporter
from dikw_core.schemas import Layer, PageReadResult
from dikw_core.yaml_safe import (
    YAMLSecurityError,
    _check_depth_and_cycles,
    load_frontmatter,
    safe_load_yaml,
    validate_frontmatter_for_json,
)

from .fakes import FakeEmbeddings, FakeLLM, init_test_base

# Tiny harmless YAML payloads — small enough to be completely safe even if
# parsed by an unhardened loader, while exercising alias/anchor/merge rejection.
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


# ---- 1. yaml_safe unit tests --------------------------------------------


def test_safe_load_yaml_rejects_alias_anchor_and_merge() -> None:
    with pytest.raises(YAMLSecurityError, match=r"anchor|alias"):
        safe_load_yaml("a: &a [x, y]\nb: [*a, *a]\n")

    with pytest.raises(YAMLSecurityError, match=r"anchor"):
        safe_load_yaml("a: &a hello\n")

    with pytest.raises(YAMLSecurityError, match=r"merge"):
        safe_load_yaml("a:\n  <<: {x: 1}\n")


def test_safe_load_yaml_allows_literal_quoted_chars_and_normal_yaml() -> None:
    parsed = safe_load_yaml(
        'title: "a & b * c"\n"<<": "literal-key"\ntags: [one, two]\n'
    )
    assert parsed == {
        "title": "a & b * c",
        "<<": "literal-key",
        "tags": ["one", "two"],
    }


def test_safe_load_yaml_enforces_lowered_depth_and_node_budgets() -> None:
    nested = "a:\n  b:\n    c:\n      d: 1\n"
    assert safe_load_yaml(nested, max_depth=8)["a"]["b"]["c"]["d"] == 1
    with pytest.raises(YAMLSecurityError, match=r"depth"):
        safe_load_yaml(nested, max_depth=3)

    flat = "\n".join(f"k{i}: {i}" for i in range(6)) + "\n"
    with pytest.raises(YAMLSecurityError, match=r"node"):
        safe_load_yaml(flat, max_nodes=5)


def test_load_frontmatter_preserves_body_with_horizontal_rules() -> None:
    raw = "# Heading\n\nParagraph 1.\n\n---\n\nParagraph 2.\n\n---\n\nParagraph 3."
    post = load_frontmatter(raw)
    assert post.metadata == {}
    assert post.content == raw


def test_load_frontmatter_enforces_raw_size_budget() -> None:
    raw = f"---\ntitle: {'a' * 80}\n---\n\nBody.\n"
    with pytest.raises(YAMLSecurityError, match=r"raw size"):
        load_frontmatter(raw, max_raw_bytes=40)


def test_load_frontmatter_rejects_crlf_alias_hex_bigint_and_binary_nul_expansion() -> None:
    # CRLF front-matter with alias
    crlf_alias = "---\r\na: &a [1, 2]\r\nb: [*a, *a]\r\n---\r\nBody\r\n"
    with pytest.raises(YAMLSecurityError, match=r"anchor|alias"):
        load_frontmatter(crlf_alias)

    # Hex big-integer exceeding Python int_max_str_digits fails closed as YAMLSecurityError
    hex_bigint = "---\nn: 0x" + "f" * 4000 + "\n---\nBody\n"
    with pytest.raises(YAMLSecurityError, match=r"integer|limit"):
        load_frontmatter(hex_bigint)

    # Decimal big-integer exceeding Python int_max_str_digits also fails closed as YAMLSecurityError
    dec_bigint = "---\nn: " + "9" * 4500 + "\n---\nBody\n"
    with pytest.raises(YAMLSecurityError, match=r"integer|limit"):
        load_frontmatter(dec_bigint)

    # Top-level ``content``/``handler`` keys validate budget instead of raising TypeError in Post(**meta)
    post_kw = f"---\ncontent: {'x' * 100}\nhandler: custom\n---\nBody\n"
    with pytest.raises(YAMLSecurityError, match=r"size|bytes"):
        load_frontmatter(post_kw, max_json_bytes=64)

    # Non-finite float counts as 4-byte JSON ``null`` ({"x":null} == 10 bytes, not 9)
    with pytest.raises(YAMLSecurityError, match=r"size|bytes"):
        validate_frontmatter_for_json({"x": float("nan")}, max_bytes=9)
    assert validate_frontmatter_for_json({"x": float("nan")}, max_bytes=10)

    # !!binary NUL bytes expand 6x when JSON-escaped (\u0000); must be counted accurately
    b64 = base64.b64encode(b"\x00" * 50).decode()
    with pytest.raises(YAMLSecurityError, match=r"size|bytes"):
        load_frontmatter(f"---\nb: !!binary {b64}\n---\nBody\n", max_json_bytes=100)


def test_load_frontmatter_preserves_bounded_json_frontmatter() -> None:
    json_fm = '{\n"title": "JSON Page",\n"tags": ["a", "b"]\n}\n\nBody text.\n'
    post = load_frontmatter(json_fm)
    assert post.metadata == {"title": "JSON Page", "tags": ["a", "b"]}
    assert post.content == "Body text."

    # CRLF JSON front-matter is detected identically to LF.
    crlf_json_fm = '{\r\n"title": "CRLF JSON"\r\n}\r\n\r\nBody CRLF.\r\n'
    post_crlf = load_frontmatter(crlf_json_fm)
    assert post_crlf.metadata == {"title": "CRLF JSON"}
    assert post_crlf.content == "Body CRLF."

    # Oversized JSON front-matter fails closed under lowered budget.
    big_json_fm = f'{{\n"note": "{"x" * 120}"\n}}\n\nBody.\n'
    with pytest.raises(YAMLSecurityError, match=r"size|bytes"):
        load_frontmatter(big_json_fm, max_json_bytes=64)

    # Over-deep JSON front-matter fails closed under lowered depth budget.
    deep_json_fm = '{\n"a": {"b": {"c": {"d": 1}}}\n}\n\nBody.\n'
    with pytest.raises(YAMLSecurityError, match=r"depth"):
        load_frontmatter(deep_json_fm, max_depth=3)


def test_validate_frontmatter_for_json_rejects_oversized_deep_and_cyclic() -> None:
    # Small shared-reference DAG expands beyond lowered 32-byte budget.
    leaf = ["abcd", "efgh"]
    aliased_dict: dict[str, Any] = {"x": [leaf, leaf, leaf, leaf]}
    with pytest.raises(YAMLSecurityError, match=r"size|bytes"):
        validate_frontmatter_for_json(aliased_dict, max_bytes=32)

    # Depth exceeded under lowered budget.
    deep: dict[str, Any] = {"a": {"b": {"c": {"d": 1}}}}
    with pytest.raises(YAMLSecurityError, match=r"depth"):
        validate_frontmatter_for_json(deep, max_depth=3)

    # Circular reference fails closed without RecursionError.
    cyclic: dict[str, Any] = {}
    cyclic["self"] = cyclic
    with pytest.raises(YAMLSecurityError, match=r"circular"):
        validate_frontmatter_for_json(cyclic)

    # Circular list fails closed too.
    cyclic_list: list[Any] = []
    cyclic_list.append(cyclic_list)
    with pytest.raises(YAMLSecurityError, match=r"circular"):
        validate_frontmatter_for_json({"loop": cyclic_list})

    # Normal rich types (dates, bools, None, floats, sets, bytes) validate within budget.
    rich: dict[str, Any] = {
        "title": "ok",
        "flag": True,
        "empty": None,
        "score": 1.5,
        "created": dt.date(2026, 1, 1),
        "updated": dt.datetime(2026, 1, 1, 12, 0, tzinfo=dt.UTC),
        "raw": b"hi",
        "tags": {"a", "b"},
    }
    assert validate_frontmatter_for_json(rich, max_bytes=512) == rich


def test_page_read_result_rejects_oversized_frontmatter_under_lowered_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(yaml_safe, "DEFAULT_MAX_FRONTMATTER_JSON_BYTES", 40)
    with pytest.raises(ValidationError, match=r"front-matter|size|bytes"):
        PageReadResult(
            doc_id="doc-1",
            path="sources/a.md",
            layer=Layer.SOURCE,
            title="A",
            body="hello",
            frontmatter={"note": "x" * 80},
        )


# ---- 2. Import preflight (md_inspect) -----------------------------------


@pytest.mark.parametrize(
    "payload", [_ALIAS_MD, _ANCHOR_ONLY_MD, _MERGE_KEY_MD]
)
def test_inspect_markdown_rejects_yaml_aliases_anchors_and_merge_keys(
    tmp_path: Path, payload: str
) -> None:
    md = tmp_path / "note.md"
    md.write_text(payload, encoding="utf-8")
    res = inspect_markdown(md, project_root=tmp_path)
    assert not res.ok
    assert any(issue.kind == "frontmatter_error" for issue in res.issues)


def test_inspect_markdown_rejects_oversized_frontmatter_with_lowered_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(yaml_safe, "DEFAULT_MAX_FRONTMATTER_JSON_BYTES", 64)
    md = tmp_path / "big_fm.md"
    md.write_text(
        f"---\ntitle: ok\nnote: {'x' * 120}\n---\n\n# Big FM\n\nBody.\n",
        encoding="utf-8",
    )
    res = inspect_markdown(md, project_root=tmp_path)
    assert not res.ok
    assert any(issue.kind == "frontmatter_error" for issue in res.issues)


def test_find_outside_root_refs_propagates_yaml_security_error(
    tmp_path: Path,
) -> None:
    md = tmp_path / "alias.md"
    md.write_text(_ALIAS_MD, encoding="utf-8")
    with pytest.raises(YAMLSecurityError):
        find_outside_root_refs(md, project_root=tmp_path)


# ---- 3. Markdown backend, Ingest, and Trash -----------------------------


@pytest.mark.parametrize(
    "payload", [_ALIAS_MD, _ANCHOR_ONLY_MD, _MERGE_KEY_MD]
)
def test_markdown_parse_text_rejects_unsafe_yaml(payload: str) -> None:
    with pytest.raises(YAMLSecurityError):
        parse_text(path="sources/bad.md", text=payload, mtime=1.0)


@pytest.mark.asyncio
async def test_ingest_records_parse_error_and_skips_aliased_markdown(
    tmp_path: Path,
) -> None:
    init_test_base(tmp_path)
    src = tmp_path / "sources" / "bad.md"
    src.parent.mkdir(parents=True, exist_ok=True)
    src.write_text(_ALIAS_MD, encoding="utf-8")

    report = await api_module.ingest(tmp_path, embedder=FakeEmbeddings())
    assert report.added == 0
    assert any(
        err.path == "sources/bad.md" and err.kind == "parse_error"
        for err in report.errors
    )
    pages = await api_module.list_pages(tmp_path)
    assert all(p.path != "sources/bad.md" for p in pages)


def test_move_to_trash_preserves_aliased_file_verbatim_without_expanding(
    tmp_path: Path,
) -> None:
    src = tmp_path / "sources" / "aliased.md"
    src.parent.mkdir(parents=True, exist_ok=True)
    src.write_text(_ALIAS_MD, encoding="utf-8")

    dest = move_to_trash(
        base_root=tmp_path,
        src_abs=src,
        rel_path="sources/aliased.md",
        reason="delete",
    )
    assert dest.read_text(encoding="utf-8") == _ALIAS_MD
    assert not src.exists()


def test_move_to_trash_keeps_audit_marker_when_valid_fm_exceeds_http_json_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Valid alias-free YAML exceeding the HTTP JSON byte cap still receives
    the ``trashed:`` audit block on soft-delete."""
    monkeypatch.setattr(yaml_safe, "DEFAULT_MAX_FRONTMATTER_JSON_BYTES", 32)
    src = tmp_path / "sources" / "large-valid.md"
    src.parent.mkdir(parents=True, exist_ok=True)
    src.write_text(
        f"---\ntitle: Valid\nnote: {'x' * 80}\n---\n\nBody.\n",
        encoding="utf-8",
    )

    dest = move_to_trash(
        base_root=tmp_path,
        src_abs=src,
        rel_path="sources/large-valid.md",
        reason="delete",
    )
    post = load_frontmatter(
        dest.read_text(encoding="utf-8"), enforce_json_budget=False
    )
    assert post.metadata["trashed"]["reason"] == "delete"
    assert "at" in post.metadata["trashed"]


@pytest.mark.asyncio
async def test_write_wisdom_page_rejects_over_budget_extras_without_clobbering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Updating an existing wisdom page with over-budget ``extras`` must fail
    BEFORE touching disk or deactivating the existing indexed document."""
    init_test_base(tmp_path)
    first = await api_module.write_wisdom_page(
        tmp_path,
        author="alice",
        slug="original-principle",
        title="Original Principle",
        body="# Original Principle\n\nKeep it simple.\n",
        no_embed=True,
    )
    disk_path = tmp_path / first.path
    original_bytes = disk_path.read_bytes()

    monkeypatch.setattr(yaml_safe, "DEFAULT_MAX_FRONTMATTER_JSON_BYTES", 64)
    with pytest.raises(YAMLSecurityError, match=r"size|bytes"):
        await api_module.write_wisdom_page(
            tmp_path,
            author="alice",
            slug="original-principle",
            title="Original Principle",
            body="# Original Principle\n\nAttempted overwrite.\n",
            extras={"blob": "x" * 120},
            no_embed=True,
        )

    assert disk_path.read_bytes() == original_bytes
    pages = await api_module.list_pages(tmp_path, layer=Layer.WISDOM, active=True)
    assert any(p.path == first.path and p.active for p in pages)


def test_knowledge_layer_loaders_reject_yaml_aliases(tmp_path: Path) -> None:
    """K-layer synth parser and page reader also reject YAML aliases/merge keys."""
    with pytest.raises(SynthesisError, match=r"invalid YAML"):
        _parse_one_page_block(
            'category="concept" slug="alias-test"',
            "---\na: &a [x, y]\nb: [*a, *a]\n---\n# Alias Test\n\nBody.\n",
            source_path="sources/s.md",
            allowed_categories=("concept",),
            fallback="concept",
        )

    k_file = tmp_path / "knowledge" / "concept" / "alias.md"
    k_file.parent.mkdir(parents=True, exist_ok=True)
    k_file.write_text(_ALIAS_MD, encoding="utf-8")
    with pytest.raises(YAMLSecurityError):
        read_knowledge_page(tmp_path, "knowledge/concept/alias.md")


def test_lint_preflight_rejects_over_budget_k_page_before_write_or_delete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A multi-op proposal (e.g. orphan merge) whose merged front-matter
    exceeds the JSON budget must fail at preflight before mutating the target
    page or deleting the orphan."""
    target = build_page(
        title="Target",
        body="# Target\n\nOriginal.\n",
        category="concept",
        sources=["sources/a.md"],
    )
    orphan = build_page(
        title="Orphan",
        body="# Orphan\n\nSmall.\n",
        category="concept",
        sources=["sources/b.md"],
    )
    target_abs = write_page(tmp_path, target)
    orphan_abs = write_page(tmp_path, orphan)

    monkeypatch.setattr(yaml_safe, "DEFAULT_MAX_FRONTMATTER_JSON_BYTES", 120)
    proposal = FixProposal(
        proposal_id="p1",
        issue_kind="orphan_page",
        issue_path=orphan.path,
        issue_detail="orphan page",
        rationale="merge",
        source="llm",
        operations=[
            FixOperation(
                kind="update_page",
                path=target.path,
                expected_hash=file_sha256(target_abs),
                new_body="# Target\n\nMerged.\n",
                new_frontmatter={
                    "id": target.id,
                    "category": target.category,
                    "title": target.title,
                    "created": target.created,
                    "updated": target.updated,
                    "sources": [f"sources/s{i}.md" for i in range(20)],
                },
            ),
            FixOperation(
                kind="delete_page",
                path=orphan.path,
                expected_hash=file_sha256(orphan_abs),
            ),
        ],
    )
    err = _preflight_proposal(
        proposal=proposal, base_root=tmp_path, already_touched=set()
    )
    assert err is not None
    assert "unsafe front-matter" in err
    assert target_abs.exists()
    assert orphan_abs.exists()


# ---- 4. Eval dataset YAML loading ---------------------------------------


def _write_minimal_eval_dataset(root: Path) -> Path:
    ds = root / "toy"
    (ds / "corpus").mkdir(parents=True, exist_ok=True)
    (ds / "corpus" / "a.md").write_text("# A\n\nhello.\n", encoding="utf-8")
    (ds / "dataset.yaml").write_text(
        "name: toy\ndescription: toy\nthresholds:\n  hit_at_3: 0.5\n",
        encoding="utf-8",
    )
    (ds / "queries.yaml").write_text(
        "queries:\n  - q: hello\n    expect_any: [a]\n",
        encoding="utf-8",
    )
    return ds


def test_eval_dataset_yaml_rejects_aliases_anchors_and_merge_keys(
    tmp_path: Path,
) -> None:
    ds = _write_minimal_eval_dataset(tmp_path)

    # Alias/anchor in dataset.yaml
    (ds / "dataset.yaml").write_text(
        "name: toy\n"
        "a: &a [x, y]\n"
        "b: [*a, *a]\n"
        "thresholds:\n"
        "  hit_at_3: 0.5\n",
        encoding="utf-8",
    )
    with pytest.raises(DatasetError, match=r"invalid YAML|anchor|alias"):
        load_dataset(ds)

    # Merge key in dataset.yaml
    (ds / "dataset.yaml").write_text(
        "name: toy\n"
        "thresholds:\n"
        "  <<: {hit_at_3: 0.5}\n",
        encoding="utf-8",
    )
    with pytest.raises(DatasetError, match=r"invalid YAML|merge"):
        load_dataset(ds)


def test_eval_sibling_yamls_reject_aliases_and_depth_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # queries.yaml with alias
    ds = _write_minimal_eval_dataset(tmp_path / "q")
    (ds / "queries.yaml").write_text(
        "defaults: &d [a]\nqueries:\n  - q: hello\n    expect_any: *d\n",
        encoding="utf-8",
    )
    with pytest.raises(DatasetError, match=r"invalid YAML|anchor|alias"):
        load_dataset(ds)

    # expected.yaml with alias
    ds_e = _write_minimal_eval_dataset(tmp_path / "e")
    (ds_e / "expected.yaml").write_text(
        "s: &s a.md\nsources:\n  - path: *s\n",
        encoding="utf-8",
    )
    with pytest.raises(DatasetError, match=r"invalid YAML|anchor|alias"):
        load_dataset(ds_e)

    # targets.yaml with alias
    ds_t = _write_minimal_eval_dataset(tmp_path / "t")
    (ds_t / "targets.yaml").write_text(
        "id: &i c1\nchunks:\n  - id: *i\n    path: a.md\n    text: hello\n",
        encoding="utf-8",
    )
    with pytest.raises(DatasetError, match=r"invalid YAML|anchor|alias"):
        load_dataset(ds_t)

    # dataset.yaml exceeding lowered depth limit
    ds_d = _write_minimal_eval_dataset(tmp_path / "d")
    monkeypatch.setattr(yaml_safe, "DEFAULT_MAX_YAML_DEPTH", 2)
    with pytest.raises(DatasetError, match=r"depth"):
        load_dataset(ds_d)


def test_eval_dataset_allows_large_linear_yaml_while_blocking_aliases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Eval datasets disable linear node caps so large official benchmark
    ``queries.yaml`` files keep loading while aliases/anchors/merge keys and
    nesting-depth caps stay enforced."""
    ds = _write_minimal_eval_dataset(tmp_path)
    monkeypatch.setattr(yaml_safe, "DEFAULT_MAX_YAML_NODES", 3)
    spec = load_dataset(ds)
    assert spec.name == "toy"


# ---- 5. Additional observable edge cases & review regressions -----------


def test_yaml_safe_edge_cases_aliases_bytes_keys_json_and_cycles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Undefined alias without prior anchor triggers AliasEvent branch directly.
    with pytest.raises(YAMLSecurityError, match=r"aliases are not allowed"):
        safe_load_yaml("a: *missing\n")

    # enforce_size_limits=False still honours an explicit max_raw_bytes override.
    with pytest.raises(YAMLSecurityError, match=r"raw size"):
        safe_load_yaml(
            "a: " + "x" * 40,
            enforce_size_limits=False,
            max_raw_bytes=20,
        )

    # Integer within int_max_str_digits but larger than remaining JSON byte budget.
    with pytest.raises(YAMLSecurityError, match=r"size|bytes"):
        validate_frontmatter_for_json({"n": 10**50}, max_bytes=20)

    # Bytes fast pre-check and non-UTF-8 conservative 6x escape bound.
    with pytest.raises(YAMLSecurityError, match=r"size|bytes"):
        validate_frontmatter_for_json({"b": b"x" * 30}, max_bytes=20)
    assert validate_frontmatter_for_json({"b": b"\xff\xfe"}, max_bytes=32) == {
        "b": b"\xff\xfe"
    }
    with pytest.raises(YAMLSecurityError, match=r"size|bytes"):
        validate_frontmatter_for_json({"b": b"\xff\xfe"}, max_bytes=16)

    # Nested list depth exceeded, tight [] and {} container budgets.
    with pytest.raises(YAMLSecurityError, match=r"depth"):
        validate_frontmatter_for_json({"a": [[["x"]]]}, max_depth=3)
    with pytest.raises(YAMLSecurityError, match=r"size|bytes"):
        validate_frontmatter_for_json({"a": []}, max_bytes=7)
    with pytest.raises(YAMLSecurityError, match=r"size|bytes"):
        validate_frontmatter_for_json({"a": {}}, max_bytes=7)

    # Non-string mapping keys (int, tuple), oversized key pre-check & post-escape check.
    assert validate_frontmatter_for_json(
        {1: "a", (2, 3): "b"}, max_bytes=64
    ) == {1: "a", (2, 3): "b"}
    with pytest.raises(YAMLSecurityError, match=r"size|bytes"):
        validate_frontmatter_for_json({"long_key_name": 1}, max_bytes=10)
    with pytest.raises(YAMLSecurityError, match=r"size|bytes"):
        validate_frontmatter_for_json({'""': 1}, max_bytes=8)

    # Custom Python value fallback uses repr length safely.
    marker = object()
    assert validate_frontmatter_for_json({"obj": marker}, max_bytes=256) == {
        "obj": marker
    }

    # enforce_json_budget=False still rejects over-deep lists/dicts and cycles.
    with pytest.raises(YAMLSecurityError, match=r"depth"):
        load_frontmatter(
            '{\n"a": [[1]]\n}\n\nBody.\n',
            max_depth=2,
            enforce_json_budget=False,
        )
    with pytest.raises(YAMLSecurityError, match=r"depth"):
        load_frontmatter(
            '{\n"a": {"b": {"c": 1}}\n}\n\nBody.\n',
            max_depth=2,
            enforce_json_budget=False,
        )
    cyc_list: list[Any] = []
    cyc_list.append(cyc_list)
    with pytest.raises(YAMLSecurityError, match=r"circular"):
        _check_depth_and_cycles(cyc_list, depth=0, max_depth=8, active_ids=set())
    cyc_dict: dict[str, Any] = {}
    cyc_dict["self"] = cyc_dict
    with pytest.raises(YAMLSecurityError, match=r"circular"):
        _check_depth_and_cycles(cyc_dict, depth=0, max_depth=8, active_ids=set())

    # JSON front-matter: malformed syntax raises JSONDecodeError, decimal bigint
    # and RecursionError fail closed as YAMLSecurityError.
    with pytest.raises(json.JSONDecodeError):
        load_frontmatter('{\n"a": \n}\n\nBody.\n')
    with pytest.raises(YAMLSecurityError, match=r"integer|limit"):
        load_frontmatter('{\n"n": ' + "9" * 4500 + "\n}\n\nBody.\n")

    def _raise_recursion(_s: str) -> Any:
        raise RecursionError("simulated deep json")

    monkeypatch.setattr(yaml_safe.json, "loads", _raise_recursion)
    with pytest.raises(YAMLSecurityError, match=r"depth"):
        load_frontmatter('{\n"a": 1\n}\n\nBody.\n')


@pytest.mark.asyncio
async def test_lint_preserves_stored_inbound_links_when_referrer_frontmatter_is_rejected(
    tmp_path: Path,
) -> None:
    """When an indexed wisdom page citing a knowledge page later gets an
    unsafe YAML anchor on disk, ``lint`` must still count its stored outbound
    wikilink so the cited knowledge page is not falsely flagged as
    ``orphan_page`` (CodeRabbit PR #327 review)."""
    init_test_base(tmp_path)
    target = build_page(
        title="Target Concept",
        body="# Target Concept\n\nCore definition.\n",
        category="concept",
        sources=["sources/src.md"],
    )
    write_page(tmp_path, target)

    cfg, _root, storage = await api_module._with_storage(tmp_path)
    try:
        await api_module._persist_knowledge_page(
            storage=storage,
            root=tmp_path,
            page=target,
            embedder=None,
            embedding_model="fake",
            text_version_id=None,
            cjk_tokenizer=cfg.retrieval.cjk_tokenizer,
        )
    finally:
        await storage.close()

    wisdom_report = await api_module.write_wisdom_page(
        tmp_path,
        author="alice",
        slug="cites-target",
        title="Cites Target",
        body="# Cites Target\n\nSee [[Target Concept]] for details.\n",
        no_embed=True,
    )

    # Externally inject an unsafe YAML anchor into the wisdom page on disk.
    (tmp_path / wisdom_report.path).write_text(
        "---\ntitle: &t Cites Target\n---\n\n# Cites Target\n\nSee [[Target Concept]].\n",
        encoding="utf-8",
    )

    lint_report = await api_module.lint(tmp_path)
    orphan_paths = {
        issue.path for issue in lint_report.issues if issue.kind == "orphan_page"
    }
    assert target.path not in orphan_paths


def test_lint_preflight_rejects_over_budget_create_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``_preflight_proposal`` rejects an over-budget ``create_page`` op before
    any file write runs."""
    monkeypatch.setattr(yaml_safe, "DEFAULT_MAX_FRONTMATTER_JSON_BYTES", 120)
    proposal = FixProposal(
        proposal_id="p-create",
        issue_kind="broken_wikilink",
        issue_path="knowledge/concept/ref.md",
        issue_detail="broken wikilink",
        rationale="create target",
        source="llm",
        operations=[
            FixOperation(
                kind="create_page",
                path="knowledge/concept/new-page.md",
                new_body="# New Page\n\nBody.\n",
                new_frontmatter={
                    "id": "k-1",
                    "category": "concept",
                    "title": "New Page",
                    "created": "2026-01-01T00:00:00Z",
                    "updated": "2026-01-01T00:00:00Z",
                    "sources": [f"sources/s{i}.md" for i in range(20)],
                },
            )
        ],
    )
    err = _preflight_proposal(
        proposal=proposal, base_root=tmp_path, already_touched=set()
    )
    assert err is not None
    assert "unsafe front-matter" in err


@pytest.mark.asyncio
async def test_lint_apply_records_unsafe_referrer_in_persist_errors_instead_of_aborting(
    tmp_path: Path,
) -> None:
    """In Phase 2 referrer link rescan, a referrer edited with unsafe YAML
    after proposal generation is recorded in ``persist_errors`` without
    aborting the apply batch or discarding already-applied ops."""
    init_test_base(tmp_path)
    referrer = build_page(
        title="Referrer",
        body="# Referrer\n\nLinks to [[New Target]].\n",
        category="concept",
        sources=["sources/a.md"],
    )
    ref_abs = write_page(tmp_path, referrer)

    cfg, _root, storage = await api_module._with_storage(tmp_path)
    try:
        await api_module._persist_knowledge_page(
            storage=storage,
            root=tmp_path,
            page=referrer,
            embedder=None,
            embedding_model="fake",
            text_version_id=None,
            cjk_tokenizer=cfg.retrieval.cjk_tokenizer,
        )

        # Overwrite the referrer on disk with unsafe YAML alias front-matter.
        ref_abs.write_text(_ALIAS_MD, encoding="utf-8")

        report_in = FixProposalReport(
            base_root=str(tmp_path),
            proposals=[
                FixProposal(
                    proposal_id="p-ref",
                    issue_kind="broken_wikilink",
                    issue_path=referrer.path,
                    issue_detail="missing target",
                    rationale="create target page",
                    source="llm",
                    operations=[
                        FixOperation(
                            kind="create_page",
                            path="knowledge/concept/new-target.md",
                            new_body="# New Target\n\nCreated.\n",
                            new_frontmatter={
                                "id": "k-new",
                                "category": "concept",
                                "title": "New Target",
                                "created": "2026-01-01T00:00:00Z",
                                "updated": "2026-01-01T00:00:00Z",
                                "sources": ["sources/a.md"],
                            },
                        )
                    ],
                )
            ],
        )
        apply_report = await run_lint_apply(
            proposal_report=report_in,
            storage=storage,
            base_root=tmp_path,
            reporter=NoopReporter(),
            cjk_tokenizer=cfg.retrieval.cjk_tokenizer,
        )
    finally:
        await storage.close()

    assert (tmp_path / "knowledge/concept/new-target.md").is_file()
    assert len(apply_report.applied) == 1
    assert any(
        err["path"] == referrer.path and "YAMLSecurityError" in err["message"]
        for err in apply_report.persist_errors
    )


@pytest.mark.asyncio
async def test_synthesize_records_over_budget_page_as_persist_error_and_continues(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When one synthesized page exceeds the front-matter JSON budget in
    ``write_page``, ``synthesize`` records it in ``persist_errors``, avoids
    touching disk for that page, and still persists sibling pages."""
    init_test_base(tmp_path)
    src = tmp_path / "sources" / "note.md"
    src.parent.mkdir(parents=True, exist_ok=True)
    src.write_text("# Source Note\n\nSome facts about alpha and beta.\n", encoding="utf-8")
    await api_module.ingest(tmp_path, embedder=FakeEmbeddings())

    big_tags = ", ".join(f"tag-{i:02d}-padding" for i in range(12))
    llm_output = (
        '<page category="concept" slug="too-big">\n'
        "---\n"
        f"tags: [{big_tags}]\n"
        "---\n"
        "# Too Big\n\nContent for oversized page.\n"
        "</page>\n\n"
        '<page category="concept" slug="just-right">\n'
        "---\n"
        "tags: [ok]\n"
        "---\n"
        "# Just Right\n\nContent for normal page.\n"
        "</page>\n"
    )

    monkeypatch.setattr(yaml_safe, "DEFAULT_MAX_FRONTMATTER_JSON_BYTES", 240)
    report = await api_module.synthesize(
        tmp_path,
        llm=FakeLLM(response_text=llm_output),
        embedder=FakeEmbeddings(),
    )

    assert report.created == 1
    assert not (tmp_path / "knowledge/concept/too-big.md").exists()
    assert (tmp_path / "knowledge/concept/just-right.md").is_file()
    assert any(
        err.path == "knowledge/concept/too-big.md"
        and "YAMLSecurityError" in err.message
        for err in report.persist_errors
    )
