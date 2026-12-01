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
    _preflight_proposal,
    file_sha256,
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
from dikw_core.schemas import Layer, PageReadResult
from dikw_core.yaml_safe import (
    YAMLSecurityError,
    load_frontmatter,
    safe_load_yaml,
    validate_frontmatter_for_json,
)

from .fakes import FakeEmbeddings, init_test_base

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
