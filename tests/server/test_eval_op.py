"""Unit tests for the eval-runner helpers in ``server/synth_op.py``.

Two regressions guarded here, both surfaced by the 2026-05-12 codex
adversarial review of the synth eval framework:

  * **Legacy default**: A ``POST /v1/eval`` body that pre-dates
    ``eval_modes`` must still run retrieval-only, even if the
    dataset declares ``synth``. Otherwise existing clients would
    silently start invoking an LLM.

  * **False green on empty intersection**: ``--eval synth`` against
    a retrieval-only dataset must surface as ``eval_mode_unavailable``,
    not as a vacuous ``passed=True``.

The eval-runner end-to-end path is exercised in
``tests/test_synth_quality.py`` + ``tests/test_eval_cli.py``;
this file keeps the dispatch decision unit-testable.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest

from dikw_core.eval import dataset
from dikw_core.server import synth_op
from dikw_core.server.errors import BadRequest
from dikw_core.server.synth_op import _resolve_eval_modes, _resolve_judge_sample

from ..fakes import FakeEmbeddings
from .conftest import wait_task_terminal


def test_resolve_eval_modes_defaults_to_retrieval_only_on_synth_dataset() -> None:
    """Legacy body (eval_modes omitted) on a synth-capable dataset must
    still pick retrieval — synth opt-in is explicit."""
    spec = SimpleNamespace(modes=["retrieval", "synth"])
    assert _resolve_eval_modes(spec, None) == ["retrieval"]


def test_resolve_eval_modes_defaults_to_empty_when_retrieval_not_declared() -> None:
    """A synth-only dataset with no eval_modes specified returns empty —
    the caller raises ``eval_mode_unavailable`` rather than silently
    running synth."""
    spec = SimpleNamespace(modes=["synth"])
    assert _resolve_eval_modes(spec, None) == []


def test_resolve_eval_modes_explicit_synth_on_retrieval_only_returns_empty() -> None:
    """Explicit ``--eval synth`` on a dataset that doesn't declare synth
    returns empty — the loop layer turns that into the
    ``eval_mode_unavailable`` BadRequest."""
    spec = SimpleNamespace(modes=["retrieval"])
    assert _resolve_eval_modes(spec, ["synth"]) == []


def test_resolve_eval_modes_explicit_intersection_preserves_order() -> None:
    """Explicit list is honored as-given (modulo dataset support)."""
    spec = SimpleNamespace(modes=["retrieval", "synth"])
    assert _resolve_eval_modes(spec, ["synth", "retrieval"]) == [
        "synth",
        "retrieval",
    ]
    assert _resolve_eval_modes(spec, ["synth"]) == ["synth"]


# ---- _resolve_judge_sample (``--judge-sample auto``) ------------------------


def test_resolve_judge_sample_auto_uses_calibrated_size() -> None:
    from dikw_core.eval.judge import recommended_judge_sample

    assert _resolve_judge_sample("auto") == recommended_judge_sample()


def test_resolve_judge_sample_passes_through_positive_int_and_none() -> None:
    assert _resolve_judge_sample(7) == 7
    assert _resolve_judge_sample(None) is None


def test_resolve_judge_sample_rejects_nonpositive() -> None:
    with pytest.raises(BadRequest):
        _resolve_judge_sample(0)


@pytest.mark.asyncio
async def test_eval_query_budget_precedes_embedding(
    server_client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(dataset, "MAX_EVAL_QUERIES", 1)
    build_embedder = Mock(side_effect=AssertionError("unexpected embedder construction"))
    monkeypatch.setattr(synth_op, "build_embedder", build_embedder)
    resp = await server_client.post("/v1/eval", json={"dataset": "mvp"})
    assert resp.status_code == 200, resp.text
    task = await wait_task_terminal(server_client, resp.json()["task_id"])
    assert task["status"] == "failed"
    assert "query count exceeds limit (1)" in task["error"]["message"]
    build_embedder.assert_not_called()


@pytest.mark.asyncio
async def test_http_eval_rejects_dataset_with_escaping_name(
    server_client: httpx.AsyncClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``POST /v1/eval`` against a dataset whose ``dataset.yaml`` uses an
    absolute or traversing ``name`` must fail with ``dataset_not_found``
    without writing anything to the escaped target."""
    monkeypatch.setattr(synth_op, "build_embedder", lambda _cfg: FakeEmbeddings())
    escape_target = tmp_path / "escaped-target"

    ds = tmp_path / "evil-ds"
    (ds / "corpus").mkdir(parents=True)
    (ds / "corpus" / "alpha.md").write_text("# Alpha\nhello\n", encoding="utf-8")
    (ds / "dataset.yaml").write_text(
        f"name: {str(escape_target)!r}\n"
        "thresholds:\n"
        "  hit_at_3: 0.5\n",
        encoding="utf-8",
    )
    (ds / "queries.yaml").write_text(
        "queries:\n  - q: alpha\n    expect_any: [alpha]\n",
        encoding="utf-8",
    )

    resp = await server_client.post(
        "/v1/eval",
        json={"dataset": str(ds), "cache_mode": "read_write"},
    )
    assert resp.status_code == 200, resp.text
    task_id = resp.json()["task_id"]
    body = await wait_task_terminal(server_client, task_id)
    assert body["status"] == "failed", body
    assert "invalid dataset name" in body["error"]["message"]
    assert not escape_target.exists()
