"""Test the data and workload assumptions behind per-role forecasts."""

from __future__ import annotations

from pathlib import Path

import pytest

from exp.build.analyze.base import Views, estimate_tokens
from exp.build.analyze.contracts import AnalyzeInput
from exp.build.analyze.forecast import _decisions, _groups, _Sizes
from exp.build.analyze.service import plan_analyze
from exp.build.analyze.tagging.contracts import Question, TaggingConfig
from exp.build.analyze.tagging.scoring import question_batches, question_layout
from exp.build.analyze.tagging.service_test import request_views
from exp.build.analyze.tests.support import KEY_ENV, fixed_input, prepared_project, settings
from exp.build.analyze.views import compact_view
from exp.build.base.costs import TokenForecast


def _decide(views: Views, columns: int) -> TokenForecast:
    """Allocate one provisional error bank over the supplied evidence."""
    work = TokenForecast()
    _decisions(work, views, (), columns, "error", 131072, _Sizes(), 42)
    return work


def test_decisions_use_each_state_per_question_and_partial_batches() -> None:
    """A one-question tail pays for a single question even after a full batch."""
    views = request_views(3)
    questions = [
        Question(
            id=f"q-{i}", text=f"Is feature {i} present?", purpose="environment", level="request"
        )
        for i in range(33)
    ]
    batches, room = question_batches(questions, 65536)
    layout = question_layout(questions, 65536)
    assert tuple(map(len, batches)) == (16, 16, 1) and layout.calls == 3
    assert room == layout.room
    text = layout.text_tokens
    assert text == sum(estimate_tokens({q.id: q.text}) for q in questions)
    work = TokenForecast()
    _decisions(work, views, questions, 0, "environment", 65536, _Sizes(), 0)
    assert work.calls == 9
    assert work.input_tokens == 33 * sum(estimate_tokens(v.state) for v in views) + 3 * text
    assert work.output_tokens == 99
    assert question_layout(questions, 65536, projected=31).calls == 4
    assert question_layout(questions, 65536, projected=32).calls == 5


def test_projected_levels_count_only_their_share_of_the_bank() -> None:
    """Use the real number of actions without assigning every column to every level."""
    requests = request_views(2)
    calls = tuple(
        requests[0].model_copy(update={"level": "call", "unit_id": f"call-{i}"}) for i in range(6)
    )
    work = _decide(requests + calls, 8)
    assert work.calls == 8
    assert work.output_tokens == 4 * (2 + 6)
    assert _decide(requests, 8).output_tokens == 16


def test_child_sampling_is_stable_and_scales_to_the_entire_scope() -> None:
    """Measure reproducible child samples and price the entire child population."""
    views = tuple(
        v.model_copy(update={"level": "action", "state": {"query": "Order status"}})
        for v in request_views(300)
    )
    first = _decide(views, 3)
    assert first == _decide(views, 3)
    assert first.input_tokens == (estimate_tokens(views[0].state) + 32) * 3 * 300
    assert first.calls == 300


def test_forecast_measures_compacted_state_and_keeps_window_specific_counts() -> None:
    """A larger reviewer still receives the original after a smaller scorer shortens it."""
    view = request_views(1)[0].model_copy(update={"state": {"content": "Order item. " * 3000}})
    sizes = _Sizes()
    full = estimate_tokens(view.state)
    reduced = estimate_tokens(compact_view(view, 1500).state)
    assert sizes.measure(view, 1500) == reduced < full
    assert sizes.measure(view, 131072) == full
    assert sizes.measure(view, 1500) == reduced


def test_tool_inventory_proxy_respects_the_cluster_limit() -> None:
    """Each request belongs to exactly one projected family before review."""
    views = tuple(
        v.model_copy(update={"features": (f"available:tool-{i % 3}",)})
        for i, v in enumerate(request_views(12))
    )
    assert len(_groups(views, 8)) == 3
    groups = _groups(views, 2)
    assert len(groups) == 2
    assert sorted(r.request_id for g in groups.values() for r in g) == sorted(
        r.request_id for r in views
    )


def test_forecast_is_credential_free_and_respects_role_tariffs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A review price change affects only review in an otherwise identical plan."""
    monkeypatch.delenv(KEY_ENV, raising=False)
    store, ref = prepared_project(tmp_path)
    options = fixed_input()
    pricing = settings().require(options.llm_model, "chat")
    double = pricing.model_copy(
        update={"input_usd_per_million": 2.0, "output_usd_per_million": 4.0}
    )
    model_map = {**options.gateway.models, "reviewer": double}
    gateway = options.gateway.model_copy(update={"models": model_map})
    original = plan_analyze(store, ref, options)
    changed = plan_analyze(
        store, ref, options.model_copy(update={"gateway": gateway, "roles": {"review": "reviewer"}})
    )
    by_role = {e.role: e for e in original.estimates}
    for e in changed.estimates:
        assert e.expected_usd == pytest.approx(
            by_role[e.role].expected_usd * (2 if e.role == "review" else 1)
        )
    assert not store.paths.runtime_directory.exists()


def test_discovery_forecasts_author_and_pilot_with_no_model_access(tmp_path: Path) -> None:
    """All enabled discovery roles receive deterministic, positive, bounded forecasts."""
    store, ref = prepared_project(tmp_path)
    config = AnalyzeInput(
        gateway=settings(),
        tagging=TaggingConfig(environment_limit=8, shared_error_limit=2, family_error_limit=2),
    )
    preview = plan_analyze(store, ref, config)
    assert preview == plan_analyze(store, ref, config)
    assert len(preview.estimates) == 8
    for e in preview.estimates:
        assert 0 < e.expected_usd <= e.max_usd
        assert 0 < e.expected_calls <= e.calls
