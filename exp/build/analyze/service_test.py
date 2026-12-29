"""Check interrupted work, cumulative accounting, safe reuse and intentional reruns."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from unittest.mock import patch

import pytest

from exp.build.analyze import service
from exp.build.analyze.artifacts import load_analyzed_corpus
from exp.build.analyze.service import execute_analyze, plan_analyze
from exp.build.analyze.tests.support import KEY_ENV, FixtureGateway, fixed_input, prepared_project
from exp.build.base.contracts import BuildStage
from exp.build.registry import BuildPlan
from exp.build.service import plan_build
from exp.common.core.artifacts import JsonObject
from exp.runtime.models.gateway import GatewayCallError, GatewayOutcomeUnknown
from exp.runtime.transport.contracts import JsonHttpResponse, ProviderTransportError


@pytest.fixture(autouse=True)
def fixed_models(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin the source revision and remove all dependencies on a live endpoint."""
    monkeypatch.setattr(service, "installed_execution_revision", lambda: "corpus-test")
    monkeypatch.setenv(KEY_ENV, "local-test")


class _Interruption(FixtureGateway):
    """Prevent a single required logical request after some successful calls."""

    def __init__(self, *, unknown: bool = False) -> None:
        """Select a known unpaid response or an interrupted wire."""
        super().__init__()
        self.unknown = unknown

    def post(
        self, url: str, *, headers: Mapping[str, str], payload: JsonObject, timeout_seconds: float
    ) -> JsonHttpResponse:
        """Refuse the second decision request."""
        if len(self.history) == 1:
            if self.unknown:
                raise ProviderTransportError("uncertain request")
            return JsonHttpResponse(status_code=400, body={}, known_unbilled=True)
        return super().post(url, headers=headers, payload=payload, timeout_seconds=timeout_seconds)


@pytest.mark.parametrize(
    ("level", "family"), [("action", None), ("observation", None), ("request", "foreign-family")]
)
def test_fixed_errors_must_apply_before_tagging(
    tmp_path: Path, level: str, family: str | None
) -> None:
    """A missing evidence level or unrelated family cannot supply the shared error bank."""
    store, ref = prepared_project(tmp_path)
    config = fixed_input()
    bank = config.tagging.bank
    assert bank is not None
    *environment, error = bank.questions
    error = error.model_copy(update={"level": level, "family_id": family})
    bank = bank.model_copy(update={"questions": (*environment, error)})
    tagging = config.tagging.model_copy(update={"bank": bank})
    with pytest.raises(ValueError, match="No usable error questions"):
        plan_analyze(store, ref, config.model_copy(update={"tagging": tagging}))
    assert not store.paths.runtime_directory.exists()


@pytest.mark.parametrize("level", ["conversation", "call", "action", "observation"])
def test_fixed_clustering_requires_environment_features(tmp_path: Path, level: str) -> None:
    """Reject missing columns at planning time, even when an error question has that level."""
    store, ref = prepared_project(tmp_path)
    config = fixed_input()
    bank = config.tagging.bank
    assert bank is not None
    _, request, error = bank.questions
    questions = (request, error.model_copy(update={"level": level}))
    tagging = config.tagging.model_copy(
        update={"bank": bank.model_copy(update={"questions": questions})}
    )
    clustering = config.clustering.model_copy(update={level: config.clustering.request})
    inputs = config.model_copy(update={"tagging": tagging, "clustering": clustering})
    with pytest.raises(ValueError, match=f"Missing {level} features"):
        plan_analyze(store, ref, inputs)
    assert not store.paths.runtime_directory.exists()


def test_clustering_requires_prepared_units(tmp_path: Path) -> None:
    """Even a complete bank cannot cluster observations in a trace without tools."""
    store, ref = prepared_project(tmp_path)
    config = fixed_input()
    bank = config.tagging.bank
    assert bank is not None
    conversation, request, error = bank.questions
    observation = conversation.model_copy(update={"level": "observation"})
    bank = bank.model_copy(update={"questions": (observation, request, error)})
    tagging = config.tagging.model_copy(update={"bank": bank})
    clustering = config.clustering.model_copy(update={"observation": config.clustering.request})
    inputs = config.model_copy(update={"tagging": tagging, "clustering": clustering})
    with pytest.raises(ValueError, match="No prepared observation"):
        plan_analyze(store, ref, inputs)


def test_request_clustering_can_reuse_conversation_features(tmp_path: Path) -> None:
    """A conversation column can provide the entire request embedding."""
    store, ref = prepared_project(tmp_path)
    config = fixed_input()
    bank = config.tagging.bank
    assert bank is not None
    conversation, _, error = bank.questions
    bank = bank.model_copy(update={"questions": (conversation, error)})
    tagging = config.tagging.model_copy(update={"bank": bank})
    inputs = config.model_copy(update={"tagging": tagging})
    preview = plan_analyze(store, ref, inputs)
    checkpoint = execute_analyze(store, ref, inputs, preview, transport=FixtureGateway())
    assert load_analyzed_corpus(store, checkpoint).report.dimensions == 1


def test_build_plan_roundtrip_approval_and_zero_spend_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Dry runs validate exact input bindings, then completed results need no credentials."""
    store, ref = prepared_project(tmp_path)
    config = fixed_input()
    plan = plan_build(
        "demo",
        root=store.paths.root,
        stage=BuildStage.ANALYZE,
        input_checkpoint=ref,
        analyze_input=config,
    )
    assert BuildPlan.model_validate_json(plan.model_dump_json()) == plan
    before = store.artifacts.list_ids()
    preview = plan_analyze(store, ref, config)
    assert preview.requests == 2 and not preview.checkpoint and preview.ceiling_usd > 0
    assert 0 < preview.expected_cost_usd < preview.upper_bound_usd == preview.ceiling_usd
    assert preview.expected_cost_usd == pytest.approx(
        sum(e.expected_usd for e in preview.estimates)
    )
    assert all(0 < e.expected_calls <= e.calls for e in preview.estimates)
    limited = plan_analyze(store, ref, config.model_copy(update={"max_usd": 0.000001}))
    assert limited.expected_cost_usd == preview.expected_cost_usd
    assert limited.upper_bound_usd == preview.upper_bound_usd
    assert limited.ceiling_usd == 0.000001 < limited.expected_cost_usd
    assert not store.paths.runtime_directory.exists()
    with pytest.raises(ValueError, match="preview changed"):
        execute_analyze(
            store,
            ref,
            config.model_copy(update={"max_usd": 0.001}),
            preview,
            transport=FixtureGateway(),
        )
    assert store.artifacts.list_ids() == before
    gateway = FixtureGateway()
    checkpoint = execute_analyze(store, ref, config, preview, transport=gateway)
    assert gateway.history.count("decide") == 5
    result = load_analyzed_corpus(store, checkpoint)
    assert result.report.assigned == 2 and result.report.dimensions == 2
    assert 0 < result.report.spent_usd <= preview.ceiling_usd
    monkeypatch.delenv(KEY_ENV)
    replay = plan_analyze(store, ref, config)
    assert replay.checkpoint == checkpoint and replay.ceiling_usd == 0
    assert replay.expected_cost_usd == replay.upper_bound_usd == 0
    assert execute_analyze(store, ref, config, replay) == checkpoint


def test_retry_preserves_decisions_and_ceiling(tmp_path: Path) -> None:
    """A failure blocks publication, then only missing calls and dependent work run."""
    store, ref = prepared_project(tmp_path)
    config = fixed_input()
    first = plan_analyze(store, ref, config)
    gateway = _Interruption()
    with pytest.raises(GatewayCallError):
        execute_analyze(store, ref, config, first, transport=gateway)
    assert gateway.history == ["decide"]
    assert len(store.artifacts.list_ids(artifact_type="build-stage-checkpoint")) == 1
    resume = plan_analyze(store, ref, config)
    assert resume.operation_id == first.operation_id and resume.completed_calls == 1
    assert 0 < resume.expected_cost_usd < first.expected_cost_usd
    assert 0 < resume.accounted_usd < resume.ceiling_usd <= first.ceiling_usd
    success = FixtureGateway()
    saved = execute_analyze(store, ref, config, resume, transport=success)
    assert success.history.count("decide") == 4
    assert load_analyzed_corpus(store, saved).report.spent_usd > resume.accounted_usd


def test_unresolved_attempt_never_auto_retries(tmp_path: Path) -> None:
    """A charged timeout retains its reservation even when the caller asks to resume."""
    store, ref = prepared_project(tmp_path)
    config = fixed_input()
    with pytest.raises(GatewayOutcomeUnknown):
        execute_analyze(
            store,
            ref,
            config,
            plan_analyze(store, ref, config),
            transport=_Interruption(unknown=True),
        )
    with pytest.raises(ValueError, match="Reconcile"):
        plan_analyze(store, ref, config)
    assert not store.artifacts.list_ids(artifact_type="analyzed-corpus")


def test_interrupted_marker_resumes_without_authentication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An interruption after evidence publication needs only a verified local commit."""
    store, ref = prepared_project(tmp_path)
    options = fixed_input()
    preview = plan_analyze(store, ref, options)
    with patch("exp.build.analyze.artifacts.StageCheckpoint", side_effect=OSError("disk")):
        with pytest.raises(ValueError, match="storage"):
            execute_analyze(store, ref, options, preview, transport=FixtureGateway())
    assert len(store.artifacts.list_ids(artifact_type="analyzed-corpus")) == 1
    assert len(store.artifacts.list_ids(artifact_type="build-stage-checkpoint")) == 1
    monkeypatch.delenv(KEY_ENV)
    pending = plan_analyze(store, ref, options)
    assert pending.checkpoint is None
    assert pending.pending_output is not None and not pending.estimates
    assert pending.ceiling_usd == pending.accounted_usd > 0
    saved = execute_analyze(store, ref, options, pending)
    assert load_analyzed_corpus(store, saved).report.spent_usd == pending.accounted_usd


def test_review_and_error_reruns_keep_exact_independent_evidence(tmp_path: Path) -> None:
    """Review never rebuys tagging and error-only work never rebuys family review."""
    store, ref = prepared_project(tmp_path)
    config = fixed_input()
    with pytest.raises(ValueError, match="No matching"):
        plan_analyze(store, ref, config.model_copy(update={"rerun_from": "review"}))
    base = execute_analyze(
        store, ref, config, plan_analyze(store, ref, config), transport=FixtureGateway()
    )
    original = load_analyzed_corpus(store, base)
    seen = {base.artifact_id}
    for step in ("review", "errors", "review", "tagging", "clustering", "discovery"):
        options = config.model_copy(update={"rerun_from": step})
        preview = plan_analyze(store, ref, options)
        assert preview.baseline == base
        transport = FixtureGateway()
        completed = execute_analyze(store, ref, options, preview, transport=transport)
        assert completed.artifact_id not in seen
        seen.add(completed.artifact_id)
        output = load_analyzed_corpus(store, completed)
        assert output.report.baseline == base
        if step == "errors":
            assert transport.history == ["decide", "decide"]
            assert output.result.review == original.result.review
        if step in ("review", "clustering"):
            assert transport.history == ["draft", "review", "reconcile"]
            assert output.result.environment == original.result.environment
        if step == "tagging":
            assert transport.history.count("decide") == 3
        if step == "discovery":
            assert transport.history.count("decide") == 3
    assert load_analyzed_corpus(store, base) == original
