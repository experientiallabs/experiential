"""Check interrupted work, cumulative accounting, safe reuse and error policy changes."""

from __future__ import annotations

import weakref
from collections.abc import Mapping
from pathlib import Path
from threading import Barrier
from typing import Never
from unittest.mock import patch

import pytest

from exp.build.analyze import artifacts, service
from exp.build.analyze.artifacts import load_analyzed_corpus
from exp.build.analyze.contracts import AnalyzeInput
from exp.build.analyze.inventory import Corpus
from exp.build.analyze.service import execute_analyze, plan_analyze
from exp.build.analyze.tests.support import KEY_ENV, FixtureGateway, fixed_input, prepared_project
from exp.build.base.contracts import BuildStage
from exp.build.prepare.evidence_records import PreparedEvidence
from exp.build.registry import BuildPlan
from exp.build.service import plan_build
from exp.common.core.artifacts import ArtifactInput, JsonObject
from exp.common.project import ProjectStore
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
        """Select a known rejection or an interrupted wire."""
        super().__init__()
        self.unknown = unknown
        self.arrivals = Barrier(2)

    def post(
        self, url: str, *, headers: Mapping[str, str], payload: JsonObject, timeout_seconds: float
    ) -> JsonHttpResponse:
        """Refuse the lookup embedding request."""
        self.arrivals.wait(timeout=10)
        if "lookup" in str(payload["input"]):
            if self.unknown:
                raise ProviderTransportError("uncertain request")
            return JsonHttpResponse(status_code=400, body={})
        return super().post(url, headers=headers, payload=payload, timeout_seconds=timeout_seconds)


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
            config.model_copy(update={"max_usd": 0.00001}),
            preview,
            transport=FixtureGateway(),
        )
    assert store.artifacts.list_ids() == before
    gateway = FixtureGateway()
    checkpoint = execute_analyze(store, ref, config, preview, transport=gateway)
    assert gateway.history.count("embed") == 2
    result = load_analyzed_corpus(store, checkpoint)
    assert result.report.assigned == 2 and result.report.dimensions == 2
    assert 0 < result.report.spent_usd <= preview.ceiling_usd
    monkeypatch.delenv(KEY_ENV)
    replay = plan_analyze(store, ref, config)
    assert replay.checkpoint == checkpoint and replay.ceiling_usd == 0
    assert replay.expected_cost_usd == replay.upper_bound_usd == 0
    assert execute_analyze(store, ref, config, replay) == checkpoint


def test_retry_preserves_embeddings_and_ceiling(tmp_path: Path) -> None:
    """A failure blocks publication, then only missing calls and dependent work run."""
    store, ref = prepared_project(tmp_path)
    config = fixed_input()
    first = plan_analyze(store, ref, config)
    gateway = _Interruption()
    with pytest.raises(GatewayCallError):
        execute_analyze(store, ref, config, first, transport=gateway)
    assert gateway.history == ["embed"]
    assert len(store.artifacts.list_ids(artifact_type="build-stage-checkpoint")) == 1
    resume = plan_analyze(store, ref, config)
    assert resume.operation_id == first.operation_id and resume.completed_calls == 1
    assert 0 < resume.expected_cost_usd < first.expected_cost_usd
    assert 0 < resume.accounted_usd < resume.ceiling_usd <= first.ceiling_usd
    success = FixtureGateway()
    # A rejected request without a usage receipt consumes the reservation.
    with pytest.raises(GatewayCallError, match="spend ceiling"):
        execute_analyze(store, ref, config, resume, transport=success)
    assert not success.history
    raised = config.model_copy(update={"max_usd": first.ceiling_usd * 2})
    saved = execute_analyze(store, ref, raised, plan_analyze(store, ref, raised), transport=success)
    assert success.history.count("embed") == 1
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


def test_changing_error_mode_reuses_all_embeddings(tmp_path: Path) -> None:
    """Turning off local diagnostics preserves membership without any paid work."""
    store, ref = prepared_project(tmp_path)
    config = fixed_input()
    base = execute_analyze(
        store, ref, config, plan_analyze(store, ref, config), transport=FixtureGateway()
    )
    original = load_analyzed_corpus(store, base)
    options = config.model_copy(update={"errors": "off"})
    gateway = FixtureGateway()
    saved = execute_analyze(
        store, ref, options, plan_analyze(store, ref, options), transport=gateway
    )
    output = load_analyzed_corpus(store, saved)
    assert not gateway.history and not output.report.calls and not output.report.spent_usd
    assert output.report.reused == {"tools.embed": 2}
    assert output.report.assessments == {"disabled": 2}
    assert output.report.families == original.report.families
    assert all(f.statistics is None for f in output.result.families)
    assert all(f.statistics is not None for f in original.result.families)
    assert load_analyzed_corpus(store, base) == original


def test_preflight_and_publication_release_previous_indexes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The lock check and the publication read must each see a single live snapshot."""
    store, upstream = prepared_project(tmp_path)
    options = fixed_input()
    preview = plan_analyze(store, upstream, options)
    snapshots: list[weakref.ReferenceType[PreparedEvidence]] = []
    units: list[weakref.ReferenceType[Corpus]] = []
    load = service.load_prepared_evidence
    build = service.Corpus

    def checked_load(project: ProjectStore, ref: ArtifactInput) -> PreparedEvidence:
        """Verify the previous full index died before reading another copy of the graph."""
        assert all(obj() is None for obj in units)
        assert all(obj() is None for obj in snapshots)
        assert ref == upstream
        evidence = load(project, ref)
        snapshots.append(weakref.ref(evidence))
        return evidence

    def checked_build(evidence: PreparedEvidence) -> Corpus:
        """Keep weak references so the test cannot extend any graph's lifetime."""
        views = build(evidence)
        units.append(weakref.ref(views))
        return views

    for owner in (service, artifacts):
        monkeypatch.setattr(owner, "load_prepared_evidence", checked_load)
        monkeypatch.setattr(owner, "Corpus", checked_build)
    ref = execute_analyze(store, upstream, options, preview, transport=FixtureGateway())
    assert store.artifacts.exists(ref.artifact_id)
    assert len(snapshots) == 3 and units
    assert all(obj() is None for obj in units)


def test_missing_alias_blocks_before_loading_the_graph(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Capability validation must not materialize a large index for an unusable gateway."""
    store, ref = prepared_project(tmp_path)

    def forbidden(project: ProjectStore, upstream: ArtifactInput) -> Never:
        """Fail if any preparation content is loaded."""
        pytest.fail("Unexpected preparation read")

    monkeypatch.setattr(service, "load_prepared_evidence", forbidden)
    with pytest.raises(ValueError, match="gateway|alias"):
        plan_analyze(store, ref, AnalyzeInput())


def test_regroup_cached_vectors_without_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A different family threshold reuses tools without reading a gateway key."""
    store, ref = prepared_project(tmp_path)
    config = fixed_input()
    execute_analyze(
        store, ref, config, plan_analyze(store, ref, config), transport=FixtureGateway()
    )
    monkeypatch.delenv(KEY_ENV)
    changed = config.model_copy(update={"min_family_size": 2, "max_usd": 0.0})
    preview = plan_analyze(store, ref, changed)
    assert not preview.estimates and preview.ceiling_usd == 0
    assert not preview.checkpoint
    result = load_analyzed_corpus(store, execute_analyze(store, ref, changed, preview))
    assert result.report.reused == {"tools.embed": 2}
    assert result.report.exclusions == {"too_few_groups": 2}
    assert not result.report.calls and result.report.spent_usd == 0
    other = config.gateway.model_copy(update={"base_url": "https://other.example/v1"})
    assert (
        plan_analyze(store, ref, config.model_copy(update={"gateway": other})).upper_bound_usd > 0
    )


def test_local_mode_never_indexes_message_histories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Prevent incidental chat rendering or indexing during inventory-only scans."""
    store, ref = prepared_project(tmp_path)
    options = fixed_input()

    def forbid(corpus: Corpus) -> Never:
        """Fail on any attempt to resolve histories."""
        pytest.fail("Unexpected message history index")

    monkeypatch.setattr(Corpus, "messages", property(forbid))
    saved = execute_analyze(
        store, ref, options, plan_analyze(store, ref, options), transport=FixtureGateway()
    )
    assert load_analyzed_corpus(store, saved).report.assigned == 2


def test_each_clustering_choice_is_pinned_and_reuses_vectors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Replay every method combination without buying the same tool vectors twice."""
    store, ref = prepared_project(tmp_path)
    gateway = FixtureGateway()
    config = fixed_input()
    saved = set()
    for tool_method in ("dbscan", "complete_link"):
        for family_method in ("complete_link", "dbscan"):
            inputs = AnalyzeInput.model_validate(
                {
                    **config.model_dump(),
                    "tool_clustering": tool_method,
                    "family_clustering": family_method,
                }
            )
            preview = plan_analyze(store, ref, inputs)
            assert bool(preview.estimates) == (not saved)
            assert not preview.checkpoint
            checkpoint = execute_analyze(store, ref, inputs, preview, transport=gateway)
            result = load_analyzed_corpus(store, checkpoint)
            assert result.binding.policy == inputs.policy and result.report.assigned == 2
            if saved:
                assert result.report.reused == {"tools.embed": 2}
                assert result.report.spent_usd == 0
            assert checkpoint.artifact_id not in saved
            saved.add(checkpoint.artifact_id)
            monkeypatch.delenv(KEY_ENV, raising=False)
    assert gateway.history == ["embed", "embed"]
