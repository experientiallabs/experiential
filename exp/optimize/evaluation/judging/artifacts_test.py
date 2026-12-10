"""Tests for immutable manual judge evidence writers."""

from __future__ import annotations

from contextlib import nullcontext
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import pytest

from exp.common.core.artifacts import ArtifactInput, canonical_json_bytes
from exp.common.judging.provenance import read_artifact_json
from exp.common.models import ModelSnapshot
from exp.common.rollouts import RolloutArtifact
from exp.common.traces import Trace
from exp.optimize.evaluation.judging.artifacts import load_build_review, write_production_rollout
from exp.optimize.evaluation.judging.contracts import ManualJudgeError
from exp.optimize.evaluation.judging.service import prepare_manual_judge_calibration
from exp.optimize.evaluation.judging.service_test import _built_store, _model, _setup
from exp.simulation.build import _build_review_id

_TIME = datetime(2026, 8, 13, tzinfo=UTC)
_DIGEST = "b" * 64


def _provider_free(trace: Trace) -> Trace:
    """Return the same trace with every recorded model identity removed.

    Args:
        trace: Real normalized trace with captured model identity.

    Returns:
        Trace whose spans record no provider or model, as public exports do.
    """
    return trace.model_copy(
        update={"spans": tuple(span.model_copy(update={"model": None}) for span in trace.spans)}
    )


def test_provider_free_trace_needs_an_explicit_allowance(tmp_path: Path) -> None:
    """Refuse a source trace with no model identity unless the caller states it is allowed.

    Raises:
        AssertionError: A provider-free trace is silently given a fabricated identity.
    """
    store = _built_store(tmp_path)
    setup = _setup(store)
    plan = prepare_manual_judge_calibration(store, sample_size=3)
    task = plan.tasks[0]
    trace = _provider_free(plan.traces[0])

    with pytest.raises(ManualJudgeError, match="no recorded model identity"):
        write_production_rollout(store, setup, task, trace, _TIME, "test-revision")

    pointer = write_production_rollout(
        store,
        setup,
        task,
        trace,
        _TIME,
        "test-revision",
        allow_provider_free_source=True,
    )
    rollout, _pointer = read_artifact_json(
        store,
        artifact_id=pointer.artifact_id,
        expected_artifact_type="rollout",
        relative_path="rollout.json",
        model_type=RolloutArtifact,
    )

    assert rollout.candidate is None
    assert rollout.provider_free_source is not None
    assert rollout.provider_free_source.checked_span_count == len(trace.spans)
    assert setup.judge_model.model_id not in rollout.model_dump_json()


def test_recorded_model_identity_is_preserved_over_the_allowance(tmp_path: Path) -> None:
    """A trace that records its generator keeps that exact identity, not provider-free evidence."""
    store = _built_store(tmp_path)
    setup = _setup(store)
    plan = prepare_manual_judge_calibration(store, sample_size=3)
    pointer = write_production_rollout(
        store,
        setup,
        plan.tasks[0],
        plan.traces[0],
        _TIME,
        "test-revision",
        allow_provider_free_source=True,
    )
    rollout, _pointer = read_artifact_json(
        store,
        artifact_id=pointer.artifact_id,
        expected_artifact_type="rollout",
        relative_path="rollout.json",
        model_type=RolloutArtifact,
    )

    assert rollout.provider_free_source is None
    assert rollout.candidate is not None


def test_attribution_still_requires_both_candidate_and_attribution_input(tmp_path: Path) -> None:
    """Attributed production evidence stays strict about paired exact candidate provenance.

    Raises:
        AssertionError: Attribution accepts a missing candidate or a missing artifact pointer.
    """
    store = _built_store(tmp_path)
    setup = _setup(store)
    plan = prepare_manual_judge_calibration(store, sample_size=3)
    task = plan.tasks[0]
    trace = _provider_free(plan.traces[0])
    attribution = ArtifactInput(artifact_id="attribution-1", sha256=_DIGEST)
    candidate: ModelSnapshot = _model()

    with pytest.raises(ManualJudgeError, match="require both candidate and attribution input"):
        write_production_rollout(
            store,
            setup,
            task,
            trace,
            _TIME,
            "test-revision",
            attribution_input=attribution,
            allow_provider_free_source=True,
        )
    with pytest.raises(ManualJudgeError, match="require both candidate and attribution input"):
        write_production_rollout(
            store,
            setup,
            task,
            trace,
            _TIME,
            "test-revision",
            attributed_candidate=candidate,
            allow_provider_free_source=True,
        )


@pytest.mark.parametrize("omit_optional_fields", [False, True])
def test_production_evidence_replays_across_package_revisions_without_rewriting(
    tmp_path: Path,
    omit_optional_fields: bool,
) -> None:
    """A new judge reuses identical trace evidence while changed evidence stays an error."""
    store = _built_store(tmp_path)
    setup = _setup(store)
    plan = prepare_manual_judge_calibration(store, sample_size=1)
    task, trace = plan.tasks[0], plan.traces[0]
    legacy = (
        patch(
            "exp.optimize.evaluation.judging.artifacts.canonical_json_bytes",
            side_effect=lambda value: canonical_json_bytes(
                value.model_dump(mode="json", exclude_none=True)
            ),
        )
        if omit_optional_fields
        else nullcontext()
    )
    with legacy:
        first = write_production_rollout(store, setup, task, trace, _TIME, "old-package")
    before = store.artifacts.read_bytes(first.artifact_id, "rollout.json")
    replay = write_production_rollout(store, setup, task, trace, _TIME, "new-package")
    assert replay == first
    assert store.artifacts.read_bytes(first.artifact_id, "rollout.json") == before
    changed = (
        RolloutArtifact.model_validate_json(before)
        .spans[0]
        .model_copy(update={"payload": {"changed": True}})
    )
    with patch("exp.optimize.evaluation.judging.artifacts._rollout_span", return_value=changed):
        with pytest.raises(ManualJudgeError, match="conflicts"):
            write_production_rollout(store, setup, task, trace, _TIME, "new-package")


def test_a_build_grouped_under_an_earlier_descriptor_version_refuses_with_the_remedy(
    tmp_path: Path,
) -> None:
    """Judging never reuses a build whose lineages this version would group differently."""
    store = _built_store(tmp_path)
    review = store.read_review()
    assert isinstance(review, dict) and isinstance(review["build_review"], dict)
    binding = {**review["build_review"], "descriptor_embedder": "hashing-descriptor-v1"}
    binding.pop("readiness_id")
    earlier = {**binding, "readiness_id": _build_review_id(binding)}
    store.write_review({**review, "build_review": earlier})

    with pytest.raises(ManualJudgeError, match="under hashing-descriptor-v1.*run exp build"):
        load_build_review(store)
