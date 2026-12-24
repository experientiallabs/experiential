"""Tests for explicit sparse router and fidelity measurement plans."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from exp.common.core.artifacts import FailureCode, StructuredFailure
from exp.common.models import BillingSource, ModelSnapshot, RoutedCandidateSnapshot
from exp.common.routing.evidence import (
    EvaluationCell,
    EvaluationDataset,
    EvaluationDatasetManifest,
    EvaluationPlan,
    EvaluationProtocol,
    EvaluationRow,
)

_DIGEST = "a" * 64


def _candidate() -> RoutedCandidateSnapshot:
    """Create one frozen candidate snapshot."""
    return RoutedCandidateSnapshot(
        alias="candidate-economy",
        model=ModelSnapshot(
            billing_source=BillingSource.CUSTOMER_MANAGED,
            provider="openai",
            model_id="gpt-5.4-mini",
            capabilities_sha256=_DIGEST,
            connection_sha256=_DIGEST,
        ),
    )


def test_evaluation_cells_reject_implicit_or_inconsistent_evidence() -> None:
    """A plan cannot hide a missing observed rollout or misuse fidelity comparisons."""
    with pytest.raises(ValidationError, match="require observed_rollout_id"):
        EvaluationCell(
            cell_id="cell-observed-1",
            task_id="task-1",
            candidate_alias="candidate-economy",
            repeat=0,
            purpose="fit",
            execution="observed",
        )
    with pytest.raises(ValidationError, match="fidelity cells"):
        EvaluationCell(
            cell_id="cell-fidelity-1",
            task_id="task-1",
            candidate_alias="candidate-economy",
            repeat=0,
            purpose="fidelity",
            execution="simulate",
        )
    observed = EvaluationCell(
        cell_id="cell-observed-1",
        task_id="task-1",
        candidate_alias="candidate-economy",
        repeat=0,
        purpose="fit",
        execution="observed",
        observed_rollout_id="rollout-observed-1",
    )
    mismatched_fidelity = EvaluationCell(
        cell_id="cell-fidelity-1",
        task_id="task-2",
        candidate_alias="candidate-economy",
        repeat=0,
        purpose="fidelity",
        execution="simulate",
        comparison_observed_cell_id=observed.cell_id,
    )
    with pytest.raises(ValidationError, match="preserve the compared"):
        EvaluationPlan(
            schema_version=4,
            created_at=datetime(2026, 8, 11, tzinfo=UTC),
            code_revision="e7aad17",
            plan_id="plan-v1",
            task_set_id="task-set-v1",
            candidate_snapshots=(_candidate(),),
            pricing_snapshot_id="pricing-v1",
            pricing_snapshot_sha256=_DIGEST,
            fidelity_protocol_sha256=_DIGEST,
            cells=(observed, mismatched_fidelity),
        )
    with pytest.raises(ValidationError, match="outside the plan snapshots"):
        EvaluationPlan(
            schema_version=2,
            created_at=datetime(2026, 8, 11, tzinfo=UTC),
            code_revision="e7aad17",
            plan_id="plan-v1",
            task_set_id="task-set-v1",
            candidate_snapshots=(_candidate(),),
            pricing_snapshot_id="pricing-v1",
            pricing_snapshot_sha256=_DIGEST,
            cells=(
                EvaluationCell(
                    cell_id="cell-unknown-candidate",
                    task_id="task-1",
                    candidate_alias="candidate-unknown",
                    repeat=0,
                    purpose="fit",
                    execution="simulate",
                ),
            ),
        )


def test_fidelity_cells_and_protocol_identity_are_one_measurement_scope() -> None:
    """Fidelity cells require protocol provenance without a threshold or decision artifact."""
    observed = EvaluationCell(
        cell_id="cell-observed-1",
        task_id="task-1",
        candidate_alias="candidate-economy",
        repeat=0,
        purpose="fit",
        execution="observed",
        observed_rollout_id="rollout-observed-1",
    )
    fidelity = EvaluationCell(
        cell_id="cell-fidelity-1",
        task_id="task-1",
        candidate_alias="candidate-economy",
        repeat=0,
        purpose="fidelity",
        execution="simulate",
        comparison_observed_cell_id=observed.cell_id,
    )
    with pytest.raises(ValidationError, match="protocol identity"):
        EvaluationPlan(
            schema_version=4,
            created_at=datetime(2026, 8, 11, tzinfo=UTC),
            code_revision="e7aad17",
            plan_id="plan-v1",
            task_set_id="task-set-v1",
            candidate_snapshots=(_candidate(),),
            pricing_snapshot_id="pricing-v1",
            pricing_snapshot_sha256=_DIGEST,
            cells=(observed, fidelity),
        )
    with pytest.raises(ValidationError, match="protocol identity"):
        EvaluationPlan(
            schema_version=4,
            created_at=datetime(2026, 8, 11, tzinfo=UTC),
            code_revision="e7aad17",
            plan_id="plan-v1",
            task_set_id="task-set-v1",
            candidate_snapshots=(_candidate(),),
            pricing_snapshot_id="pricing-v1",
            pricing_snapshot_sha256=_DIGEST,
            fidelity_protocol_sha256=_DIGEST,
            cells=(observed,),
        )


def _row() -> EvaluationRow:
    """Create a complete scored source record."""
    return EvaluationRow(
        cell_id="cell-1",
        task_id="task-1",
        candidate_alias="candidate-economy",
        repeat=0,
        protocol_id="protocol-1",
        source_run_id="run-1",
        purpose="fit",
        status="completed",
        rollout_id="rollout-1",
        judgment_id="judgment-1",
        score=0.8,
    )


def _manifest() -> EvaluationDatasetManifest:
    """Describe both partitions for a single candidate."""
    created_at = datetime(2026, 8, 11, tzinfo=UTC)
    candidate = RoutedCandidateSnapshot(
        alias="candidate-economy",
        model=ModelSnapshot(
            billing_source=BillingSource.CUSTOMER_MANAGED,
            provider="openai",
            model_id="gpt-5.4-mini",
            capabilities_sha256=_DIGEST,
            connection_sha256=_DIGEST,
        ),
    )
    protocol = EvaluationProtocol(
        protocol_id="protocol-1",
        evidence_source="world_model",
        agent_id="customer-agent",
        simulator_id="world-model-v1",
        world_model=ModelSnapshot(
            billing_source=BillingSource.CUSTOMER_MANAGED,
            provider="openai",
            model_id="gpt-5.4-mini",
            capabilities_sha256=_DIGEST,
            connection_sha256=_DIGEST,
        ),
        simulator_prompt_id="world-model-prompt-v1",
        rubric_id="rubric-1",
        judge_calibration_id="calibration-1",
        pricing_snapshot_id="pricing-1",
    )
    return EvaluationDatasetManifest(
        schema_version=1,
        created_at=created_at,
        code_revision="e7aad17",
        evaluation_id="evaluation-1",
        evaluation_plan_id="plan-1",
        evaluation_plan_sha256=_DIGEST,
        task_set_id="task-set-1",
        fit_task_ids=("task-1",),
        held_out_task_ids=("task-2",),
        candidate_snapshots=(candidate,),
        protocols=(protocol,),
        rows_path="rows.jsonl",
        rows_sha256=_DIGEST,
    )


def test_rows_keep_failures_and_reject_duplicate_or_missing_evidence() -> None:
    """Failed and not-run cells stay explicit while completed evidence cannot disappear."""
    failed = EvaluationRow(
        cell_id="cell-failed-1",
        task_id="task-1",
        candidate_alias="candidate-economy",
        repeat=0,
        protocol_id="protocol-1",
        source_run_id="run-1",
        purpose="fit",
        status="failed",
        error=StructuredFailure(
            code=FailureCode.TIMEOUT,
            message="candidate timed out",
            retryable=True,
        ),
    )
    assert failed.rollout_id is None
    with pytest.raises(ValidationError, match="require a rollout_id"):
        EvaluationRow(
            cell_id="cell-completed-1",
            task_id="task-1",
            candidate_alias="candidate-economy",
            repeat=0,
            protocol_id="protocol-1",
            purpose="fit",
            status="completed",
        )
    with pytest.raises(ValidationError, match="repeat a cell ID"):
        EvaluationDataset(manifest=_manifest(), rows=(_row(), _row()))
    with pytest.raises(ValidationError, match="started evaluation rows require a source_run_id"):
        EvaluationRow.model_validate({**_row().model_dump(), "source_run_id": None})
