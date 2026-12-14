"""Read-only evidence checks for selecting a frozen gateway routing policy."""

from __future__ import annotations

import math
from typing import Literal

from pydantic import Field, field_validator, model_validator

from exp.common.core.artifacts import (
    ArtifactEnvelope,
    ArtifactId,
    ArtifactInput,
    ContractModel,
    Sha256,
    StructuredFailure,
    envelope_matches_manifest,
    sha256_bytes,
    validate_artifact_file_path,
)
from exp.common.models import ModelAlias, ModelSnapshot, NumericMeasurement, RoutedCandidateSnapshot
from exp.common.project import ArtifactCorruptionError, ArtifactStore, artifact_input


class EvaluationEvidenceError(ValueError):
    """Frozen routing evidence is invalid or incomplete."""


class EvaluationProtocol(ContractModel):
    """Exact identity and pricing provenance for one class of evidence rows.

    Attributes:
        protocol_id: Identity referenced by evidence rows.
        evidence_source: Origin of the recorded observations.
        agent_id: Agent identity bound to the measurements.
        simulator_id: Environment identity recorded by the source.
        world_model: Exact predictor snapshot for world-model evidence only.
        simulator_prompt_id: Required prompt identity for world-model evidence only.
        rubric_id: Scoring criteria referenced by the source.
        judge_calibration_id: Calibration identity recorded with those criteria.
        pricing_snapshot_id: Frozen prices for the source.
    """

    protocol_id: ArtifactId
    evidence_source: Literal["world_model", "sandbox", "production"]
    agent_id: str = Field(min_length=1, max_length=256)
    simulator_id: str = Field(min_length=1, max_length=256)
    world_model: ModelSnapshot | None = None
    simulator_prompt_id: str | None = Field(default=None, max_length=256)
    rubric_id: ArtifactId
    judge_calibration_id: ArtifactId
    pricing_snapshot_id: ArtifactId

    @model_validator(mode="after")
    def _require_source_specific_identity(self) -> EvaluationProtocol:
        """Bind predictor metadata only to evidence recorded with a world model."""
        if self.evidence_source == "world_model":
            if self.world_model is None or self.simulator_prompt_id is None:
                raise ValueError("world-model protocols require world-model and prompt identities")
        elif self.world_model is not None or self.simulator_prompt_id is not None:
            raise ValueError("sandbox and production protocols must not name world-model identity")
        return self


class EvaluationRow(ContractModel):
    """One sparse, explicit task, candidate, and repeat measurement.

    Attributes:
        cell_id: Unique coordinate within the saved plan.
        task_id: Task represented by the row.
        candidate_alias: Gateway candidate to which this observation belongs.
        repeat: Nonnegative repeat index.
        protocol_id: Measurement protocol reference.
        source_run_id: Optional source run identifier.
        purpose: Source partition or comparison purpose.
        status: Observed, scored, failed, incomplete or unrun disposition.
        rollout_id: Source execution reference when available.
        judgment_id: Scoring record reference when available.
        score: Optional finite score from zero to one.
        candidate_cost_usd: Recorded candidate spend if available.
        candidate_latency_seconds: Recorded candidate latency if available.
        world_model_cost_usd: Recorded predictor spend if available.
        retrieval_cost_usd: Recorded retrieval spend if available.
        sandbox_cost_usd: Recorded sandbox spend if available.
        orchestration_cost_usd: Recorded orchestration spend if available.
        judge_cost_usd: Recorded scoring spend if available.
        error: Failure details for unsuccessful evidence.
    """

    cell_id: ArtifactId
    task_id: ArtifactId
    candidate_alias: ModelAlias
    repeat: int = Field(ge=0)
    protocol_id: ArtifactId
    source_run_id: str | None = Field(default=None, max_length=512)
    purpose: Literal["fit", "held_out", "fidelity"]
    status: Literal["observed", "completed", "failed", "incomplete", "not_run"]
    rollout_id: ArtifactId | None = None
    judgment_id: ArtifactId | None = None
    score: float | None = Field(default=None, ge=0, le=1)
    candidate_cost_usd: NumericMeasurement | None = None
    candidate_latency_seconds: NumericMeasurement | None = None
    world_model_cost_usd: NumericMeasurement | None = None
    retrieval_cost_usd: NumericMeasurement | None = None
    sandbox_cost_usd: NumericMeasurement | None = None
    orchestration_cost_usd: NumericMeasurement | None = None
    judge_cost_usd: NumericMeasurement | None = None
    error: StructuredFailure | None = None

    @field_validator("score")
    @classmethod
    def _require_finite_score(cls, value: float | None) -> float | None:
        """Reject nonfinite scores before comparing candidates."""
        if value is not None and not math.isfinite(value):
            raise ValueError("evaluation scores must be finite")
        return value

    @model_validator(mode="after")
    def _require_status_consistency(self) -> EvaluationRow:
        """Require status-specific evidence and economics fields to remain consistent.

        Returns:
            The validated row when its status agrees with every execution field.

        Raises:
            ValueError: Required evidence is absent or forbidden evidence is present.
        """
        if self.status == "failed" and self.error is None:
            raise ValueError("failed evaluation rows require a structured error")
        if self.status != "failed" and self.error is not None:
            raise ValueError("only failed evaluation rows may contain a structured error")
        if self.status in {"completed", "observed"} and self.rollout_id is None:
            raise ValueError("completed and observed rows require a rollout_id")
        if self.status != "not_run" and self.source_run_id is None:
            raise ValueError("started evaluation rows require a source_run_id")
        if (self.judgment_id is None) != (self.score is None):
            raise ValueError("evaluation scores and judgment IDs must be set together")
        if self.status in {"failed", "incomplete"} and (
            self.judgment_id is not None or self.score is not None
        ):
            raise ValueError(
                "failed or incomplete evaluation rows must not contain a judgment or score"
            )
        if self.status == "not_run":
            mutable_fields = (
                self.rollout_id,
                self.judgment_id,
                self.score,
                self.error,
                self.source_run_id,
                self.candidate_cost_usd,
                self.candidate_latency_seconds,
                self.world_model_cost_usd,
                self.retrieval_cost_usd,
                self.sandbox_cost_usd,
                self.orchestration_cost_usd,
                self.judge_cost_usd,
            )
            if any(value is not None for value in mutable_fields):
                raise ValueError("not-run rows must not contain execution evidence")
        return self


class EvaluationDatasetManifest(ArtifactEnvelope):
    """A frozen manifest for sparse JSONL evaluation rows.

    Attributes:
        evaluation_id: Exact evidence artifact identifier.
        evaluation_plan_id: Source plan identifier.
        evaluation_plan_sha256: Digest of the source plan manifest.
        task_set_id: Immutable task source.
        fit_task_ids: Ordered tasks represented by the routing bank.
        held_out_task_ids: Protected tasks, empty for a bank used by the gateway.
        candidate_snapshots: Ordered candidate identities.
        protocols: Measurement protocols referenced by the rows.
        rows_path: Relative path of the evidence file.
        rows_sha256: Digest of that file's bytes.
    """

    evaluation_id: ArtifactId
    evaluation_plan_id: ArtifactId
    evaluation_plan_sha256: Sha256
    task_set_id: ArtifactId
    fit_task_ids: tuple[ArtifactId, ...]
    held_out_task_ids: tuple[ArtifactId, ...]
    candidate_snapshots: tuple[RoutedCandidateSnapshot, ...]
    protocols: tuple[EvaluationProtocol, ...]
    rows_path: str = Field(min_length=1)
    rows_sha256: Sha256

    @field_validator("rows_path")
    @classmethod
    def _require_safe_rows_path(cls, value: str) -> str:
        """Keep the rows file under its artifact directory."""
        return validate_artifact_file_path(value).as_posix()

    @model_validator(mode="after")
    def _require_consistent_dataset_scope(self) -> EvaluationDatasetManifest:
        """Require disjoint task partitions and unique candidates and protocols."""
        fit_task_ids = set(self.fit_task_ids)
        held_out_task_ids = set(self.held_out_task_ids)
        if len(fit_task_ids) != len(self.fit_task_ids):
            raise ValueError("evaluation manifest fit task IDs must not repeat")
        if len(held_out_task_ids) != len(self.held_out_task_ids):
            raise ValueError("evaluation manifest held-out task IDs must not repeat")
        if fit_task_ids.intersection(held_out_task_ids):
            raise ValueError("evaluation manifest fit and held-out task IDs must be disjoint")
        candidate_aliases = tuple(candidate.alias for candidate in self.candidate_snapshots)
        if not candidate_aliases or len(set(candidate_aliases)) != len(candidate_aliases):
            raise ValueError("evaluation manifest candidate aliases must be non-empty and unique")
        protocol_ids = tuple(protocol.protocol_id for protocol in self.protocols)
        if not protocol_ids or len(set(protocol_ids)) != len(protocol_ids):
            raise ValueError("evaluation manifest protocol IDs must be non-empty and unique")
        return self


class EvaluationDataset(ContractModel):
    """A materialized sparse dataset with a frozen manifest and explicit missing cells.

    Attributes:
        manifest: Frozen dimensions and file identity.
        rows: Records validated against the manifest.
    """

    manifest: EvaluationDatasetManifest
    rows: tuple[EvaluationRow, ...]

    @field_validator("rows")
    @classmethod
    def _require_unique_rows(cls, value: tuple[EvaluationRow, ...]) -> tuple[EvaluationRow, ...]:
        """Reject duplicate measurements for one cell."""
        cell_ids = tuple(row.cell_id for row in value)
        if len(set(cell_ids)) != len(cell_ids):
            raise ValueError("evaluation datasets must not repeat a cell ID")
        return value

    @model_validator(mode="after")
    def _require_rows_to_match_manifest_scope(self) -> EvaluationDataset:
        """Verify task, protocol and candidate membership for every row."""
        fit_task_ids = set(self.manifest.fit_task_ids)
        held_out_task_ids = set(self.manifest.held_out_task_ids)
        candidate_aliases = {candidate.alias for candidate in self.manifest.candidate_snapshots}
        protocol_ids = {protocol.protocol_id for protocol in self.manifest.protocols}
        for row in self.rows:
            if row.task_id not in fit_task_ids.union(held_out_task_ids):
                raise ValueError(f"evaluation row {row.cell_id} names a task outside the manifest")
            if row.candidate_alias not in candidate_aliases:
                raise ValueError(
                    f"evaluation row {row.cell_id} names a candidate outside the manifest"
                )
            if row.protocol_id not in protocol_ids:
                raise ValueError(
                    f"evaluation row {row.cell_id} names a protocol outside the manifest"
                )
            if row.purpose == "held_out" and row.task_id not in held_out_task_ids:
                raise ValueError("held-out evaluation rows must name held-out tasks")
            if row.purpose in {"fit", "fidelity"} and row.task_id not in fit_task_ids:
                raise ValueError("fit and fidelity evaluation rows must name fit tasks")
        return self


class EvaluationCell(ContractModel):
    """One explicit task, candidate, and repeat cell in a frozen evaluation plan.

    Attributes:
        cell_id: Unique coordinate in the pinned plan.
        task_id: Task identity.
        candidate_alias: Candidate alias in that plan.
        repeat: Zero-based repeat index.
        purpose: Recorded use of the cell.
        execution: How the source obtained the observation.
        observed_rollout_id: Required source reference for observed cells only.
        comparison_observed_cell_id: Reference cell for fidelity comparisons only.
    """

    cell_id: ArtifactId
    task_id: ArtifactId
    candidate_alias: ModelAlias
    repeat: int = Field(ge=0)
    purpose: Literal["fit", "held_out", "fidelity"]
    execution: Literal["observed", "simulate"]
    observed_rollout_id: ArtifactId | None = None
    comparison_observed_cell_id: ArtifactId | None = None

    @model_validator(mode="after")
    def _require_explicit_evidence_shape(self) -> EvaluationCell:
        """Validate the evidence references required by this cell's execution mode.

        Returns:
            The validated evaluation cell.

        Raises:
            ValueError: The execution mode and evidence references disagree.
        """
        if self.execution == "observed" and self.observed_rollout_id is None:
            raise ValueError("observed evaluation cells require observed_rollout_id")
        if self.execution == "simulate" and self.observed_rollout_id is not None:
            raise ValueError("simulated evaluation cells must not name an observed rollout")
        if self.purpose == "fidelity":
            if self.execution != "simulate" or self.comparison_observed_cell_id is None:
                raise ValueError("fidelity cells must simulate against an observed comparison cell")
        elif self.comparison_observed_cell_id is not None:
            raise ValueError("only fidelity cells may name a comparison observed cell")
        return self


class EvaluationPlan(ArtifactEnvelope):
    """A frozen sparse plan that names every observed and simulated evaluation cell.

    Attributes:
        plan_id: Immutable plan identity pinned by the routing policy.
        task_set_id: Exact task source.
        candidate_snapshots: Unique ordered model identities.
        pricing_snapshot_id: Frozen pricing record.
        pricing_snapshot_sha256: Digest of the pricing manifest.
        fidelity_protocol_sha256: Required only for plans containing comparison cells.
        cells: Unique observations covered by the plan.
    """

    plan_id: ArtifactId
    task_set_id: ArtifactId
    candidate_snapshots: tuple[RoutedCandidateSnapshot, ...]
    pricing_snapshot_id: ArtifactId
    pricing_snapshot_sha256: Sha256
    fidelity_protocol_sha256: Sha256 | None = None
    cells: tuple[EvaluationCell, ...]

    @field_validator("candidate_snapshots")
    @classmethod
    def _require_unique_candidates(
        cls, value: tuple[RoutedCandidateSnapshot, ...]
    ) -> tuple[RoutedCandidateSnapshot, ...]:
        """Require a nonempty candidate sequence with unique aliases.

        Args:
            value: Candidate snapshots in plan order.

        Returns:
            The validated candidate snapshots.

        Raises:
            ValueError: The sequence is empty or repeats an alias.
        """
        aliases = tuple(candidate.alias for candidate in value)
        if not aliases:
            raise ValueError("an evaluation plan needs at least one candidate")
        if len(set(aliases)) != len(aliases):
            raise ValueError("evaluation plan candidate aliases must be unique")
        return value

    @field_validator("cells")
    @classmethod
    def _require_unique_cells(cls, value: tuple[EvaluationCell, ...]) -> tuple[EvaluationCell, ...]:
        """Require a nonempty cell sequence with unique cell identities.

        Args:
            value: Evaluation cells in plan order.

        Returns:
            The validated evaluation cells.

        Raises:
            ValueError: The sequence is empty or repeats a cell identity.
        """
        cell_ids = tuple(cell.cell_id for cell in value)
        if not cell_ids:
            raise ValueError("an evaluation plan needs at least one cell")
        if len(set(cell_ids)) != len(cell_ids):
            raise ValueError("evaluation plan cell IDs must be unique")
        return value

    @model_validator(mode="after")
    def _require_consistent_cell_references(self) -> EvaluationPlan:
        """Validate candidate scope, unique coordinates, and fidelity comparisons.

        Returns:
            The validated evaluation plan.

        Raises:
            ValueError: A cell falls outside the plan scope or has invalid references.
        """
        fidelity_cells = tuple(cell for cell in self.cells if cell.purpose == "fidelity")
        if bool(fidelity_cells) != (self.fidelity_protocol_sha256 is not None):
            raise ValueError("fidelity cells and protocol identity must be present together")
        candidate_aliases = {candidate.alias for candidate in self.candidate_snapshots}
        cells_by_id = {cell.cell_id: cell for cell in self.cells}
        planned_cell_keys: set[tuple[ArtifactId, ModelAlias, int, str]] = set()
        for cell in self.cells:
            if cell.candidate_alias not in candidate_aliases:
                raise ValueError(
                    f"evaluation cell {cell.cell_id} names a candidate outside the plan snapshots"
                )
            cell_key = (cell.task_id, cell.candidate_alias, cell.repeat, cell.purpose)
            if cell_key in planned_cell_keys:
                raise ValueError(
                    "evaluation plan must not repeat a task, candidate, repeat, and purpose cell"
                )
            planned_cell_keys.add(cell_key)
            if cell.purpose != "fidelity":
                continue
            comparison = cells_by_id.get(cell.comparison_observed_cell_id)
            if comparison is None or comparison.execution != "observed":
                raise ValueError("fidelity cells must reference an observed cell in the same plan")
            if comparison.purpose != "fit":
                raise ValueError("fidelity cells must compare against observed fit evidence")
            if (comparison.task_id, comparison.candidate_alias, comparison.repeat) != (
                cell.task_id,
                cell.candidate_alias,
                cell.repeat,
            ):
                raise ValueError(
                    "fidelity cells must preserve the compared task, candidate, and repeat"
                )
        return self


def load_evaluation_dataset(store: ArtifactStore, evaluation_id: ArtifactId) -> EvaluationDataset:
    """Load and verify one immutable sparse evaluation dataset.

    Args:
        store: Project-local immutable artifact store.
        evaluation_id: Completed evaluation artifact identity.

    Returns:
        Parsed manifest and every ordered sparse row.

    Raises:
        EvaluationEvidenceError: The artifact, manifest, rows, or digest is invalid.
    """
    try:
        stored = store.read(evaluation_id)
        if stored.manifest.artifact_type != "evaluation":
            raise EvaluationEvidenceError(f"artifact {evaluation_id} is not an evaluation")
        manifest = EvaluationDatasetManifest.model_validate_json(
            store.read_bytes(evaluation_id, "evaluation.json")
        )
        if not envelope_matches_manifest(manifest, stored.manifest):
            raise EvaluationEvidenceError(
                "evaluation data envelope differs from its artifact manifest"
            )
        rows_payload = store.read_bytes(evaluation_id, manifest.rows_path)
        if sha256_bytes(rows_payload) != manifest.rows_sha256:
            raise EvaluationEvidenceError("evaluation rows digest does not match its manifest")
        rows = tuple(
            EvaluationRow.model_validate_json(line)
            for line in rows_payload.decode("utf-8").splitlines()
            if line
        )
    except (ArtifactCorruptionError, UnicodeDecodeError, ValueError) as exc:
        if isinstance(exc, EvaluationEvidenceError):
            raise
        raise EvaluationEvidenceError(
            f"evaluation artifact is unavailable or invalid: {evaluation_id}"
        ) from exc
    if manifest.evaluation_id != evaluation_id:
        raise EvaluationEvidenceError("evaluation record does not match its artifact identity")
    return EvaluationDataset(manifest=manifest, rows=rows)


def read_evaluation_plan(
    store: ArtifactStore, artifact_id: ArtifactId
) -> tuple[EvaluationPlan, ArtifactInput]:
    """Verify the input plan pinned by the routing policy before activation."""
    stored = store.read(artifact_id)
    if stored.manifest.artifact_type != "evaluation-plan":
        raise EvaluationEvidenceError(f"artifact {artifact_id} must be an evaluation plan")
    plan = EvaluationPlan.model_validate_json(store.read_bytes(artifact_id, "plan.json"))
    if plan.plan_id != artifact_id or not envelope_matches_manifest(plan, stored.manifest):
        raise EvaluationEvidenceError("router plan differs from its artifact manifest")
    return plan, artifact_input(stored.manifest)
