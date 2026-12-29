"""Plan, publish and load task-independent LLM simulator definitions."""

from __future__ import annotations

import math
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import ClassVar

from exp.build.analyze.artifacts import load_analysis
from exp.build.base.contracts import BuildStage, StagePlan
from exp.build.base.parallel import ordered_map
from exp.build.base.publication import completed_result, load_result, output_id, publish_result
from exp.build.ground.construction import Candidate
from exp.build.ground.contracts import (
    EnvironmentSet,
    FamilyPreview,
    GroundBinding,
    Grounding,
    GroundInput,
    GroundPlan,
    GroundPreview,
    GroundReport,
)
from exp.build.ground.reader import (
    GroundingSnapshot,
    candidates,
    report_for,
    select_families,
    set_reference,
)
from exp.build.ground.review import (
    Attempt,
    Receipt,
    decide_family,
    expected_replay_usd,
    plan_replays,
    replay_once,
)
from exp.common.core.artifacts import ArtifactInput, canonical_json_bytes
from exp.common.core.locks import file_write_lock
from exp.common.project import ProjectStore
from exp.common.project.records import ProjectRecords
from exp.common.release_revision import installed_execution_revision
from exp.runtime.models.gateway import (
    GatewayModel,
    GatewaySession,
    GatewaySettings,
    ModelKind,
    read_gateway_spend,
)
from exp.runtime.models.gateway_local import local_gateway_settings
from exp.runtime.transport.contracts import JsonHttpTransport

_STAGE = BuildStage.GROUND


@dataclass(frozen=True)
class _Work:
    """Exact local plan with private inputs retained only during execution.

    Attributes:
        preview: Public scope, identity and allowance.
        binding: Immutable semantic settings.
        gateway: Resolved Experiential deployment pins.
        ledger: Cumulative operation budget.
        records: Exact replay receipts shared across operations.
        items: Deterministic candidates with pending or reusable replay probes.
    """

    preview: GroundPreview
    binding: GroundBinding
    gateway: GatewaySettings
    ledger: Path
    records: ProjectRecords
    items: tuple[tuple[Candidate, tuple[Attempt, ...]], ...]


def load_grounding(store: ProjectStore, reference: ArtifactInput) -> Grounding:
    """Open one verified world set and its supported sampling inputs.

    Args:
        store: Authorized project with the saved dependencies.
        reference: Exact completed ground checkpoint.

    Returns:
        An in-memory snapshot with independent private member and world views.

    Raises:
        ValueError: A dependency changed or a world differs from its bound evidence.
    """
    output = load_result(store, reference, _STAGE, EnvironmentSet)
    return GroundingSnapshot(reference, output, load_analysis(store, output.inputs[0]))


def load_ground_diagnostics(store: ProjectStore, operation: str) -> GroundReport:
    """Inspect the content-free report from a run with no usable simulators.

    Args:
        store: Project containing the previously attempted operation.
        operation: Output ID reported by the failed run.

    Returns:
        Recorded costs and dispositions without a consumable checkpoint.

    Raises:
        ValueError: No failed run with this identity exists.
    """
    raw = ProjectRecords(store.paths.root, store.paths.project_id, "ground-diagnostics").read(
        operation
    )
    if raw is None:
        raise ValueError("No grounding diagnostics. Select the ID of a failed grounding run.")
    return EnvironmentSet.model_validate_json(raw).report


def _resolve_gateway(
    store: ProjectStore, inputs: GroundInput
) -> tuple[GatewaySettings, GatewayModel | None]:
    """Check static model and pricing requirements before earlier stages can spend."""
    gateway = inputs.gateway
    alias = inputs.simulator_model
    enabled = inputs.review_mode != "disabled"
    if enabled and not gateway.models:
        aliases: dict[str, ModelKind] = {alias: "chat"}
        gateway = local_gateway_settings(store.paths.root, gateway, aliases)
    model = gateway.require(alias, "chat") if enabled or gateway.models else None
    if enabled and model is not None:
        model.bound_usd()
    return gateway, model


def _plan(store: ProjectStore, upstream: ArtifactInput, inputs: GroundInput) -> _Work:
    """Bind local evidence, selected revisions, replay cache and cumulative spend."""
    analysis = load_analysis(store, upstream)
    families = select_families(analysis, inputs.family_ids)
    gateway, model = _resolve_gateway(store, inputs)
    enabled = inputs.review_mode != "disabled"
    binding = GroundBinding(
        families=families,
        simulator_model=inputs.simulator_model,
        model_revision=model.identity if model else None,
        seed=inputs.seed,
        review_mode=inputs.review_mode,
        gateway_sha256=gateway.fingerprint if enabled else None,
    )
    key = output_id(_STAGE, upstream, binding)
    checkpoint = completed_result(store, _STAGE, upstream, key)
    ledger = store.paths.runtime_directory / "build-ground" / key / "spend.db"
    records = ProjectRecords(store.paths.root, store.paths.project_id, "ground-replay")
    items = []
    estimates = []
    producer = installed_execution_revision()
    if checkpoint:
        output = load_result(store, checkpoint, _STAGE, EnvironmentSet)
        if output.binding != binding:
            raise ValueError("Stored settings changed. Restore a verified ground bundle.")
        GroundingSnapshot(checkpoint, output, analysis)
    for candidate in candidates(analysis, binding):
        attempts = () if checkpoint else plan_replays(records, binding, candidate, producer)
        items.append((candidate, attempts))
        remaining = sum(a.receipt is None for a in attempts)
        estimates.append(
            FamilyPreview(
                family_ref=candidate.family,
                requests=len(candidate.support),
                supported=sum(m.status == "supported" for m in candidate.support),
                examples=len(candidate.probes),
                calls=remaining,
                bound_usd=remaining * model.bound_usd() if model and remaining else 0,
                expected_usd=(
                    remaining * expected_replay_usd(candidate, model) if model and remaining else 0
                ),
            )
        )
    spend = read_gateway_spend(ledger) if enabled and not checkpoint else None
    if spend and (
        spend.in_flight_usd
        or spend.unknown_usd
        or spend.overrun_attempts
        or spend.unpriced_attempts
    ):
        raise ValueError("Unsettled grounding charges. Reconcile the ledger before resuming.")
    if not spend and any(
        a.receipt and a.receipt.operation == key for _, batch in items for a in batch
    ):
        raise ValueError("Missing grounding spend ledger. Restore it before resuming.")
    accounted = spend.accounted_usd if spend else 0.0
    remaining = math.fsum(e.bound_usd for e in estimates)
    allowance = inputs.max_usd
    if allowance is None:
        allowance = spend.ceiling_usd if spend else remaining
    ceiling = min(allowance, accounted + remaining)
    if ceiling < accounted or (remaining > 0 and ceiling <= accounted):
        raise ValueError("Insufficient budget. Raise --max-usd to resume grounding.")
    preview = GroundPreview(
        upstream=upstream,
        output_id=key,
        selection=tuple(estimates),
        families=len(families),
        requests=sum(e.requests for e in estimates),
        review_mode=inputs.review_mode,
        checkpoint=checkpoint,
        estimated_cost_usd=max(0, ceiling - accounted),
        accounted_usd=accounted,
        ceiling_usd=ceiling,
    )
    return _Work(preview, binding, gateway, ledger, records, tuple(items))


def plan_ground(store: ProjectStore, upstream: ArtifactInput, inputs: GroundInput) -> GroundPreview:
    """Plan selected families, support, context and optional replay without provider I/O."""
    return _plan(store, upstream, inputs).preview


def execute_ground(
    store: ProjectStore,
    upstream: ArtifactInput,
    inputs: GroundInput,
    preview: GroundPreview,
    *,
    transport: JsonHttpTransport | None = None,
) -> ArtifactInput:
    """Publish a complete reviewed selection under the approved operation allowance.

    Args:
        store: Project containing the associated analysis.
        upstream: Selected analysis checkpoint.
        inputs: Frozen selection and simulator settings.
        preview: Caller-authorized estimate, rechecked before dispatch.
        transport: Optional trusted, caller-owned gateway transport.

    Returns:
        Ground checkpoint including every selected disposition and at least one world.

    Raises:
        ValueError: Approval changed, a gateway request failed or no usable worlds remain.
    """
    work = _plan(store, upstream, inputs)
    if work.preview != preview:
        raise ValueError("Ground preview changed. Inspect a new dry run before execution.")
    if preview.checkpoint:
        return preview.checkpoint
    with file_write_lock(work.ledger.parent / "active", what="ground operation", timeout_s=1):
        work = _plan(store, upstream, inputs)
        if work.preview != preview:
            raise ValueError("Ground operation advanced. Inspect a new dry run.")
        return _execute(store, work, transport)


def _execute(
    store: ProjectStore, work: _Work, transport: JsonHttpTransport | None
) -> ArtifactInput:
    """Carry out only unverified probes and preserve failed family diagnostics."""
    preview = work.preview
    key = preview.output_id
    results = []
    family_spend = {}
    spent = preview.accounted_usd
    with ExitStack() as stack:
        session = None
        if any(item.calls for item in preview.selection):
            session = stack.enter_context(
                GatewaySession(
                    work.gateway,
                    ledger=work.ledger,
                    max_usd=preview.ceiling_usd,
                    artifacts=store.artifacts,
                    transport=transport,
                )
            )
            if session.fingerprint != work.binding.gateway_sha256:
                raise ValueError("Gateway settings changed. Review the new estimate.")
        jobs = ((candidate, attempt) for candidate, attempts in work.items for attempt in attempts)

        def run_replay(item: tuple[Candidate, Attempt]) -> tuple[str, Receipt]:
            """Settle one independent probe before combining family verdicts."""
            candidate, attempt = item
            return attempt.key, replay_once(candidate, attempt, work.records, key, session)

        receipts_by_key = dict(ordered_map(jobs, run_replay, max_workers=8))
        for candidate, attempts in work.items:
            receipts = tuple(receipts_by_key[a.key] for a in attempts)
            family_spend[candidate.family.family_id] = math.fsum(
                r.charged_usd for r in receipts if r.operation == key
            )
            replays = tuple(r.result for r in receipts)
            results.append(decide_family(work.binding, candidate, replays))
        if session:
            summary = session.summary()
            spent = summary.settled_usd
            if (
                summary.unknown_usd
                or summary.in_flight_usd
                or summary.overrun_attempts
                or summary.unpriced_attempts
                or summary.accounted_usd > preview.ceiling_usd
            ):
                raise ValueError(
                    "Unsettled grounding charges. Reconcile the operation before resuming."
                )
    outcomes = tuple(results)
    reused = sum(
        a.receipt is not None and a.receipt.operation != key
        for _, batch in work.items
        for a in batch
    )
    report = report_for(outcomes, spent, reused, family_spend)
    output = EnvironmentSet(
        created_at=datetime.now(UTC),
        inputs=(preview.upstream,),
        code_revision=installed_execution_revision(),
        set_ref=set_reference(preview.upstream, work.binding, outcomes),
        binding=work.binding,
        outcomes=outcomes,
        report=report,
    )
    if not report.usable:
        ProjectRecords(store.paths.root, store.paths.project_id, "ground-diagnostics").write(
            key, canonical_json_bytes(output)
        )
        raise ValueError(
            f"No usable grounded environments. Inspect load_ground_diagnostics for {key}."
        )
    return publish_result(store, _STAGE, preview.upstream, key, output)


@dataclass(frozen=True)
class GroundStage:
    """Bind one request to the build stage contract.

    Attributes:
        ground_input: Optional caller-selected ground configuration.
    """

    name: ClassVar[BuildStage] = _STAGE
    purpose: ClassVar[str] = "Ground LLM simulators in approved family evidence"
    ground_input: GroundInput | None = None

    def plan(
        self,
        store: ProjectStore,
        *,
        input_checkpoint: ArtifactInput | None = None,
        predecessor_scheduled: bool = False,
    ) -> StagePlan:
        """Validate the exact upstream checkpoint or require a pending analysis."""
        inputs = self.ground_input or GroundInput()
        if input_checkpoint is None:
            blockers = ()
            if predecessor_scheduled:
                try:
                    _resolve_gateway(store, inputs)
                except ValueError as exc:
                    blockers = (f"Grounding gateway unavailable. {exc}",)
            else:
                blockers = (
                    "ground requires --input ANALYZE_CHECKPOINT. Run exp build analyze first.",
                )
            return StagePlan(
                stage=self.name,
                purpose=self.purpose,
                prerequisite=BuildStage.ANALYZE,
                input_pending=predecessor_scheduled,
                estimated_cost_usd=None,
                blockers=blockers,
            )
        preview = plan_ground(store, input_checkpoint, inputs)
        return GroundPlan(
            purpose=self.purpose,
            prerequisite=BuildStage.ANALYZE,
            input_checkpoint=input_checkpoint,
            preview=preview,
            estimated_cost_usd=preview.estimated_cost_usd,
        )

    def execute(self, store: ProjectStore, plan: StagePlan) -> ArtifactInput:
        """Use exactly the authorization in this typed plan."""
        if not isinstance(plan, GroundPlan) or plan.input_checkpoint is None:
            raise ValueError("Supply a ground plan bound to an analysis checkpoint.")
        return execute_ground(
            store, plan.input_checkpoint, self.ground_input or GroundInput(), plan.preview
        )
