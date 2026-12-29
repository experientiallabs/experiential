"""Plan, publish and load task-independent LLM simulator definitions."""

from __future__ import annotations

import math
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import ClassVar

from exp.build.analyze.contracts import Analysis
from exp.build.base.checkpoints import load_checkpoint_marker
from exp.build.base.contracts import DEFAULT_CHAT_MODEL, BuildStage, StagePlan
from exp.build.base.parallel import collect_ordered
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
    compiler_exclusion,
    report_for,
    select_families,
    set_reference,
    verify_output,
)
from exp.build.ground.review import (
    Attempt,
    Receipt,
    blocking_preflight,
    decide_family,
    expected_replay_usd,
    plan_replays,
    replay_once,
)
from exp.build.ground.session import analysis_for
from exp.build.ground.transitions import (
    TransitionIndex,
    TransitionWriter,
    cached_index,
    stage_index,
)
from exp.build.ground.world.compiler import (
    CompilerFailure,
    Job,
    PassReceipt,
    compile_family,
    plan_compilation,
)
from exp.build.ground.world.contracts import CompilerPin
from exp.build.ground.world.policy import LOW_REASONING_OUTPUT_TOKENS, POLICY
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
        jobs: Optional compilations in candidate order.
        compiler_records: Private compilation cache independent of probe receipts.
    """

    preview: GroundPreview
    binding: GroundBinding
    gateway: GatewaySettings
    ledger: Path
    records: ProjectRecords
    items: tuple[tuple[Candidate, tuple[Attempt, ...]], ...]
    jobs: tuple[Job | None, ...]
    compiler_records: ProjectRecords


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

    def open_index() -> TransitionIndex | None:
        """Resolve the index only on request, including indexes created after this read."""
        key = load_checkpoint_marker(store.artifacts, reference, stage=_STAGE).output.artifact_id
        return cached_index(store, key, reference)

    return GroundingSnapshot(
        reference, output, analysis_for(store, output.inputs[0]), open_index=open_index
    )


def load_transition_index(store: ProjectStore, reference: ArtifactInput) -> TransitionIndex:
    """Open all recorded transitions from an exact Ground checkpoint.

    The private SQLite database is derived locally. A missing index, including
    after a bundle restore, is rebuilt from verified Analyze evidence without
    calling models or changing the checkpoint.

    Args:
        store: Local project containing the checkpoint and its dependencies.
        reference: Ground checkpoint identity, including its manifest digest.

    Returns:
        A read-only handle to the project-local transition index.

    Raises:
        ValueError: The checkpoint or existing index failed verification.
    """
    marker = load_checkpoint_marker(store.artifacts, reference, stage=_STAGE)
    key = marker.output.artifact_id
    existing = cached_index(store, key, reference)
    if existing:
        return existing
    folder = store.paths.runtime_directory / "build-ground" / key
    with file_write_lock(folder / "active", what="ground operation", timeout_s=1):
        existing = cached_index(store, key, reference)
        if existing:
            return existing
        output = load_result(store, reference, _STAGE, EnvironmentSet)
        analysis = analysis_for(store, output.inputs[0])
        with stage_index(store, key) as index:
            verify_output(output, analysis, index=index)
            return index.publish(store, reference, analysis.checkpoint, analysis.state_vocabulary)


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
    aliases: dict[str, ModelKind] = {}
    if inputs.review_mode != "disabled":
        aliases[inputs.simulator_model] = "chat"
    if inputs.compiler_model:
        aliases[inputs.compiler_model] = "chat"
        if (
            inputs.compiler_model == DEFAULT_CHAT_MODEL
            and "timeout_seconds" not in gateway.model_fields_set
        ):
            gateway = gateway.model_copy(update={"timeout_seconds": 1800.0})
    if aliases and not gateway.models:
        gateway = local_gateway_settings(store.paths.root, gateway, aliases)
    for alias in aliases:
        gateway.require(alias, "chat").bound_usd()
    if inputs.compiler_model:
        POLICY.require_capacity(gateway.models[inputs.compiler_model])
    simulator = inputs.simulator_model
    pin = simulator in gateway.models or (bool(gateway.models) and not inputs.compiler_model)
    return gateway, gateway.require(simulator, "chat") if pin else None


def _compiler_pin(inputs: GroundInput, gateway: GatewaySettings) -> CompilerPin | None:
    """Bind the effective compiler budget independently of any shared simulator alias."""
    alias = inputs.compiler_model
    if alias is None:
        return None
    model = gateway.require(alias, "chat")
    effort = inputs.compiler_reasoning_effort
    if alias == DEFAULT_CHAT_MODEL and effort == "low":
        model = model.model_copy(
            update={"max_output_tokens": min(LOW_REASONING_OUTPUT_TOKENS, model.max_output_tokens)}
        )
    return CompilerPin(alias=alias, model=model, reasoning_effort=effort)


def _plan(
    store: ProjectStore,
    analysis: Analysis,
    inputs: GroundInput,
    *,
    index: TransitionWriter | None = None,
) -> _Work:
    """Bind the local plan, optionally indexing each family during execution recheck."""
    upstream = analysis.checkpoint
    families = select_families(analysis, inputs.family_ids)
    # Without a declared alias there is nothing to cite or replay. Preserve a
    # supplied simulator pin, but do not require an unused compiler deployment.
    selected = {f.family_id for f in families}
    declared = any(
        f.description.aliases for f in analysis.approved_families if f.family_id in selected
    )
    if declared:
        gateway, model = _resolve_gateway(store, inputs)
        compiler = _compiler_pin(inputs, gateway)
    else:
        gateway = inputs.gateway
        model = (
            gateway.require(inputs.simulator_model, "chat")
            if inputs.simulator_model in gateway.models
            else None
        )
        compiler = None
    enabled = declared and (inputs.review_mode != "disabled" or compiler is not None)
    binding = GroundBinding(
        families=families,
        simulator_model=inputs.simulator_model,
        model_revision=model.identity if model else None,
        seed=inputs.seed,
        review_mode=inputs.review_mode,
        gateway_sha256=gateway.fingerprint if enabled else None,
        compiler=compiler,
    )
    key = output_id(_STAGE, upstream, binding)
    checkpoint = completed_result(store, _STAGE, upstream, key)
    ledger = store.paths.runtime_directory / "build-ground" / key / "spend.db"
    records = ProjectRecords(store.paths.root, store.paths.project_id, "ground-replay")
    compiler_records = ProjectRecords(store.paths.root, store.paths.project_id, "ground-compiler")
    jobs = []
    items = []
    estimates = []
    producer = installed_execution_revision()
    if checkpoint:
        output = load_result(store, checkpoint, _STAGE, EnvironmentSet)
        if output.binding != binding:
            raise ValueError("Stored settings changed. Restore a verified ground bundle.")
        compiled = verify_output(output, analysis, index=index)
    else:
        compiled = candidates(analysis, binding, index=index)
    blockers = blocking_preflight(binding, compiled) if checkpoint is None else ()
    skip_dispatch = bool(checkpoint or blockers)
    for candidate in compiled:
        job = (
            None
            if skip_dispatch
            else plan_compilation(compiler_records, binding, candidate, producer, key)
        )
        jobs.append(job)
        preview_candidate = candidate
        if job and not job.remaining and not job.exhausted:
            cached = compile_family(candidate, job, compiler_records, key, None)
            assert not isinstance(cached, CompilerFailure)
            preview_candidate, _ = cached
        attempts = (
            ()
            if skip_dispatch or (job and job.exhausted)
            else plan_replays(records, binding, preview_candidate, producer, model)
        )
        items.append((candidate, attempts))
        remaining = [a for a in attempts if a.receipt is None]
        estimates.append(
            FamilyPreview(
                family_ref=candidate.family,
                requests=len(candidate.support),
                supported=sum(m.status == "supported" for m in candidate.support),
                coverage=candidate.coverage,
                examples=sum(
                    len(op.patterns) + len(op.profiles) for op in candidate.world.operations
                )
                if candidate.world
                else 0,
                probes=len(candidate.probes),
                calls=len(remaining) + (job.remaining if job else 0),
                compiler_calls=job.remaining if job else 0,
                bound_usd=(job.bound_usd if job else 0)
                + (
                    math.fsum(model.bound_usd(max_tokens=a.limit) for a in remaining)
                    if model
                    else 0
                ),
                expected_usd=(job.expected_usd if job else 0)
                + (
                    math.fsum(expected_replay_usd(preview_candidate, model, a) for a in remaining)
                    if model
                    else 0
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
    if not spend and (
        any(a.receipt and a.receipt.operation == key for _, batch in items for a in batch)
        or any(job and job.repair for job in jobs)
        or any(r.operation == key for job in jobs if job for r in job.receipts)
    ):
        raise ValueError("Missing grounding spend ledger. Restore it before resuming.")
    accounted = spend.accounted_usd if spend else 0.0
    remaining = 0.0 if blockers else math.fsum(e.bound_usd for e in estimates)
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
        compiler_model=compiler.alias if compiler else None,
        compiler_reasoning_effort=compiler.reasoning_effort if compiler else None,
        compiler_completion_tokens=POLICY.completion_limit(binding.compiler.model)
        if binding.compiler
        else 0,
        index_transitions=inputs.index_transitions,
        blockers=blockers,
        checkpoint=checkpoint,
        estimated_cost_usd=max(0, ceiling - accounted),
        accounted_usd=accounted,
        ceiling_usd=ceiling,
    )
    return _Work(
        preview, binding, gateway, ledger, records, tuple(items), tuple(jobs), compiler_records
    )


def plan_ground(store: ProjectStore, upstream: ArtifactInput, inputs: GroundInput) -> GroundPreview:
    """Plan selected families, support, context and optional replay without provider I/O."""
    return _plan(store, analysis_for(store, upstream), inputs).preview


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
    if preview.blockers:
        raise ValueError(" ".join(preview.blockers))
    if preview.upstream != upstream or preview.index_transitions != inputs.index_transitions:
        raise ValueError("Ground preview changed. Inspect a new dry run before execution.")
    folder = store.paths.runtime_directory / "build-ground" / preview.output_id
    with file_write_lock(folder / "active", what="ground operation", timeout_s=1):
        create_index = inputs.index_transitions and (
            preview.checkpoint is None
            or cached_index(store, preview.output_id, preview.checkpoint) is None
        )
        analysis = analysis_for(store, upstream)
        with stage_index(store, preview.output_id) if create_index else nullcontext() as index:
            work = _plan(store, analysis, inputs, index=index)
            if work.preview != preview:
                raise ValueError("Ground preview changed. Inspect a new dry run before execution.")
            reference = preview.checkpoint or _execute(store, work, transport)
            if index is not None:
                index.publish(store, reference, upstream, analysis.state_vocabulary)
            return reference


def _execute(
    store: ProjectStore, work: _Work, transport: JsonHttpTransport | None
) -> ArtifactInput:
    """Resolve missing compiler and review calls and preserve failed family diagnostics."""
    preview = work.preview
    if preview.blockers:
        raise ValueError(" ".join(preview.blockers))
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

        def compile_one(index: int) -> tuple[Candidate, tuple[PassReceipt, ...]] | CompilerFailure:
            """Resolve independent family worlds before any replay is issued."""
            return compile_family(
                work.items[index][0], work.jobs[index], work.compiler_records, key, session
            )

        compiled = collect_ordered(range(len(work.items)), compile_one, max_workers=POLICY.workers)
        ready = []
        reused = 0
        for index, result in enumerate(compiled):
            base, attempts = work.items[index]
            if isinstance(result, CompilerFailure):
                family_spend[base.family.family_id] = result.charged_usd
                ready.append((base, ()))
                continue
            candidate, passes = result
            job = work.jobs[index]
            if job and job.remaining and attempts:
                model = work.gateway.require(work.binding.simulator_model, "chat")
                resolved = plan_replays(
                    work.records, work.binding, candidate, installed_execution_revision(), model
                )
                if [(a.batch, a.limit) for a in attempts] != [(a.batch, a.limit) for a in resolved]:
                    raise ValueError("Replay scope changed. Review an updated grounding preview.")
                attempts = resolved
            ready.append((candidate, attempts))
            family_spend[candidate.family.family_id] = math.fsum(
                r.charged_usd for r in passes if r.operation == key
            )
            reused += sum(r.operation != key for r in passes)
        jobs = ((candidate, attempt) for candidate, attempts in ready for attempt in attempts)

        def run_replay(item: tuple[Candidate, Attempt]) -> tuple[str, Receipt]:
            """Settle one independent probe before combining family verdicts."""
            candidate, attempt = item
            return attempt.key, replay_once(candidate, attempt, work.records, key, session)

        receipts_by_key = dict(collect_ordered(jobs, run_replay, max_workers=8))
        for result, (candidate, attempts) in zip(compiled, ready, strict=True):
            if isinstance(result, CompilerFailure):
                results.append(compiler_exclusion(work.binding, candidate))
                continue
            receipts = tuple(receipts_by_key[a.key] for a in attempts)
            family_spend[candidate.family.family_id] += math.fsum(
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
    reused += sum(
        a.receipt is not None and a.receipt.operation != key for _, batch in ready for a in batch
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
            blockers=preview.blockers,
            estimated_cost_usd=preview.estimated_cost_usd,
        )

    def execute(self, store: ProjectStore, plan: StagePlan) -> ArtifactInput:
        """Use exactly the authorization in this typed plan."""
        if not isinstance(plan, GroundPlan) or plan.input_checkpoint is None:
            raise ValueError("Supply a ground plan bound to an analysis checkpoint.")
        return execute_ground(
            store, plan.input_checkpoint, self.ground_input or GroundInput(), plan.preview
        )
