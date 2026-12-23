"""Plan, resume and publish analysis over an explicit prepare checkpoint."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import ClassVar

from exp.build.analyze.artifacts import (
    completed_reference,
    publish_analysis,
    read_analysis,
    read_output,
)
from exp.build.analyze.base import Views
from exp.build.analyze.calls import BoundModels, model_pins, operation_directory, progress
from exp.build.analyze.contracts import (
    AnalysisBinding,
    AnalyzedCorpus,
    AnalyzeInput,
    AnalyzePlan,
    AnalyzePreview,
    RoleEstimate,
)
from exp.build.analyze.engine import analyze_views
from exp.build.analyze.families.review import estimate_review
from exp.build.analyze.forecast import forecast_work
from exp.build.analyze.tagging.service import (
    CHAT_ROLES,
    DECISION_ROLES,
    batch_sizes,
    estimate_tagging,
    fixed_input_bytes,
)
from exp.build.analyze.verify import LEVELS, feature_columns, report_for
from exp.build.analyze.views import evidence_views
from exp.build.base.contracts import BuildStage, StagePlan
from exp.build.base.costs import TokenForecast
from exp.build.prepare.service import load_prepared_evidence
from exp.common.core.artifacts import ArtifactInput, stable_id
from exp.common.core.locks import file_write_lock
from exp.common.project import ProjectStore, artifact_input
from exp.common.release_revision import installed_execution_revision
from exp.runtime.gateway.decisions_contracts import MAX_DECISION_QUESTIONS
from exp.runtime.models.gateway import GatewaySession, ModelKind, read_gateway_spend
from exp.runtime.models.gateway_local import local_gateway_settings
from exp.runtime.transport.contracts import JsonHttpTransport


@dataclass(frozen=True)
class _Preflight:
    """Private preview dependencies, never retained by the CLI.

    Attributes:
        views: Exact sanitized units.
        binding: Pinned operation input.
        preview: Public approval and cost projection.
        previous: Optional immutable result for selective recomputation.
        pending: Verified output to publish after an interrupted checkpoint write.
        settings: Resolved request including any local alias revisions.
    """

    views: Views
    binding: AnalysisBinding
    preview: AnalyzePreview
    previous: AnalyzedCorpus | None
    pending: AnalyzedCorpus | None
    settings: AnalyzeInput


def _estimate(
    binding: AnalysisBinding,
    views: Views,
    inputs: AnalyzeInput,
    completed: dict[str, int],
    reused: dict[str, int],
    baseline: AnalyzedCorpus | None,
) -> tuple[RoleEstimate, ...]:
    """Price the forecast separately from the maximum used for authorization."""
    spec = inputs.clustering.request
    if spec is None:
        raise ValueError("Enable request clustering to produce reviewed families.")
    requests = tuple(v for v in views if v.level == "request")
    limits = BoundModels(binding)
    options = inputs.tagging
    fixed = options.bank if options.mode == "fixed" else None
    if fixed and not any(q.purpose == "error" for q in fixed.questions):
        raise ValueError("No usable error questions. Include an error question in the fixed bank.")
    levels = {view.level for view in views}
    for level in LEVELS:
        if inputs.clustering.for_level(level) is None:
            continue
        if fixed:
            feature_columns(fixed.select("environment"), level)
        if level not in levels:
            raise ValueError(
                f"No prepared {level} units. Supply evidence or disable its clustering."
            )
    authors: dict[str, TokenForecast] = {}
    counts = estimate_tagging(
        views, options, max_families=len(requests), models=limits, author_costs=authors
    )
    widths = batch_sizes(views, options, limits)
    sizes = fixed_input_bytes(
        views,
        options,
        aliases={role: pin.alias for role, pin in binding.models.items()},
        gateway=inputs.gateway,
    )
    step = inputs.rerun_from
    if step != "errors":
        counts.update(estimate_review(requests, inputs.review, max_clusters=spec.max_clusters))
    forecasts = forecast_work(
        views, binding, limits, authors, baseline.result if baseline else None, step
    )
    estimates = []
    for role, count in sorted(counts.items()):
        if step in ("clustering", "review", "errors") and role.startswith(
            ("discovery.", "tagging.")
        ):
            continue
        if step == "tagging" and role.startswith("discovery."):
            continue
        if (
            baseline
            and step != "errors"
            and role.startswith("errors.")
            and options.mode == "fixed"
            and options.bank
            and all(q.family_id is None for q in options.bank.questions)
        ):
            continue
        pin = binding.models[role]
        remaining = max(0, count - completed.get(role, 0))
        if pin.model.kind == "chat":
            bound = pin.model.bound_usd() * 2
        else:
            bound = pin.model.bound_usd(
                widths.get(role, MAX_DECISION_QUESTIONS), input_bytes=sizes.get(role)
            )
        if remaining:
            work = forecasts.get(role, TokenForecast())
            done = completed.get(role, 0) + reused.get(role, 0)
            maximum = remaining * bound
            estimates.append(
                RoleEstimate(
                    role=role,
                    alias=pin.alias,
                    calls=remaining,
                    max_usd=maximum,
                    expected_calls=min(remaining, max(0, work.calls - done)),
                    expected_usd=min(maximum, work.cost_usd(pin.model, completed=done)),
                )
            )
    return tuple(estimates)


def _resolve_models(store: ProjectStore, inputs: AnalyzeInput) -> AnalyzeInput:
    """Resolve capabilities locally even when preparation is still pending."""
    if not inputs.gateway.models:
        aliases: dict[str, ModelKind] = {
            inputs.roles.get(role, inputs.llm_model): "chat" for role in CHAT_ROLES | {"review"}
        }
        for role in DECISION_ROLES:
            aliases[inputs.roles.get(role, inputs.decision_model)] = "decision"
        pins = local_gateway_settings(store.paths.root, inputs.gateway, aliases)
        inputs = inputs.model_copy(update={"gateway": pins})
    return inputs


def _preflight(store: ProjectStore, upstream: ArtifactInput, inputs: AnalyzeInput) -> _Preflight:
    """Resolve the sole matching operation and verify every dependency without writes."""
    evidence = load_prepared_evidence(store, upstream)
    views = evidence_views(evidence)
    inputs = _resolve_models(store, inputs)
    binding = AnalysisBinding(
        upstream=upstream,
        producer=installed_execution_revision(),
        policy=inputs.policy,
        gateway_sha256=inputs.gateway.fingerprint,
        models=model_pins(inputs),
    )
    key = binding.identity
    operation = stable_id("analysis", [key])
    previous = None
    baseline = None
    checkpoint = completed_reference(store, operation)
    saved = read_analysis(store, checkpoint, upstream, views) if checkpoint else None
    if saved:
        if saved.binding != binding or saved.report.operation_id != operation:
            raise ValueError(
                "Stored analysis differs from the planned inputs. Restore verified artifacts."
            )
    if inputs.rerun_from:
        if not checkpoint:
            raise ValueError(
                "No matching completed analysis. Run analyze once without --rerun-from."
            )
        previous = saved
        baseline = checkpoint
        index = 1
        # A series has one possible incomplete successor. Never pick an arbitrary
        # earlier analysis as a base for a paid recomputation.
        while True:
            operation = stable_id("analysis", [key, baseline.sha256, inputs.rerun_from, index])
            if not completed_reference(store, operation):
                break
            index += 1
        checkpoint = None
    ledger = operation_directory(store, operation) / "spend.db"
    spend = read_gateway_spend(ledger)
    calls, reused = progress(store, operation)
    if not checkpoint and (calls or reused) and not spend:
        raise ValueError("Missing spend history. Restore the operation ledger before resuming.")
    if (
        not checkpoint
        and spend
        and (
            spend.unknown_usd
            or spend.in_flight_usd
            or spend.overrun_attempts
            or spend.unpriced_attempts
        )
    ):
        raise ValueError(
            "Analysis has outstanding or overrun charges. Reconcile the operation before resuming."
        )
    pending = None
    pending_output = None
    output_id = stable_id("analyzed", operation)
    if not checkpoint and store.artifacts.exists(output_id):
        pending_output = artifact_input(store.artifacts.read(output_id).manifest)
        pending = read_output(store, pending_output, upstream, views)
        report = pending.report
        if (
            not spend
            or pending.binding != binding
            or report.operation_id != operation
            or report.baseline != baseline
            or report.rerun_from != inputs.rerun_from
            or report.calls != calls
            or report.reused != reused
            or report.spend_by_alias != {r.role: r.settled_usd for r in spend.roles}
            or report.spent_usd != spend.settled_usd
            or report.ceiling_usd != spend.ceiling_usd
        ):
            raise ValueError(
                "Saved analysis differs from its operation. Restore verified evidence."
            )
    estimates = (
        () if checkpoint or pending else _estimate(binding, views, inputs, calls, reused, previous)
    )
    accounted = spend.accounted_usd if spend and not checkpoint else 0.0
    maximum = math.fsum(e.max_usd for e in estimates)
    ceiling = spend.ceiling_usd if spend else maximum
    if inputs.max_usd is not None:
        ceiling = inputs.max_usd
    ceiling = min(ceiling, accounted + maximum)
    if not checkpoint and (ceiling < accounted or (maximum > 0 and ceiling <= accounted)):
        raise ValueError("Insufficient remaining analysis budget. Raise --max-usd to resume.")
    preview = AnalyzePreview(
        upstream=upstream,
        binding_sha256=key,
        requests=len(evidence.requests),
        groups=len(evidence.groups),
        operation_id=operation,
        estimates=estimates,
        completed_calls=sum(calls.values()) + sum(reused.values()),
        accounted_usd=accounted,
        ceiling_usd=ceiling,
        baseline=baseline,
        checkpoint=checkpoint,
        pending_output=pending_output,
        rerun_from=inputs.rerun_from,
    )
    return _Preflight(views, binding, preview, previous, pending, inputs)


def plan_analyze(
    store: ProjectStore, upstream: ArtifactInput, inputs: AnalyzeInput
) -> AnalyzePreview:
    """Plan analysis from an exact verified checkpoint without provider calls or durable writes."""
    return _preflight(store, upstream, inputs).preview


def execute_analyze(
    store: ProjectStore,
    upstream: ArtifactInput,
    inputs: AnalyzeInput,
    preview: AnalyzePreview,
    *,
    transport: JsonHttpTransport | None = None,
) -> ArtifactInput:
    """Execute a caller-authorized preview and publish only complete verified results.

    Args:
        store: Project that holds the source preparation.
        upstream: Exact prepare checkpoint.
        inputs: Pinned gateway and analysis options.
        preview: Approved local estimate, rechecked before any dispatch.
        transport: Optional trusted gateway transport owned by the caller.

    Returns:
        Exact completed analysis checkpoint reference.

    Raises:
        ValueError: Invalidated authorization, unavailable gateway, insufficient
            allowance, incomplete evidence or failure to verify the handoff.
    """
    if preview.upstream != upstream:
        raise ValueError("Preparation changed. Preview the exact checkpoint again.")
    current = _preflight(store, upstream, inputs)
    if current.preview != preview:
        raise ValueError("Analysis preview changed. Review the new dry run before execution.")
    if preview.checkpoint:
        return preview.checkpoint
    folder = operation_directory(store, preview.operation_id)
    with file_write_lock(folder / "active", what="analysis operation", timeout_s=1):
        current = _preflight(store, upstream, inputs)
        if current.preview != preview:
            raise ValueError("Analysis advanced during preflight. Preview again before spending.")
        try:
            if current.pending is not None:
                return publish_analysis(store, current.pending)
            return _execute(store, current.settings, current, transport)
        except OSError as exc:
            raise ValueError(
                "Cannot record analysis. Check storage permissions and disk space, then resume."
            ) from exc


def _execute(
    store: ProjectStore,
    inputs: AnalyzeInput,
    prepared: _Preflight,
    transport: JsonHttpTransport | None,
) -> ArtifactInput:
    """Hold one budget across all model roles, repairs, resumed calls and publication."""
    preview = prepared.preview
    operation = preview.operation_id
    path = operation_directory(store, operation) / "spend.db"
    with GatewaySession(
        inputs.gateway,
        ledger=path,
        max_usd=preview.ceiling_usd,
        artifacts=store.artifacts,
        transport=transport,
    ) as session:
        if session.fingerprint != prepared.binding.gateway_sha256:
            raise ValueError("Model pins changed. Inspect a fresh analysis plan.")
        models = BoundModels(
            prepared.binding,
            store=store,
            operation=operation,
            session=session,
            refresh=bool(inputs.rerun_from),
        )
        result = analyze_views(
            prepared.views,
            prepared.binding.policy,
            models,
            baseline=prepared.previous.result if prepared.previous else None,
            rerun_from=inputs.rerun_from,
        )
        spent = session.summary()
        if (
            spent.unknown_usd
            or spent.in_flight_usd
            or spent.overrun_attempts
            or spent.unpriced_attempts
            or spent.accounted_usd > preview.ceiling_usd
        ):
            raise ValueError("Unsettled analysis spend. Reconcile charges before publishing.")
    calls, reused = progress(store, operation)
    report = report_for(
        prepared.binding,
        result,
        prepared.views,
        operation_id=operation,
        baseline=preview.baseline,
        rerun_from=inputs.rerun_from,
        calls=calls,
        reused=reused,
        spend_by_alias={r.role: r.settled_usd for r in spent.roles},
        spent_usd=spent.settled_usd,
        ceiling_usd=spent.ceiling_usd,
    )
    output = AnalyzedCorpus(
        created_at=datetime.now(UTC),
        code_revision=prepared.binding.producer,
        inputs=(preview.upstream,),
        binding=prepared.binding,
        result=result,
        report=report,
    )
    return publish_analysis(store, output)


@dataclass(frozen=True)
class AnalyzeStage:
    """Bind one request to the build stage protocol.

    Attributes:
        analyze_input: Explicit analysis settings for this invocation.
        approved: Optional previously authorized preview from the CLI.
    """

    name: ClassVar[BuildStage] = BuildStage.ANALYZE
    purpose: ClassVar[str] = "Tag requests and review shared environments"
    analyze_input: AnalyzeInput | None = None
    approved: AnalyzePreview | None = None

    def plan(
        self,
        store: ProjectStore,
        *,
        input_checkpoint: ArtifactInput | None = None,
        predecessor_scheduled: bool = False,
    ) -> StagePlan:
        """Require verified predecessor evidence and return a credential-free cost bound."""
        if input_checkpoint is None:
            blockers = ()
            if predecessor_scheduled:
                try:
                    model_pins(_resolve_models(store, self.analyze_input or AnalyzeInput()))
                except ValueError as exc:
                    blockers = (f"Analysis gateway unavailable. {exc}",)
            return StagePlan(
                stage=self.name,
                purpose=self.purpose,
                prerequisite=BuildStage.PREPARE,
                input_pending=predecessor_scheduled,
                estimated_cost_usd=None,
                blockers=(
                    "analyze requires --input PREPARE_CHECKPOINT. Run exp build prepare first.",
                    "requires a completed prepare checkpoint",
                )
                if not predecessor_scheduled
                else blockers,
            )
        preview = plan_analyze(store, input_checkpoint, self.analyze_input or AnalyzeInput())
        return AnalyzePlan(
            purpose=self.purpose,
            prerequisite=BuildStage.PREPARE,
            input_checkpoint=input_checkpoint,
            preview=preview,
            estimated_cost_usd=max(0, preview.ceiling_usd - preview.accounted_usd),
        )

    def execute(self, store: ProjectStore, plan: StagePlan) -> ArtifactInput:
        """Require that the active plan still matches the approved allowance."""
        if not isinstance(plan, AnalyzePlan) or plan.input_checkpoint is None:
            raise ValueError(
                "Analyze requires verified evidence. Supply --input PREPARE_CHECKPOINT."
            )
        return execute_analyze(
            store,
            plan.input_checkpoint,
            self.analyze_input or AnalyzeInput(),
            self.approved or plan.preview,
        )
