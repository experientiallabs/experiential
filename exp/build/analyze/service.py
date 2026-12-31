"""Plan, resume and publish analysis over an explicit prepare checkpoint."""

from __future__ import annotations

import math
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import ClassVar

from exp.build.analyze.artifacts import (
    completed_reference,
    publish_analysis,
    read_analysis,
    read_output,
)
from exp.build.analyze.calls import BoundModels, model_pins, operation_directory, progress
from exp.build.analyze.contracts import (
    AnalysisBinding,
    AnalyzedCorpus,
    AnalyzeInput,
    AnalyzePlan,
    AnalyzePreview,
    ModelPin,
)
from exp.build.analyze.engine import analyze
from exp.build.analyze.errors.contracts import ErrorVocabulary
from exp.build.analyze.errors.vocabulary import vocabulary as error_vocabulary
from exp.build.analyze.forecast import estimate
from exp.build.analyze.inventory import Corpus
from exp.build.analyze.state.contracts import StateVocabulary
from exp.build.analyze.state.vocabulary import vocabulary as state_vocabulary
from exp.build.analyze.verify import report_for
from exp.build.base.contracts import BuildStage, StagePlan
from exp.build.prepare.service import load_prepared_evidence
from exp.common.core.artifacts import ArtifactInput, stable_id
from exp.common.core.locks import file_write_lock
from exp.common.project import ProjectStore, artifact_input
from exp.common.release_revision import installed_execution_revision
from exp.runtime.models.gateway import GatewaySession, ModelKind, read_gateway_spend
from exp.runtime.models.gateway_local import local_gateway_settings
from exp.runtime.transport.contracts import JsonHttpTransport


@dataclass(frozen=True)
class _Preflight:
    """Private preview dependencies, never retained by the CLI.

    Attributes:
        corpus: Index of the exact prepared input.
        binding: Pinned operation input.
        preview: Public approval and cost projection.
        pending: Verified output to publish after an interrupted checkpoint write.
        settings: Resolved request including any local alias revisions.
    """

    corpus: Corpus
    binding: AnalysisBinding
    preview: AnalyzePreview
    pending: AnalyzedCorpus | None
    settings: AnalyzeInput


def _resolve_models(
    store: ProjectStore, inputs: AnalyzeInput, *, include_tools: bool
) -> tuple[AnalyzeInput, dict[str, ModelPin]]:
    """Validate only the roles required by the known evidence and selected decisions."""
    aliases: dict[str, ModelKind] = {}
    if include_tools:
        aliases[inputs.embedding_model] = "embedding"
    if inputs.decision_roles:
        if inputs.decision_model in aliases:
            raise ValueError("Use different embedding and decision aliases.")
        aliases[inputs.decision_model] = "decision"
    if aliases and not inputs.gateway.models:
        pins = local_gateway_settings(store.paths.root, inputs.gateway, aliases)
        inputs = inputs.model_copy(update={"gateway": pins})
    return inputs, model_pins(inputs, include_tools=include_tools)


def _question_banks(inputs: AnalyzeInput) -> tuple[StateVocabulary | None, ErrorVocabulary | None]:
    """Resolve only enabled banks, including when Prepare is still pending."""
    state = (
        state_vocabulary(
            inputs.state_depth, inputs.state_route_threshold, path=inputs.state_vocabulary
        )
        if inputs.state_enabled
        else None
    )
    errors = error_vocabulary(path=inputs.error_vocabulary) if inputs.errors == "decision" else None
    return state, errors


def _preflight(store: ProjectStore, upstream: ArtifactInput, inputs: AnalyzeInput) -> _Preflight:
    """Resolve the sole matching operation and verify every dependency without writes."""
    state, errors = _question_banks(inputs)
    # Decisions can be checked before loading a large corpus. Only actual
    # declarations require an embedding deployment.
    resolved, models = _resolve_models(store, inputs, include_tools=False)
    evidence = load_prepared_evidence(store, upstream)
    corpus = Corpus(evidence)
    requests, groups = len(evidence.requests), len(evidence.groups)
    del evidence
    tools = len(corpus.available())
    if tools:
        resolved, models = _resolve_models(store, inputs, include_tools=True)
    inputs = resolved
    binding = AnalysisBinding(
        upstream=upstream,
        producer=installed_execution_revision(),
        policy=inputs.policy,
        gateway_sha256=inputs.gateway.fingerprint,
        models=models,
        state_vocabulary=state,
        error_vocabulary=errors,
    )
    key = binding.identity
    operation = stable_id("analysis", [key])
    checkpoint = completed_reference(store, operation)
    saved = read_analysis(store, checkpoint, upstream, corpus) if checkpoint else None
    if saved:
        if saved.binding != binding or saved.report.operation_id != operation:
            raise ValueError(
                "Stored analysis differs from the planned inputs. Restore verified artifacts."
            )
    ledger = operation_directory(store, operation) / "spend.db"
    spend = read_gateway_spend(ledger)
    calls, reused = progress(store, operation)
    if not checkpoint and calls and not spend:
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
        pending = read_output(store, pending_output, upstream, corpus)
        report = pending.report
        if (
            pending.binding != binding
            or report.operation_id != operation
            or report.calls != calls
            or report.reused != reused
            or report.spend_by_alias
            != ({r.role: r.settled_usd for r in spend.roles} if spend else {})
            or report.spent_usd != (spend.settled_usd if spend else 0.0)
            or report.ceiling_usd != (spend.ceiling_usd if spend else 0.0)
        ):
            raise ValueError(
                "Saved analysis differs from its operation. Restore verified evidence."
            )
    estimates = (
        ()
        if checkpoint or pending
        else estimate(binding, corpus, BoundModels(binding, store=store, operation=operation))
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
        policy=binding.policy,
        state_depth=binding.state_vocabulary.depth if binding.state_vocabulary else None,
        state_route_threshold=binding.state_vocabulary.route_threshold
        if binding.state_vocabulary
        else None,
        binding_sha256=key,
        requests=requests,
        groups=groups,
        operation_id=operation,
        estimates=estimates,
        completed_calls=sum(calls.values()) + sum(reused.values()),
        accounted_usd=accounted,
        ceiling_usd=ceiling,
        tools=tools,
        eligible=sum(v.exclusion is None for v in corpus.inventory.values()),
        checkpoint=checkpoint,
        pending_output=pending_output,
    )
    return _Preflight(corpus, binding, preview, pending, inputs)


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
    # Retain just the preview across lock acquisition. The locked check must
    # independently verify the evidence and ledger immediately before dispatch.
    if plan_analyze(store, upstream, inputs) != preview:
        raise ValueError("Analysis preview changed. Review the new dry run before execution.")
    if preview.checkpoint:
        return preview.checkpoint
    folder = operation_directory(store, preview.operation_id)
    with file_write_lock(folder / "active", what="analysis operation", timeout_s=1):
        current = _preflight(store, upstream, inputs)
        if current.preview != preview:
            raise ValueError("Analysis advanced during preflight. Preview again before spending.")
        try:
            output = current.pending or _execute(store, current.settings, current, transport)
            # Publication checks the persisted dependency again. Release the old
            # index before rebuilding it from that independently verified snapshot.
            del current
            return publish_analysis(store, output)
        except OSError as exc:
            raise ValueError(
                "Cannot record analysis. Check storage permissions and disk space, then resume."
            ) from exc


def _execute(
    store: ProjectStore,
    inputs: AnalyzeInput,
    prepared: _Preflight,
    transport: JsonHttpTransport | None,
) -> AnalyzedCorpus:
    """Hold one budget across all model roles, resumed calls and publication."""
    preview = prepared.preview
    operation = preview.operation_id
    path = operation_directory(store, operation) / "spend.db"
    with (
        GatewaySession(
            inputs.gateway,
            ledger=path,
            max_usd=preview.ceiling_usd,
            artifacts=store.artifacts,
            transport=transport,
        )
        if preview.estimates
        else nullcontext(None)
    ) as session:
        if session and session.fingerprint != prepared.binding.gateway_sha256:
            raise ValueError("Model pins changed. Inspect a fresh analysis plan.")
        models = BoundModels(
            prepared.binding,
            store=store,
            operation=operation,
            session=session,
        )
        result = analyze(prepared.corpus, prepared.binding, models)
        spent = session.summary() if session else read_gateway_spend(path)
        if spent and (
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
        prepared.corpus,
        operation_id=operation,
        calls=calls,
        reused=reused,
        spend_by_alias={r.role: r.settled_usd for r in spent.roles} if spent else {},
        spent_usd=spent.settled_usd if spent else 0.0,
        ceiling_usd=spent.ceiling_usd if spent else 0.0,
    )
    return AnalyzedCorpus(
        created_at=datetime.now(UTC),
        code_revision=prepared.binding.producer,
        inputs=(preview.upstream,),
        binding=prepared.binding,
        result=result,
        report=report,
    )


@dataclass(frozen=True)
class AnalyzeStage:
    """Bind one request to the build stage protocol.

    Attributes:
        analyze_input: Explicit analysis settings for this invocation.
        approved: Optional previously authorized preview from the CLI.
    """

    name: ClassVar[BuildStage] = BuildStage.ANALYZE
    purpose: ClassVar[str] = (
        "Group requests by tools or conversation context and state, then check actor decisions"
    )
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
                inputs = self.analyze_input or AnalyzeInput()
                try:
                    _question_banks(inputs)
                except ValueError as exc:
                    blockers = (str(exc),)
                else:
                    try:
                        _resolve_models(store, inputs, include_tools=False)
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
