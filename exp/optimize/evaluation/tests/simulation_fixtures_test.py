"""Deterministic simulation fixtures for evaluation regressions."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import cast

from exp.common.core.artifacts import (
    stable_id,
)
from exp.common.evaluations import (
    EvaluationPlan,
    EvaluationProtocol,
    ObservedProductionCell,
)
from exp.common.evaluations.build_test import (
    _persist_calibration,
    _persist_rollout,
    _production_rollout,
)
from exp.common.evaluations.evidence import read_calibration, read_rollout
from exp.common.judging import (
    DimensionJudgment,
    Judgment,
    Rubric,
    RubricDimension,
    ScoreAnchor,
)
from exp.common.models import (
    BillingSource,
    CandidateTokenPrice,
    CompletionCostReservation,
    EmbeddingCostReservation,
    ModelCapabilities,
    ModelClient,
    ModelRequest,
    ModelResponse,
    ModelSnapshot,
    OperationEconomics,
    PricingSnapshot,
    RoutedCandidateSnapshot,
    completion_cost_reservation,
)
from exp.common.project import (
    ArtifactStore,
    ProjectBuildArtifacts,
    ProjectStore,
    artifact_input,
)
from exp.common.rollouts import SimulationArtifactSet
from exp.common.tasks import load_task_set
from exp.common.traces.ingest.otlp import TraceNormalizationResult
from exp.optimize.evaluation.contracts import EvaluationBudget, EvaluationJudge, EvaluationSetup
from exp.optimize.evaluation.grounding.indexing import lineage_bindings as _lineage_bindings
from exp.runtime.models import ResolvedModel
from exp.runtime.models.providers.transport import ProviderTransportError
from exp.simulation.build import ProjectBuild, build_project, select_completed_build
from exp.simulation.engines.text.simulator import WorldModelSimulator
from exp.simulation.engines.text.simulator_test import (
    _OneTurnAgent,
    _response,
    _ScriptedClient,
)
from exp.simulation.mining.service import MiningSpec
from exp.simulation.orchestration import Simulator
from exp.simulation.retrieval import (
    load_fit_rag_retriever,
    load_rag_index,
    persist_trace_rag,
)
from exp.simulation.retrieval.tests.retrieval_test import _message_trace as _trace
from exp.simulation.specs import (
    CandidateCompletionReservation,
    SimulationSpec,
    WorldModelSettings,
    persist_simulation_completion_contract,
)
from exp.simulation.world_model import bind_fit_grounded_world_model, persist_grounded_world_model

_TIME = datetime(2026, 8, 12, tzinfo=UTC)


_COMPACT_MINING_SPEC = MiningSpec(fit_task_budget=12, held_out_task_budget=4)


def _compact_normalized_traces() -> TraceNormalizationResult:
    """Return the smallest practical corpus for mixed observed and simulated evaluation cells.

    Returns:
        Canonical traces with enough fit and held-out lineages to fill the focused mining spec.
    """
    return TraceNormalizationResult(
        traces=tuple(_trace(index) for index in range(20)),
        issues=(),
    )


def _bind_completed_build(
    project: ProjectStore,
    normalized: TraceNormalizationResult,
    *,
    revision: str,
    mining_spec: MiningSpec | None = None,
) -> ProjectBuildArtifacts:
    """Persist and select the exact grounded build consumed by model evaluation.

    Args:
        project: Initialized test project receiving the immutable build graph.
        normalized: Canonical real traces used for tasks and retrieval.
        revision: Exact source revision bound to every artifact.
        mining_spec: Optional representative-task budgets for the focused test.

    Returns:
        Completed project build pointers selected in ``project.toml``.
    """
    built = build_project(
        normalized,
        project,
        created_at=_TIME,
        code_revision=revision,
        mining_spec=mining_spec,
    )
    trace_input = artifact_input(built.artifacts.trace_dataset.manifest)
    task_input = built.review.task_set
    bindings = _lineage_bindings(built)
    serving = persist_trace_rag(
        project.artifacts,
        (trace_input,),
        bindings,
        created_at=_TIME,
        code_revision=revision,
        included_partitions=frozenset({"fit", "held_out"}),
    )
    fit = persist_trace_rag(
        project.artifacts,
        (trace_input,),
        bindings,
        created_at=_TIME,
        code_revision=revision,
        included_partitions=frozenset({"fit"}),
    )
    serving_input = artifact_input(serving.manifest)
    world = persist_grounded_world_model(
        project.artifacts,
        serving_input,
        model_alias="world-model-a",
        model=_snapshot("world-model-a"),
        created_at=_TIME,
        code_revision=revision,
        top_k=5,
    )
    completed = ProjectBuildArtifacts(
        trace_dataset=trace_input,
        task_set=task_input,
        serving_rag=serving_input,
        fit_rag=artifact_input(fit.manifest),
        world_model=artifact_input(world.manifest),
    )
    select_completed_build(project, completed, built.review)
    return completed


def _capabilities(alias: str) -> ModelCapabilities:
    """Return the exact frozen capabilities used by each focused model."""
    if alias == "embedder":
        return ModelCapabilities(supports_embeddings=True, supports_tools=False)
    return ModelCapabilities(context_window_tokens=100_000, maximum_output_tokens=32_000)


def _snapshot(alias: str) -> ModelSnapshot:
    """Freeze one model identity over the capabilities needed by text simulation.

    Args:
        alias: Stable local model alias.

    Returns:
        Deterministic fixture snapshot with the exact capability digest.
    """
    return ModelSnapshot(
        billing_source=BillingSource.CUSTOMER_MANAGED,
        provider="test",
        model_id=alias,
        revision="fixture",
        capabilities_sha256=_capabilities(alias).identity_sha256(),
        connection_sha256="b" * 64,
    )


def _resolved(alias: str, client: ModelClient) -> ResolvedModel:
    """Resolve one fake client with the same capabilities pinned by the test snapshot."""
    capabilities = _capabilities(alias)
    return ResolvedModel(
        alias=alias,
        snapshot=_snapshot(alias),
        capabilities=capabilities,
        client=client,
        embedding_client=None,
    )


def _priced_capabilities() -> ModelCapabilities:
    """Return completion capabilities carrying the explicit prices reservations verify."""
    return ModelCapabilities(
        supports_completions=True,
        context_window_tokens=100_000,
        maximum_output_tokens=32_000,
        input_cost_per_million_tokens_usd=1.0,
        output_cost_per_million_tokens_usd=1.0,
        cached_input_cost_per_million_tokens_usd=1.0,
        cache_write_cost_per_million_tokens_usd=1.0,
    )


def _priced_resolved(alias: str, client: ModelClient) -> ResolvedModel:
    """Resolve one fake completion client under reservation-verifiable priced capabilities."""
    return ResolvedModel(
        alias=alias,
        snapshot=_snapshot(alias),
        capabilities=_priced_capabilities(),
        client=client,
        embedding_client=None,
    )


def _completion_reservation(alias: str) -> CompletionCostReservation:
    """Freeze one conservative single-attempt completion reservation for ``alias``."""
    return completion_cost_reservation(
        model=_snapshot(alias),
        input_usd_per_million_tokens=1.0,
        output_usd_per_million_tokens=1.0,
        cached_input_usd_per_million_tokens=1.0,
        cache_write_usd_per_million_tokens=1.0,
        maximum_attempts=1,
        maximum_input_tokens=84_000,
        maximum_output_tokens=16_000,
        estimated_input_tokens=1_000,
    )


class _ReviewSupplier:
    """Persist one explicit approved rubric and sealed calibration, idempotently."""

    def __call__(
        self,
        project: ProjectStore,
        build: ProjectBuild,
        budget: EvaluationBudget,
    ) -> EvaluationJudge:
        """Persist or replay one exact approved rubric and calibration."""
        del budget
        if "rubric-a" not in project.artifacts.list_ids():
            task_input = build.review.task_set
            rubric = Rubric(
                schema_version=1,
                created_at=_TIME,
                inputs=(task_input,),
                code_revision="test-revision",
                rubric_id="rubric-a",
                dimensions=(
                    RubricDimension(
                        dimension_id="dimension-a",
                        name="Task success",
                        description="Whether the task was completed.",
                        min_score=0,
                        max_score=5,
                        anchors=(
                            ScoreAnchor(score=0, description="Score 0 outcome."),
                            ScoreAnchor(score=1, description="Score 1 outcome."),
                            ScoreAnchor(score=2, description="Score 2 outcome."),
                            ScoreAnchor(score=3, description="Score 3 outcome."),
                            ScoreAnchor(score=4, description="Score 4 outcome."),
                            ScoreAnchor(score=5, description="Score 5 outcome."),
                        ),
                    ),
                ),
                source_task_set_id=task_input.artifact_id,
                status="human_approved",
                approved_at=_TIME,
            )
            project.artifacts.write_json(
                artifact_id=rubric.rubric_id,
                artifact_type="rubric",
                envelope=rubric,
                files={"rubric.json": rubric},
            )
            tasks = load_task_set(project.artifacts, task_input.artifact_id).tasks
            _persist_calibration(
                project.artifacts,
                fit_lineages=tuple(
                    task.lineage_group_id for task in tasks if task.partition == "fit"
                ),
                held_out_lineages=tuple(
                    task.lineage_group_id for task in tasks if task.partition == "held_out"
                ),
            )
        return EvaluationJudge(rubric_id="rubric-a", calibration_id="calibration-a")


class _SetupSupplier:
    """Persist explicit production overlaps and model pricing."""

    def __call__(
        self,
        project: ProjectStore,
        build: ProjectBuild,
        review: EvaluationJudge,
        budget: EvaluationBudget,
    ) -> EvaluationSetup:
        """Persist reviewed evaluation inputs bound to the selected completed build.

        Args:
            project: Project owning the completed build and evaluation artifacts.
            build: Deterministic trace and task-set build reused by composition.
            review: Approved rubric and manual calibration identifiers.
            budget: Finite composition budget already validated by the workflow.

        Returns:
            Complete evaluation setup using the project's exact fit-only RAG pointer.
        """
        del review, budget
        completed = project.load_project().build
        assert completed is not None
        fit_index = load_rag_index(project.artifacts, completed.fit_rag.artifact_id).index
        tasks = load_task_set(project.artifacts, build.artifacts.task_set.task_set_id).tasks
        candidate = RoutedCandidateSnapshot(alias="candidate-a", model=_snapshot("candidate-a"))
        observed = []
        fit = tuple(task for task in tasks if task.partition == "fit")
        for index, task in enumerate(fit[:10]):
            rollout_id = f"production-{index:02d}"
            if rollout_id not in project.artifacts.list_ids():
                rollout = _production_rollout(
                    rollout_id,
                    cell_id=f"import-{index}",
                    task=task,
                    candidate=candidate.model,
                ).model_copy(update={"trace_id": task.source_trace_ids[0]})
                _persist_rollout(project.artifacts, rollout)
            observed.append(
                ObservedProductionCell(
                    task_id=task.task_id,
                    candidate_alias=candidate.alias,
                    repeat=0,
                    rollout_artifact_id=rollout_id,
                )
            )
        if "pricing-a" not in project.artifacts.list_ids():
            _persist_pricing(project.artifacts)
        production = EvaluationProtocol(
            protocol_id="protocol-production",
            evidence_source="production",
            agent_id="agent-a",
            simulator_id="production-import-v1",
            rubric_id="rubric-a",
            judge_calibration_id="calibration-a",
            pricing_snapshot_id="pricing-a",
        )
        world = EvaluationProtocol(
            protocol_id="protocol-world",
            evidence_source="world_model",
            agent_id="agent-a",
            simulator_id="text-world-model-v1",
            world_model=_snapshot("world-model-a"),
            simulator_prompt_id="world-model-text-v3",
            rubric_id="rubric-a",
            judge_calibration_id="calibration-a",
            pricing_snapshot_id="pricing-a",
        )
        return EvaluationSetup(
            candidates=(candidate,),
            observed_cells=tuple(observed),
            production_protocol=production,
            simulation_protocol=world,
            fit_rag_input=completed.fit_rag,
            pricing_snapshot_id="pricing-a",
            judgment_status="provisional",
            world_model_settings=WorldModelSettings(
                world_model_alias="world-model-a",
                grounded_world_model_input=completed.world_model,
                prompt_version="text-world-model-v3",
                query_embedding=EmbeddingCostReservation(
                    model=fit_index.embedder,
                    input_usd_per_million_tokens=0.0,
                    maximum_attempts=1,
                    maximum_input_tokens=10_000,
                ),
            ),
            agent_id="agent-a",
            seed=7,
            maximum_steps=2,
            maximum_concurrency=1,
        )


def _persist_two_candidate_pricing(project: ProjectStore) -> None:
    """Persist one pricing snapshot covering both routed candidate aliases.

    Args:
        project: Project store receiving the immutable pricing snapshot.
    """
    pricing = PricingSnapshot(
        schema_version=1,
        created_at=_TIME,
        code_revision="test-revision",
        pricing_snapshot_id="pricing-two",
        candidate_prices=tuple(
            CandidateTokenPrice(
                candidate_alias=alias,
                input_usd_per_million_tokens=1.0,
                output_usd_per_million_tokens=2.0,
            )
            for alias in ("candidate-a", "candidate-b")
        ),
    )
    project.artifacts.write_json(
        artifact_id=pricing.pricing_snapshot_id,
        artifact_type="pricing-snapshot",
        envelope=pricing,
        files={"pricing.json": pricing},
    )


class _ReservedSetupSupplier(_SetupSupplier):
    """Add a second routed candidate and a persisted exact completion reservation contract."""

    def __call__(
        self,
        project: ProjectStore,
        build: ProjectBuild,
        review: EvaluationJudge,
        budget: EvaluationBudget,
    ) -> EvaluationSetup:
        """Persist the reviewed two-candidate setup and its frozen completion reservations.

        Args:
            project: Project owning the completed build and evaluation artifacts.
            build: Deterministic trace and task-set build reused by composition.
            review: Approved rubric and manual calibration identifiers.
            budget: Finite composition budget already validated by the workflow.

        Returns:
            Evaluation setup whose simulation binds a persisted completion contract.
        """
        setup = super().__call__(project, build, review, budget)
        if "pricing-two" not in project.artifacts.list_ids():
            _persist_two_candidate_pricing(project)
        _contract, contract_input = persist_simulation_completion_contract(
            project.artifacts,
            inputs=(),
            candidate_requests=(
                CandidateCompletionReservation(
                    candidate_alias="candidate-a",
                    request=_completion_reservation("candidate-a"),
                ),
                CandidateCompletionReservation(
                    candidate_alias="candidate-b",
                    request=_completion_reservation("candidate-b"),
                ),
            ),
            world_model_alias="world-model-a",
            world_model_request=_completion_reservation("world-model-a"),
            maximum_attempts=1,
            created_at=_TIME,
            code_revision="test-revision",
        )
        return setup.model_copy(
            update={
                "candidates": (
                    *setup.candidates,
                    RoutedCandidateSnapshot(alias="candidate-b", model=_snapshot("candidate-b")),
                ),
                "pricing_snapshot_id": "pricing-two",
                "production_protocol": setup.production_protocol.model_copy(
                    update={"pricing_snapshot_id": "pricing-two"}
                ),
                "simulation_protocol": setup.simulation_protocol.model_copy(
                    update={"pricing_snapshot_id": "pricing-two"}
                ),
                "simulation_completion_input": contract_input,
            }
        )


class _Judge:
    """Return one stable score while counting actual dispatches."""

    def __init__(self) -> None:
        """Initialize dispatch counters and optional failure injection."""
        self.calls = 0
        self.log: list[tuple[str, bool]] = []
        self.fail_on_call: int | None = None
        self.raise_after_lock: list[Exception] = []

    def judge_persisted(
        self,
        store: ProjectStore,
        *,
        rollout_artifact_id: str,
        rubric_artifact_id: str,
        calibration_artifact_id: str,
    ) -> Judgment:
        """Persist one stable judgment unless the configured call must fail."""
        self.calls += 1
        if self.calls == self.fail_on_call:
            raise RuntimeError("simulated judgment dispatch interruption")
        rollout_value = read_rollout(store.artifacts, rollout_artifact_id)[0]
        locked = any(
            artifact_id.startswith("router-policy-lock-")
            for artifact_id in store.artifacts.list_ids()
        )
        if locked and self.raise_after_lock:
            raise self.raise_after_lock.pop(0)
        self.log.append((rollout_value.cell_id or "observed", locked))
        rollout = store.artifacts.read(rollout_artifact_id)
        rubric = store.artifacts.read(rubric_artifact_id)
        calibration = store.artifacts.read(calibration_artifact_id)
        calibration_value = read_calibration(store.artifacts, calibration_artifact_id)[0]
        inputs = tuple(
            sorted(
                map(artifact_input, (rollout.manifest, rubric.manifest, calibration.manifest)),
                key=lambda item: item.artifact_id,
            )
        )
        return Judgment(
            schema_version=1,
            created_at=_TIME,
            inputs=inputs,
            code_revision="test-revision",
            judgment_id=stable_id(
                "judgment",
                {"rollout": rollout_artifact_id, "rubric": rubric_artifact_id},
            ),
            rollout_id=rollout_artifact_id,
            rubric_id=rubric_artifact_id,
            calibration_id=calibration_artifact_id,
            judge_model=calibration_value.judge_model,
            judge_prompt_id=calibration_value.judge_prompt_id,
            judge_prompt_sha256=calibration_value.judge_prompt_sha256,
            dimensions=(
                DimensionJudgment(
                    dimension_id="dimension-a",
                    raw_score=4,
                    calibrated_score=4.0,
                    min_score=0,
                    max_score=5,
                    rationale="Deterministic workflow score.",
                ),
            ),
            overall_score=0.8,
            judge_economics=OperationEconomics(),
        )


class _SimulatorFactory:
    """Bind the real text simulator to deterministic explicit fake model clients."""

    def __init__(self) -> None:
        """Initialize deterministic candidate and world-model simulators."""
        self.log: list[tuple[tuple[str, ...], bool]] = []
        self.candidate = _ScriptedClient(
            [_response("Resolved.", snapshot=_snapshot("candidate-a"), cost=0.01)] * 80
        )
        self.world = _ScriptedClient(
            [
                _response(
                    '{"message":"Done.","terminal":true}',
                    snapshot=_snapshot("world-model-a"),
                    cost=0.01,
                )
            ]
            * 80
        )

    def __call__(self, project: ProjectStore, plan: EvaluationPlan) -> Simulator:
        """Bind the real text simulator to the project's exact completed fit RAG.

        Args:
            project: Project owning the completed immutable build graph.
            plan: Frozen evaluation plan selected for simulation.

        Returns:
            Logging adapter around the grounded text simulator.
        """
        completed = project.load_project().build
        assert completed is not None
        fit_retriever = load_fit_rag_retriever(project.artifacts, completed.fit_rag)
        world_model = _resolved("world-model-a", cast(ModelClient, self.world))
        simulator = WorldModelSimulator(
            store=project.artifacts,
            evaluation_plan=plan,
            evaluation_plan_input=artifact_input(project.artifacts.read(plan.plan_id).manifest),
            task_set_input=artifact_input(project.artifacts.read(plan.task_set_id).manifest),
            fit_rag_input=completed.fit_rag,
            fit_retriever=fit_retriever,
            candidate_models={
                "candidate-a": _resolved("candidate-a", cast(ModelClient, self.candidate))
            },
            world_models={"world-model-a": world_model},
            grounded_world_models={
                "world-model-a": bind_fit_grounded_world_model(
                    project.artifacts,
                    completed.world_model,
                    client=world_model.client,
                    capabilities=world_model.capabilities,
                    fit_retriever=fit_retriever,
                )
            },
            agent_factory=_OneTurnAgent,
            clock=lambda: _TIME,
            monotonic=lambda: 1.0,
        )
        return _LoggingSimulator(project, simulator, self.log)


class _LoggingSimulator:
    """Record phase cell IDs and lock state before delegating to the real simulator."""

    def __init__(
        self,
        project: ProjectStore,
        simulator: WorldModelSimulator,
        log: list[tuple[tuple[str, ...], bool]],
    ) -> None:
        """Store the delegated simulator and phase observation log."""
        self.project = project
        self.simulator = simulator
        self.log = log

    def run(self, spec: SimulationSpec) -> SimulationArtifactSet:
        """Record policy-lock state and delegate one simulation phase."""
        locked = any(
            artifact_id.startswith("router-policy-lock-")
            for artifact_id in self.project.artifacts.list_ids()
        )
        self.log.append((spec.cell_ids, locked))
        return self.simulator.run(spec)


class _TargetedTransportFailureClient(_ScriptedClient):
    """Scripted second candidate whose dispatch for one exact task fails in transport."""

    def __init__(
        self,
        responses: list[ModelResponse],
        failing_instruction: str,
        *,
        maximum_failures: int | None = None,
    ) -> None:
        """Store scripted answers plus the instruction whose dispatch fails in transport.

        Args:
            responses: Responses served in order for every other task.
            failing_instruction: Exact task instruction whose dispatch fails.
            maximum_failures: Failures injected before the target recovers; None fails forever.
        """
        super().__init__(responses)
        self._failing_instruction = failing_instruction
        self._maximum_failures = maximum_failures
        self.failures = 0

    def complete(self, request: ModelRequest) -> ModelResponse:
        """Fail the targeted task at the transport level until its scripted recovery.

        Args:
            request: Candidate request emitted by the recording boundary.

        Returns:
            The next scripted response for a non-targeted or recovered task.

        Raises:
            ProviderTransportError: A targeted dispatch before the scripted recovery.
        """
        if request.messages[0].content == self._failing_instruction and (
            self._maximum_failures is None or self.failures < self._maximum_failures
        ):
            self.requests.append(request)
            self.failures += 1
            raise ProviderTransportError("connection reset by provider")
        return super().complete(request)


class _CapExhaustedSimulatorFactory(_SimulatorFactory):
    """Simulator factory whose second candidate fails one task's dispatch in transport."""

    def __init__(self, failing_instruction: str, *, maximum_failures: int | None = None) -> None:
        """Target one task with a second-candidate transport failure.

        Args:
            failing_instruction: Exact task instruction whose dispatch fails.
            maximum_failures: Failures injected before the target recovers; None fails forever.
        """
        super().__init__()
        self.candidate = _ScriptedClient(
            [_response("Resolved.", snapshot=_snapshot("candidate-a"), cost=0.01)] * 200
        )
        self.failing = _TargetedTransportFailureClient(
            [_response("Resolved.", snapshot=_snapshot("candidate-b"), cost=0.01)] * 200,
            failing_instruction,
            maximum_failures=maximum_failures,
        )
        self.world = _ScriptedClient(
            [
                _response(
                    '{"message":"Done.","terminal":true}',
                    snapshot=_snapshot("world-model-a"),
                    cost=0.01,
                )
            ]
            * 400
        )

    def __call__(self, project: ProjectStore, plan: EvaluationPlan) -> Simulator:
        """Bind the grounded text simulator to the project's frozen completion contract.

        Args:
            project: Project owning the completed immutable build graph.
            plan: Frozen evaluation plan selected for simulation.

        Returns:
            Logging adapter around the reservation-bound grounded text simulator.
        """
        completed = project.load_project().build
        assert completed is not None
        fit_retriever = load_fit_rag_retriever(project.artifacts, completed.fit_rag)
        world_model = _priced_resolved("world-model-a", cast(ModelClient, self.world))
        contract_id = next(
            artifact_id
            for artifact_id in project.artifacts.list_ids()
            if project.artifacts.read(artifact_id).manifest.artifact_type
            == "simulation-completion-contract"
        )
        simulator = WorldModelSimulator(
            store=project.artifacts,
            evaluation_plan=plan,
            evaluation_plan_input=artifact_input(project.artifacts.read(plan.plan_id).manifest),
            task_set_input=artifact_input(project.artifacts.read(plan.task_set_id).manifest),
            fit_rag_input=completed.fit_rag,
            fit_retriever=fit_retriever,
            candidate_models={
                "candidate-a": _priced_resolved("candidate-a", cast(ModelClient, self.candidate)),
                "candidate-b": _priced_resolved("candidate-b", cast(ModelClient, self.failing)),
            },
            world_models={"world-model-a": world_model},
            grounded_world_models={
                "world-model-a": bind_fit_grounded_world_model(
                    project.artifacts,
                    completed.world_model,
                    client=world_model.client,
                    capabilities=world_model.capabilities,
                    fit_retriever=fit_retriever,
                )
            },
            agent_factory=_OneTurnAgent,
            completion_contract_input=artifact_input(project.artifacts.read(contract_id).manifest),
            clock=lambda: _TIME,
            monotonic=lambda: 1.0,
        )
        return _LoggingSimulator(project, simulator, self.log)


def _persist_pricing(store: ArtifactStore) -> None:
    """Persist the exact single-candidate pricing identity."""
    pricing = PricingSnapshot(
        schema_version=1,
        created_at=_TIME,
        code_revision="test-revision",
        pricing_snapshot_id="pricing-a",
        candidate_prices=(
            CandidateTokenPrice(
                candidate_alias="candidate-a",
                input_usd_per_million_tokens=1.0,
                output_usd_per_million_tokens=2.0,
            ),
        ),
    )
    store.write_json(
        artifact_id=pricing.pricing_snapshot_id,
        artifact_type="pricing-snapshot",
        envelope=pricing,
        files={"pricing.json": pricing},
    )
