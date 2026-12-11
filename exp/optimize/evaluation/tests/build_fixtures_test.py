"""Deterministic build fixtures for evaluation regressions."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import cast

from exp.common.core.artifacts import SourceIdentity
from exp.common.models import (
    AssistantAction,
    BillingSource,
    ConnectionConfig,
    Embedding,
    ModelCapabilities,
    ModelCatalog,
    ModelFinishReason,
    ModelRecord,
    ModelRequest,
    ModelResponse,
    ModelRoles,
    ModelSnapshot,
    NumericMeasurement,
    OperationEconomics,
    Usage,
    write_model_catalog,
)
from exp.common.project import (
    AgentConfiguration,
    ProjectConfig,
    ProjectModelConfiguration,
    ProjectStore,
)
from exp.common.traces import Trace, TraceOutcome, TraceSource, TraceSpan
from exp.common.traces.ingest.model_identity import (
    normalized_capabilities_sha256,
    normalized_model_identity_evidence,
)
from exp.common.traces.ingest.otlp import TraceNormalizationResult
from exp.optimize.evaluation.grounding.indexing import (
    build_grounded_artifacts as _build_grounded_artifacts,
)
from exp.optimize.evaluation.judging.artifacts import (
    read_review_state,
)
from exp.optimize.evaluation.judging.contracts import (
    ManualJudgeLabel,
)
from exp.optimize.evaluation.judging.service import (
    calibrate_manual_judge,
    commit_manual_judge_setup,
    estimate_manual_judge_budget,
    prepare_manual_judge_calibration,
    prepare_manual_judge_setup,
)
from exp.runtime.models import (
    CapabilityRequirement,
    CatalogRoleName,
    ResolvedModel,
    RuntimeModelCatalog,
)
from exp.simulation.build import build_project, select_completed_build
from exp.simulation.mining.service import MiningSpec

_TIME = datetime(2026, 8, 14, tzinfo=UTC)


_REVISION = "a" * 40


@dataclass
class _ProviderState:
    """Shared counters for deterministic provider and credential boundaries.

    Attributes:
        credential_resolutions: Number of client constructions requiring credentials.
        embedding_calls: Recorded embedding input batches.
        completion_calls: Recorded alias and request pairs.
    """

    credential_resolutions: int = 0
    embedding_calls: list[tuple[str, ...]] = field(default_factory=list)
    completion_calls: list[tuple[str, ModelRequest]] = field(default_factory=list)


class _EmbeddingClient:
    """Return deterministic unit vectors while recording every provider-shaped call."""

    def __init__(self, state: _ProviderState) -> None:
        """Bind shared provider counters.

        Args:
            state: Mutable test-only provider call log.
        """
        self._state = state

    def embed(self, texts: Sequence[str]) -> tuple[Embedding, ...]:
        """Return stable four-dimensional unit vectors.

        Args:
            texts: Exact embedding batch.

        Returns:
            One deterministic unit vector for every input.
        """
        self._state.embedding_calls.append(tuple(texts))
        values = []
        for text in texts:
            raw = tuple(float(value + 1) for value in hashlib.sha256(text.encode()).digest()[:4])
            norm = math.sqrt(sum(value * value for value in raw))
            values.append(Embedding(values=tuple(value / norm for value in raw)))
        return tuple(values)


class _CompletionClient:
    """Return deterministic candidate, world-model, or judge protocol responses."""

    def __init__(self, alias: str, model: ModelSnapshot, state: _ProviderState) -> None:
        """Bind one alias, exact model identity, and shared counters.

        Args:
            alias: Catalog alias whose protocol response is produced.
            model: Exact response model identity.
            state: Mutable test-only provider call log.
        """
        self._alias = alias
        self._model = model
        self._state = state

    def complete(self, request: ModelRequest) -> ModelResponse:
        """Return one schema-valid, zero-dollar observed response.

        Args:
            request: Exact provider-neutral request.

        Returns:
            Candidate text, terminal world transition, or structured judge JSON.
        """
        self._state.completion_calls.append((self._alias, request))
        if self._alias == "world":
            content = json.dumps({"message": "", "terminal": True})
        elif self._alias == "judge":
            visible = request.messages[-1].content or ""
            span_ids = re.findall(r'"span_id":\s*"([^"]+)"', visible)
            assert span_ids
            content = json.dumps(
                {
                    "dimensions": [
                        {
                            "dimension_id": "task-success",
                            "raw_score": 1,
                            "rationale": "The visible response resolves the task.",
                        }
                    ]
                }
            )
        else:
            content = "Resolved the support request."
        return ModelResponse(
            output=AssistantAction(content=content),
            model=self._model,
            economics=OperationEconomics(
                usage=Usage(input_tokens=8, output_tokens=4, cached_input_tokens=0),
                cost_usd=NumericMeasurement(value=0.0, provenance="observed"),
            ),
            finish_reason=ModelFinishReason.COMPLETED,
        )


class _RuntimeCatalog:
    """Resolve exact catalog identities to deterministic local provider clients."""

    def __init__(self, catalog: ModelCatalog, state: _ProviderState) -> None:
        """Bind current catalog metadata and shared call counters.

        Args:
            catalog: Current secret-free local catalog.
            state: Mutable test-only provider call log.
        """
        self._catalog_value = catalog
        self._static = RuntimeModelCatalog(catalog, environment={})
        self._state = state

    def snapshot(self, alias: str) -> tuple[ModelSnapshot, ModelCapabilities]:
        """Return static model identity without credentials.

        Args:
            alias: Current catalog alias.

        Returns:
            Exact model snapshot and capabilities.
        """
        return self._static.snapshot(alias)

    def resolve(self, alias: str, *, role: CatalogRoleName | None = None) -> ResolvedModel:
        """Construct one deterministic runtime client after recording credential resolution.

        Args:
            alias: Current catalog alias.
            role: Optional role, ignored by this deterministic fixture.

        Returns:
            Exact resolved completion and optional embedding clients.
        """
        del role
        self._state.credential_resolutions += 1
        snapshot, capabilities = self.snapshot(alias)
        completion = _CompletionClient(alias, snapshot, self._state)
        embedding = _EmbeddingClient(self._state) if capabilities.supports_embeddings else None
        return ResolvedModel(alias, snapshot, capabilities, completion, embedding)

    def preflight(
        self,
        alias: str,
        _requirement: CapabilityRequirement | None = None,
        *,
        role: CatalogRoleName | None = None,
    ) -> ResolvedModel:
        """Reuse deterministic resolution for locally verified fixture capabilities.

        Args:
            alias: Current catalog alias.
            _requirement: Production capability requirement already represented by fixture data.
            role: Optional role, ignored by this deterministic fixture.

        Returns:
            Exact deterministic resolved model.
        """
        del role
        return self.resolve(alias)

    def with_catalog(self, catalog: ModelCatalog) -> _RuntimeCatalog:
        """Return an equivalent resolver over the post-confirmation catalog.

        Args:
            catalog: Confirmed candidate-inclusive catalog.

        Returns:
            New resolver sharing the same provider counters.
        """
        return _RuntimeCatalog(catalog, self._state)


def _completed_project(
    tmp_path: Path,
    *,
    agent: AgentConfiguration | None = None,
    inferred_identity: bool = False,
    without_identity: bool = False,
) -> tuple[ProjectStore, ModelCatalog, _ProviderState]:
    """Create one exact completed build with candidate-attributed real traces.

    Args:
        tmp_path: Isolated local EXP root.
        agent: Optional exact custom agent configuration frozen during build.
        inferred_identity: Whether source model digests use telemetry fallbacks rather than the
            selected catalog snapshot.
        without_identity: Whether every source span intentionally omits generator identity.

    Returns:
        Completed project, catalog, and shared provider counters.
    """
    catalog = _catalog()
    state = _ProviderState()
    root = tmp_path / ".exp"
    root.mkdir()
    write_model_catalog(root / "models.toml", catalog)
    store = ProjectStore(root, "support")
    store.initialize(
        ProjectConfig(
            project_id="support",
            agent=agent,
            models=ProjectModelConfiguration(
                world_model="world",
                judge="judge",
                embedder="embedder",
            ),
        )
    )
    runtime = _RuntimeCatalog(catalog, state)
    candidate_model, _capabilities = runtime.snapshot("candidate-a")
    recorded_model = (
        candidate_model.model_copy(
            update={
                "capabilities_sha256": normalized_capabilities_sha256(
                    {},
                    candidate_model.provider,
                    candidate_model.model_id,
                    candidate_model.revision,
                    error_type=ValueError,
                ),
                "connection_sha256": ConnectionConfig(
                    provider=candidate_model.provider
                ).identity_sha256(),
            }
        )
        if inferred_identity
        else candidate_model
    )
    traces = tuple(_trace(index, recorded_model) for index in range(12))
    if without_identity:
        traces = tuple(
            trace.model_copy(
                update={
                    "spans": tuple(span.model_copy(update={"model": None}) for span in trace.spans)
                }
            )
            for trace in traces
        )
    built = build_project(
        TraceNormalizationResult(
            traces=traces,
            issues=(),
            identity_evidence=(
                normalized_model_identity_evidence(traces) if inferred_identity else None
            ),
        ),
        store,
        created_at=_TIME,
        code_revision=_REVISION,
        mining_spec=MiningSpec(
            fit_task_budget=2,
            held_out_task_budget=1,
            semantic_duplicate_threshold=1.0,
        ),
    )
    world_snapshot, _world_capabilities = runtime.snapshot("world")
    completed = _build_grounded_artifacts(
        store,
        built,
        world_alias="world",
        world_snapshot=world_snapshot,
        resolved_embedder=runtime.resolve("embedder"),
        top_k=2,
    )
    select_completed_build(store, completed, built.review)
    return store, catalog, state


def _approve_manual_judge(
    store: ProjectStore,
    catalog: ModelCatalog,
    state: _ProviderState,
    *,
    runtime_catalog: RuntimeModelCatalog | None = None,
) -> None:
    """Persist one explicitly approved real-trace judge calibration.

    Args:
        store: Completed project store.
        catalog: Exact build-time catalog.
        state: Shared provider counters.
        runtime_catalog: Optional resolver matching alternate catalog aliases.
    """
    if read_review_state(store) is None:
        setup_plan = prepare_manual_judge_setup(
            store,
            catalog,
            preview_count=1,
            created_at=_TIME,
            code_revision=_REVISION,
        )
        commit_manual_judge_setup(store, setup_plan, confirmed=True)
    plan = prepare_manual_judge_calibration(store, sample_size=2)
    labels = tuple(
        ManualJudgeLabel(
            trace_id=trace.trace_id,
            dimension_id="task-success",
            score=1,
        )
        for trace in plan.traces
    )
    judge_alias = catalog.roles.judge
    assert judge_alias is not None
    capabilities = catalog.models[judge_alias].capabilities
    assert capabilities is not None
    assert capabilities.input_cost_per_million_tokens_usd is not None
    assert capabilities.output_cost_per_million_tokens_usd is not None
    assert capabilities.context_window_tokens is not None
    budget = estimate_manual_judge_budget(
        plan,
        input_usd_per_million_tokens=capabilities.input_cost_per_million_tokens_usd,
        output_usd_per_million_tokens=capabilities.output_cost_per_million_tokens_usd,
        maximum_input_tokens_per_call=min(
            32_768,
            capabilities.context_window_tokens - 4_096,
        ),
        maximum_cost_usd=100.0,
    )
    runtime = runtime_catalog or cast(RuntimeModelCatalog, _RuntimeCatalog(catalog, state))
    calibrate_manual_judge(
        store,
        runtime,
        plan,
        labels,
        budget,
        spend_consented=True,
        approve=False,
        accept_insufficient_labels=True,
        created_at=_TIME,
        code_revision=_REVISION,
    )
    approved = calibrate_manual_judge(
        store,
        runtime,
        plan,
        labels,
        budget,
        spend_consented=True,
        approve=True,
        accept_insufficient_labels=True,
        created_at=_TIME + timedelta(seconds=1),
        code_revision=_REVISION,
    )
    assert approved.approved_calibration is not None


def _catalog() -> ModelCatalog:
    """Return complete build roles and two evaluation candidate aliases."""
    completion = ModelCapabilities(
        supports_completions=True,
        supports_tools=False,
        supports_structured_output=True,
        context_window_tokens=128_000,
        maximum_output_tokens=32_000,
        input_cost_per_million_tokens_usd=1.0,
        output_cost_per_million_tokens_usd=2.0,
        cached_input_cost_per_million_tokens_usd=0.5,
        cache_write_cost_per_million_tokens_usd=1.5,
    )
    embedding = ModelCapabilities(
        supports_embeddings=True,
        input_cost_per_million_tokens_usd=0.1,
    )
    return ModelCatalog(
        connections={
            "provider": ConnectionConfig(provider="openai", api_key_env="FIXTURE_API_KEY")
        },
        models={
            **{
                alias: ModelRecord(
                    billing_source=BillingSource.CUSTOMER_MANAGED,
                    connection="provider",
                    model=alias,
                    capabilities=completion,
                )
                for alias in ("candidate-a", "candidate-b", "world", "judge")
            },
            "embedder": ModelRecord(
                billing_source=BillingSource.CUSTOMER_MANAGED,
                connection="provider",
                model="embedder",
                capabilities=embedding,
            ),
        },
        roles=ModelRoles(world_model="world", judge="judge", embedder="embedder"),
    )


def _trace(index: int, model: ModelSnapshot) -> Trace:
    """Return one real two-turn trace attributed to the selected incumbent model.

    Args:
        index: Unique trace and lineage index.
        model: Exact incumbent provider model snapshot.

    Returns:
        Successful canonical trace with one retrievable real transition.
    """
    started = _TIME + timedelta(minutes=index)
    suffix = "".join(chr(ord("a") + value) for value in divmod(index, 26))
    first_attributes = {
        "gen_ai.operation.name": "chat",
        "gen_ai.input.messages": json.dumps(
            [{"role": "user", "content": f"Handle unique support request {suffix}"}]
        ),
        "gen_ai.output.messages": json.dumps(
            [{"role": "assistant", "content": "What account email?"}]
        ),
    }
    second_attributes = {
        "gen_ai.operation.name": "chat",
        "gen_ai.input.messages": json.dumps(
            [
                {"role": "assistant", "content": "What account email?"},
                {"role": "user", "content": f"customer-{suffix}@example.test"},
            ]
        ),
        "gen_ai.output.messages": json.dumps(
            [{"role": "assistant", "content": "Reset instructions sent."}]
        ),
    }
    return Trace(
        trace_id=f"trace-{index}",
        conversation_id=f"conversation-{index}",
        task=f"Handle unique support request {suffix}",
        spans=(
            TraceSpan(
                span_id=f"span-{index}-a",
                name="agent.model_call",
                started_at=started,
                ended_at=started + timedelta(seconds=1),
                attributes=first_attributes,
                model=model,
            ),
            TraceSpan(
                span_id=f"span-{index}-b",
                name="agent.model_call",
                started_at=started + timedelta(seconds=2),
                ended_at=started + timedelta(seconds=3),
                attributes=second_attributes,
                model=model,
            ),
        ),
        outcome=TraceOutcome(status="success"),
        source=TraceSource(
            identity=SourceIdentity(
                kind="otlp",
                source_id="fixture.otlp.jsonl",
                sha256="a" * 64,
            ),
            semantic_convention_version="1.37.0",
        ),
    )
