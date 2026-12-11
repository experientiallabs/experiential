"""Compose immutable evaluation evidence, retrieval indexes, and grounded model bindings."""

from dataclasses import dataclass

from exp.common.models import ModelCapabilities, ModelCatalog, ModelSnapshot
from exp.common.progress import ProgressHook, qualified, report
from exp.common.project import (
    ProjectBuildArtifacts,
    ProjectModelConfiguration,
    ProjectStore,
    artifact_input,
)
from exp.optimize.evaluation.grounding.checkpoints import (
    reuse_completed_grounded_artifacts,
    save_grounded_checkpoint,
)
from exp.optimize.evaluation.grounding.embedding_admission import admitted_embeddings
from exp.runtime.models import CapabilityRequirement, ResolvedModel, RuntimeModelCatalog
from exp.runtime.models.preflight import preflight_capabilities
from exp.runtime.models.providers.transport import RetryPolicy
from exp.simulation.build import ProjectBuild, select_completed_build
from exp.simulation.retrieval import RAGEmbedderBinding, RAGLineageBinding, persist_trace_rag
from exp.simulation.retrieval.embedding import RAGEmbeddingCache
from exp.simulation.retrieval.embedding_inputs import (
    embedding_chunk_bytes,
    plan_rag_embedding_inputs,
)
from exp.simulation.retrieval.transitions import extract_real_transitions
from exp.simulation.world_model.artifact import persist_grounded_world_model


@dataclass(frozen=True)
class GroundedBuildCompletion:
    """One selected grounded build and whether provider work was replayed.

    Attributes:
        artifacts: Exact selected trace, task, retrieval, and world-model references.
        reused: Whether matching completed artifacts avoided new provider work.
    """

    artifacts: ProjectBuildArtifacts
    reused: bool


def selected_roles(
    catalog: ModelCatalog,
    *,
    world_model: str | None,
    judge: str | None,
    embedder: str | None,
) -> ProjectModelConfiguration:
    """Validate independent project overrides against available model aliases.

    Args:
        catalog: Complete shared model catalog.
        world_model: Optional project-specific world-model alias.
        judge: Optional project-specific judge alias.
        embedder: Optional project-specific embedder alias.

    Returns:
        Frozen role selections for the project build.

    Raises:
        ValueError: A required role is absent or names an unknown alias.
    """
    selected = {
        "world_model": world_model or catalog.roles.world_model,
        "judge": judge or catalog.roles.judge,
        "embedder": embedder or catalog.roles.embedder,
    }
    missing = tuple(name for name, alias in selected.items() if alias is None)
    if missing:
        raise ValueError("missing required build roles: " + ", ".join(missing))
    unknown = tuple(
        f"{name}={alias}" for name, alias in selected.items() if alias not in catalog.models
    )
    if unknown:
        raise ValueError("build roles name unknown aliases: " + ", ".join(unknown))
    return ProjectModelConfiguration(
        world_model=str(selected["world_model"]),
        judge=str(selected["judge"]),
        embedder=str(selected["embedder"]),
        candidates=(),
    )


def validated_role_snapshots(
    runtime_catalog: RuntimeModelCatalog,
    selected: ProjectModelConfiguration,
) -> tuple[ModelSnapshot, ModelSnapshot, ModelCapabilities]:
    """Validate build roles from catalog metadata without reading credentials.

    Args:
        runtime_catalog: Resolver used only for static model snapshots.
        selected: Frozen world-model, judge, and embedder aliases.

    Returns:
        World-model snapshot, embedder snapshot, and embedder capabilities.

    Raises:
        ModelCapabilityError: The embedder explicitly declares no embedding support.
        ModelConnectionError: A selected alias or provider is unsupported.
    """
    world_snapshot, _world_capabilities = runtime_catalog.snapshot(selected.world_model)
    runtime_catalog.snapshot(selected.judge)
    embedder_snapshot, embedder_capabilities = runtime_catalog.snapshot(selected.embedder)
    preflight_capabilities(
        selected.embedder,
        embedder_capabilities,
        CapabilityRequirement(requires_embeddings=True),
    )
    return world_snapshot, embedder_snapshot, embedder_capabilities


def embedding_cost_ceiling(
    completed: ProjectBuild,
    capabilities: ModelCapabilities,
) -> float | None:
    """Bound retry-inclusive embedding spend from the exact rendered retrieval inputs.

    Args:
        completed: Persisted trace and task build whose transitions will be embedded.
        capabilities: Static embedder capabilities and price metadata.

    Returns:
        Conservative USD ceiling across serving and fit-only index construction, or ``None``
        when the embedder has no catalog input price and the spend cannot be estimated.
    """
    price = capabilities.input_cost_per_million_tokens_usd
    if price is None:
        return None
    bindings = lineage_bindings(completed)
    traces = completed.artifacts.trace_dataset.traces
    serving = extract_real_transitions(
        traces,
        bindings,
        included_partitions=frozenset({"fit", "held_out"}),
    )
    # Fit is a strict subset of serving. The same invocation reuses exact text vectors across
    # indexes, without sharing transition membership or observations between partitions.
    plan = plan_rag_embedding_inputs(
        tuple(transition.key_text for transition in serving),
        maximum_chunk_bytes=embedding_chunk_bytes(capabilities.context_window_tokens),
    )
    maximum_input_tokens = plan.maximum_input_tokens * RetryPolicy().maximum_attempts
    return maximum_input_tokens * price / 1_000_000


def build_grounded_artifacts(
    store: ProjectStore,
    completed: ProjectBuild,
    *,
    world_alias: str,
    world_snapshot: ModelSnapshot,
    resolved_embedder: ResolvedModel,
    top_k: int,
    progress: ProgressHook | None = None,
) -> ProjectBuildArtifacts:
    """Build serving and fit-only RAG plus the executable world-model binding.

    Args:
        store: Project artifact store receiving immutable outputs.
        completed: Persisted trace and task build.
        world_alias: Configured world-model alias persisted on the artifact.
        world_snapshot: Secret-free world-model identity.
        resolved_embedder: Exact provider embedding binding.
        top_k: Default number of retrieved transitions.
        progress: Optional observer of embedding, RAG, and grounded-model stages.

    Returns:
        Exact manifest pointers for every completed build output.

    An embedder without a catalog input price binds at a zero reservation price: the operator
    already accepted the undefined cost at the consent boundary, so the internal embedding
    ledger tracks tokens without enforcing a spend ceiling.
    """
    created_at = completed.artifacts.trace_dataset.dataset.created_at
    revision = completed.review.code_revision
    trace_input = artifact_input(completed.artifacts.trace_dataset.manifest)
    task_input = artifact_input(
        store.artifacts.read(completed.artifacts.task_set.task_set_id).manifest
    )
    bindings = lineage_bindings(completed)
    assert resolved_embedder.embedding_client is not None
    embedding_price = resolved_embedder.capabilities.input_cost_per_million_tokens_usd
    rag_embedder = RAGEmbedderBinding(
        client=resolved_embedder.embedding_client,
        snapshot=resolved_embedder.snapshot,
        maximum_attempts=RetryPolicy().maximum_attempts,
        input_usd_per_million_tokens=0.0 if embedding_price is None else embedding_price,
        maximum_input_tokens=resolved_embedder.capabilities.context_window_tokens,
    )
    embedding_cache = RAGEmbeddingCache(
        rag_embedder,
        maximum_chunk_bytes=embedding_chunk_bytes(rag_embedder.maximum_input_tokens),
    )
    serving = persist_trace_rag(
        store.artifacts,
        (trace_input,),
        bindings,
        created_at=created_at,
        code_revision=revision,
        embedder=rag_embedder,
        default_top_k=top_k,
        included_partitions=frozenset({"fit", "held_out"}),
        progress=qualified(progress, "serving index"),
        embedding_cache=embedding_cache,
    )
    fit = persist_trace_rag(
        store.artifacts,
        (trace_input,),
        bindings,
        created_at=created_at,
        code_revision=revision,
        embedder=rag_embedder,
        default_top_k=top_k,
        included_partitions=frozenset({"fit"}),
        progress=qualified(progress, "fit-only index"),
        embedding_cache=embedding_cache,
    )
    report(progress, "grounded model")
    world = persist_grounded_world_model(
        store.artifacts,
        artifact_input(serving.manifest),
        model_alias=world_alias,
        model=world_snapshot,
        created_at=created_at,
        code_revision=revision,
        top_k=top_k,
    )
    return ProjectBuildArtifacts(
        trace_dataset=trace_input,
        task_set=task_input,
        serving_rag=artifact_input(serving.manifest),
        fit_rag=artifact_input(fit.manifest),
        world_model=artifact_input(world.manifest),
    )


def complete_grounded_build(
    store: ProjectStore,
    completed: ProjectBuild,
    *,
    selected: ProjectModelConfiguration,
    runtime_catalog: RuntimeModelCatalog,
    world_snapshot: ModelSnapshot,
    embedder_snapshot: ModelSnapshot,
    top_k: int,
    estimate: float | None,
    maximum_build_cost_usd: float,
    provider_spend_authorized: bool,
    progress: ProgressHook | None = None,
    trace_import_id: str | None = None,
    trace_source: str | None = None,
) -> GroundedBuildCompletion:
    """Select matching grounded artifacts or execute their bounded embedding work.

    Args:
        store: Project receiving or replaying the completed build selection.
        completed: Deterministic trace and representative-task evidence.
        selected: Exact project role aliases.
        runtime_catalog: Catalog that can resolve the selected embedder after authorization.
        world_snapshot: Exact provider-free world-model identity.
        embedder_snapshot: Exact provider-free embedder identity.
        top_k: Frozen retrieval result count.
        estimate: Conservative retry-inclusive embedding cost, or ``None`` when undefined.
        maximum_build_cost_usd: Invocation ceiling covering the explicitly approved estimate.
        provider_spend_authorized: Whether new embedding calls are authorized.
        trace_import_id: Exact stored corpus selected atomically with the completed graph.
        trace_source: Declared format of that corpus, selected with it.
        progress: Optional observer of embedding, RAG, and finalization stages.

    Returns:
        Exact selected build artifacts and whether they were replayed.

    Raises:
        ValueError: New provider work is unapproved or exceeds its strict ceiling.
    """
    built = reuse_completed_grounded_artifacts(
        store,
        completed,
        world_alias=selected.world_model,
        world_snapshot=world_snapshot,
        embedder_snapshot=embedder_snapshot,
        top_k=top_k,
    )
    reused = built is not None
    if built is not None:
        report(progress, "serving index", detail="reused")
        report(progress, "fit-only index", detail="reused")
    if built is None and not provider_spend_authorized:
        raise ValueError("grounded build provider work requires explicit authorization")
    if built is None:
        if estimate is not None and estimate > maximum_build_cost_usd:
            raise ValueError(
                f"grounded build requires ${estimate:.6f}, above the configured "
                f"${maximum_build_cost_usd:.6f} ceiling"
            )
        with admitted_embeddings(
            store,
            completed,
            runtime_catalog,
            alias=selected.embedder,
            snapshot=embedder_snapshot,
            maximum_input_tokens=runtime_catalog.snapshot(selected.embedder)[
                1
            ].context_window_tokens,
            estimate=estimate,
            provider_spend_authorized=provider_spend_authorized,
        ) as admitted_catalog:
            resolved_embedder = admitted_catalog.preflight(
                selected.embedder,
                CapabilityRequirement(requires_embeddings=True),
            )
            built = build_grounded_artifacts(
                store,
                completed,
                world_alias=selected.world_model,
                world_snapshot=world_snapshot,
                resolved_embedder=resolved_embedder,
                top_k=top_k,
                progress=progress,
            )
    save_grounded_checkpoint(store, built)
    report(progress, "finalization")
    select_completed_build(
        store,
        built,
        completed.review,
        trace_import_id=trace_import_id,
        trace_source=trace_source,
    )
    return GroundedBuildCompletion(artifacts=built, reused=reused)


def lineage_bindings(completed: ProjectBuild) -> tuple[RAGLineageBinding, ...]:
    """Convert frozen duplicate groups into complete RAG lineage partition bindings.

    Args:
        completed: Persisted mining output with leakage groups and split assignments.

    Returns:
        Deterministically ordered trace-to-lineage partition bindings.
    """
    mining = completed.artifacts.mining
    result = []
    for group in mining.analysis.leakage_groups:
        partition = mining.partition.partition_for(group.lineage_group_id)
        result.extend(
            RAGLineageBinding(
                trace_id=trace_id,
                lineage_id=group.lineage_group_id,
                partition=partition,
            )
            for trace_id in group.source_trace_ids
        )
    return tuple(sorted(result, key=lambda item: item.trace_id))
