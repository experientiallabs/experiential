"""Conservative provider reservations for model evaluations."""

from __future__ import annotations

from collections.abc import Mapping

from exp.common.core.artifacts import canonical_json_bytes
from exp.common.models import (
    CompletionCostReservation,
    EmbeddingCostReservation,
    ModelCatalog,
    ModelSnapshot,
    RoutedCandidateSnapshot,
    completion_cost_reservation,
)
from exp.common.traces import Trace
from exp.simulation.specs import CandidateCompletionReservation

_PROMPT_FRAMING_TOKEN_BUDGET = 4_096
"""Fixed conservative allowance for the frozen system prompt and message framing."""


def median_trace_token_estimate(traces: tuple[Trace, ...]) -> int | None:
    """Return the lower-median conservative token estimate over frozen build traces.

    One trace is measured as the UTF-8 byte length of its canonical serialization. This matches
    the provider-neutral byte-per-token upper bound used by simulation request admission, so a
    reservation sized from this estimate compares directly against counted request tokens.

    Args:
        traces: Verified traces persisted by the completed build.

    Returns:
        Deterministic lower-median byte-length token estimate, or ``None`` without traces.
    """
    if not traces:
        return None
    sizes = sorted(len(canonical_json_bytes(trace)) for trace in traces)
    return sizes[(len(sizes) - 1) // 2]


def simulation_input_token_estimate(
    traces: tuple[Trace, ...],
    *,
    retrieved_transition_count: int,
    maximum_retrieval_query_tokens: int,
    maximum_output_tokens: int,
) -> int | None:
    """Size one realistic per-call input planning estimate from the frozen build traces.

    The estimate sums explicit deterministic components instead of a model's full context
    window: one median-length trace for the visible episode transcript, one median-length trace
    for each of the world model's retrieved fit-RAG transitions rendered into the prompt (one
    whole trace bounds one transition), the full resolved query input ceiling, one full
    output turn echoed back into the next request, and a fixed prompt-framing allowance.

    The estimate prices provider reservations only. It never bounds an individual request:
    the hard per-request admission ceiling is the model's real context capacity.

    Args:
        traces: Verified traces persisted by the completed build.
        retrieved_transition_count: Frozen world-model retrieval count rendered per prediction.
        maximum_retrieval_query_tokens: Explicit or capacity-derived aggregate query ceiling.
        maximum_output_tokens: Per-turn completion output ceiling echoed into later prompts.

    Returns:
        Deterministic per-call input token reservation, or ``None`` without traces.

    Raises:
        ValueError: The retrieval count is not positive.
    """
    if retrieved_transition_count <= 0:
        raise ValueError("retrieved transition count must be positive")
    median = median_trace_token_estimate(traces)
    if median is None:
        return None
    transcript_tokens = median
    retrieved_transition_tokens = median * retrieved_transition_count
    return (
        transcript_tokens
        + retrieved_transition_tokens
        + maximum_retrieval_query_tokens
        + maximum_output_tokens
        + _PROMPT_FRAMING_TOKEN_BUDGET
    )


def simulation_completion_reservations(
    problems: list[str],
    *,
    catalog: ModelCatalog,
    candidates: tuple[RoutedCandidateSnapshot, ...],
    world_alias: str | None,
    world: ModelSnapshot | None,
    maximum_attempts: int,
    estimated_input_tokens: int | Mapping[str, int],
    maximum_output_tokens: int,
) -> tuple[tuple[CandidateCompletionReservation, ...], CompletionCostReservation | None]:
    """Freeze candidate and world call reservations from exact catalog declarations.

    Args:
        problems: Mutable aggregate problem list.
        catalog: Verified local model catalog.
        candidates: Exact selected candidate snapshots.
        world_alias: Build-frozen world-model alias.
        world: Exact world-model snapshot.
        maximum_attempts: Active completion retry ceiling.
        estimated_input_tokens: Uniform or alias-specific per-call input planning estimates.
        maximum_output_tokens: Per-turn candidate and world output ceiling.

    Returns:
        Candidate reservations and the world-model reservation when inputs are complete.
    """
    candidate_requests = []
    for candidate in candidates:
        request = completion_reservation_from_catalog(
            problems,
            catalog=catalog,
            alias=candidate.alias,
            model=candidate.model,
            label="candidate",
            maximum_attempts=maximum_attempts,
            estimated_input_tokens=(
                estimated_input_tokens
                if isinstance(estimated_input_tokens, int)
                else estimated_input_tokens[candidate.alias]
            ),
            maximum_output_tokens=maximum_output_tokens,
        )
        if request is not None:
            candidate_requests.append(
                CandidateCompletionReservation(
                    candidate_alias=candidate.alias,
                    request=request,
                )
            )
    world_request = (
        completion_reservation_from_catalog(
            problems,
            catalog=catalog,
            alias=world_alias,
            model=world,
            label="world model",
            maximum_attempts=maximum_attempts,
            estimated_input_tokens=(
                estimated_input_tokens
                if isinstance(estimated_input_tokens, int)
                else estimated_input_tokens[world_alias]
            ),
            maximum_output_tokens=maximum_output_tokens,
        )
        if world_alias is not None and world is not None
        else None
    )
    return tuple(candidate_requests), world_request


def retrieval_query_input_limit(
    problems: list[str],
    *,
    catalog: ModelCatalog,
    world_alias: str | None,
    maximum_output_tokens: int,
    configured_limit: int | None,
) -> int | None:
    """Derive omitted aggregate query limits from the required world prompt's input capacity.

    A query contains task, initial context and one action, all of which also belong to the
    required world prompt. Its lossless embedding chunks have separate per-input bounds;
    their aggregate allowance must not be confused with one embedding context window.

    Args:
        problems: Mutable aggregate preflight problem list.
        catalog: Verified model metadata.
        world_alias: World-model alias, or None when role selection is incomplete.
        maximum_output_tokens: Requested per-call world output reservation.
        configured_limit: Explicit user ceiling, retained exactly when supplied.

    Returns:
        Finite aggregate input bound, or None after reporting unavailable world capacity.
    """
    if configured_limit is not None:
        return configured_limit
    record = catalog.models.get(world_alias) if world_alias is not None else None
    capabilities = record.capabilities if record is not None else None
    context = capabilities.context_window_tokens if capabilities is not None else None
    if capabilities is None or context is None:
        problems.append("retrieval query capacity requires world-model context metadata")
        return None
    output = capabilities.maximum_output_tokens
    available = context if output is None else context - min(output, maximum_output_tokens)
    if available <= 0:
        problems.append("world-model output reservation leaves no capacity for a retrieval query")
        return None
    return available


def retrieval_embedding_reservation(
    problems: list[str],
    catalog: ModelCatalog,
    alias: str | None,
    model: ModelSnapshot | None,
    maximum_input_tokens: int | None,
    maximum_attempts: int,
) -> EmbeddingCostReservation | None:
    """Freeze one query-embedding price, retry, and input ceiling.

    Args:
        problems: Mutable aggregate problem list.
        catalog: Verified local model catalog.
        alias: Build-frozen embedder alias.
        model: Exact embedder model identity.
        maximum_input_tokens: Maximum rendered RAG query input, or unavailable capacity.
        maximum_attempts: Active embedding retry ceiling.

    Returns:
        Exact retrieval reservation, or ``None`` when metadata is unavailable.
    """
    if alias is None or model is None or maximum_input_tokens is None:
        return None
    capabilities = catalog.models[alias].capabilities
    price = capabilities.input_cost_per_million_tokens_usd if capabilities is not None else None
    if price is None:
        return None
    try:
        return EmbeddingCostReservation(
            model=model,
            input_usd_per_million_tokens=price,
            maximum_attempts=maximum_attempts,
            maximum_input_tokens=maximum_input_tokens,
        )
    except ValueError as exc:
        problems.append(f"retrieval embedding reservation: {exc}")
        return None


def completion_reservation_from_catalog(
    problems: list[str],
    *,
    catalog: ModelCatalog,
    alias: str,
    model: ModelSnapshot,
    label: str,
    maximum_attempts: int,
    estimated_input_tokens: int,
    maximum_output_tokens: int,
) -> CompletionCostReservation | None:
    """Create one completion reservation from exact capacity and pricing metadata.

    The hard per-request admission ceiling is the model's full context capacity after its
    per-turn output budget. The trace-derived estimate prices the reservation only and cannot
    exceed that physically admissible input size. A whole captured episode can contain many
    requests, so its planning estimate is not evidence that an individual request overflows.
    Without a published output limit, input and output are independently bounded by context;
    simulation fits the requested output budget around the full input before dispatch.

    Args:
        problems: Mutable aggregate problem list.
        catalog: Verified local model catalog.
        alias: Exact model alias.
        model: Frozen provider model identity.
        label: Candidate, world-model, or judge diagnostic role.
        maximum_attempts: Active provider request-attempt ceiling.
        estimated_input_tokens: Trace-derived realistic per-request input planning size.
        maximum_output_tokens: Per-request output ceiling.

    Returns:
        Exact reservation, or ``None`` after recording incomplete capacity or pricing.
    """
    capabilities = catalog.models[alias].capabilities
    if capabilities is None:
        problems.append(f"{label} alias {alias!r} has no capability or pricing metadata")
        return None
    context = capabilities.context_window_tokens
    if context is None:
        problems.append(f"{label} alias {alias!r} has no context-window metadata")
        return None
    if capabilities.maximum_output_tokens is None:
        maximum_output_tokens = min(maximum_output_tokens, context)
        maximum_input_tokens = context
    else:
        maximum_output_tokens = min(maximum_output_tokens, capabilities.maximum_output_tokens)
        if maximum_output_tokens >= context:
            problems.append(
                f"{label} alias {alias!r} cannot reserve {maximum_output_tokens} output tokens "
                "inside its explicit capacity"
            )
            return None
        maximum_input_tokens = context - maximum_output_tokens
    if estimated_input_tokens <= 0:
        problems.append(
            f"{label} alias {alias!r} requires a positive input estimate; "
            f"got {estimated_input_tokens}"
        )
        return None
    prices = (
        capabilities.input_cost_per_million_tokens_usd,
        capabilities.output_cost_per_million_tokens_usd,
        capabilities.cached_input_cost_per_million_tokens_usd,
        capabilities.cache_write_cost_per_million_tokens_usd,
    )
    if any(value is None for value in prices):
        missing = ", ".join(
            name
            for name, value in zip(
                ("input", "output", "cached input", "cache write"), prices, strict=True
            )
            if value is None
        )
        problems.append(
            f"{label} alias {alias!r} is missing {missing} prices; "
            "refresh Cloud metadata with exp login or configure prices with exp config providers"
        )
        return None
    input_price, output_price, cached_input_price, cache_write_price = prices
    assert input_price is not None and output_price is not None
    assert cached_input_price is not None and cache_write_price is not None
    try:
        return completion_cost_reservation(
            model=model,
            token_prices=catalog.models[alias].token_prices,
            input_usd_per_million_tokens=input_price,
            output_usd_per_million_tokens=output_price,
            cached_input_usd_per_million_tokens=cached_input_price,
            cache_write_usd_per_million_tokens=cache_write_price,
            maximum_attempts=maximum_attempts,
            maximum_input_tokens=maximum_input_tokens,
            maximum_output_tokens=maximum_output_tokens,
            estimated_input_tokens=min(estimated_input_tokens, maximum_input_tokens),
        )
    except ValueError as exc:
        problems.append(f"{label} alias {alias!r} reservation: {exc}")
        return None
