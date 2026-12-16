"""Preview paid discovery and decision work without constructing clients or calling models."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence

from exp.build.analyze.base import AnalysisModels, Level, Views
from exp.build.analyze.tagging.authoring import (
    DEDUPLICATE,
    ENV_AUTHOR,
    ERROR_AUTHOR,
    MAX_AUTHORED_BYTES,
    author_batches,
)
from exp.build.analyze.tagging.contracts import Purpose, Question, TaggingConfig
from exp.build.analyze.tagging.sampling import discovery_samples, pilot_views
from exp.build.analyze.tagging.scoring import question_batches
from exp.build.analyze.views import compact_view
from exp.build.base.costs import TokenForecast
from exp.runtime.gateway.decisions_contracts import (
    MAX_DECISION_QUESTIONS,
    DecisionRequest,
    NoulQuestion,
)
from exp.runtime.models.gateway import GatewaySettings
from exp.runtime.models.spend_ceiling import request_token_bounds

DECISION_ROLES = frozenset(
    {"discovery.pilot", "errors.pilot", "tagging.environment", "errors.score"}
)


def _declared(
    views: Views, questions: Sequence[Question], role: str, models: AnalysisModels | None
) -> tuple[int, int]:
    """Count declared batches and their widest question count for applicable levels."""
    calls = widest = 0
    counts = Counter(view.level for view in views)
    for level in {q.level for q in questions}:
        selected = [q for q in questions if q.level == level]
        if models is None:
            n, width = len(selected), 1
        else:
            batches, _ = question_batches(selected, models.context_tokens(role))
            n, width = len(batches), max(map(len, batches))
        calls += counts[level] * n
        widest = max(widest, width)
    return calls, widest


def _fixed_batch_sizes(
    views: Views, config: TaggingConfig, models: AnalysisModels
) -> dict[str, int]:
    """Bound per-call question counts by the widest actual supplied batch at each role.

    Args:
        views: Full canonical evidence.
        config: A fixed bank configuration.
        models: Local context limits for the resolved aliases.

    Returns:
        Maximum question count by decision role for this fixed bank.
    """
    if config.mode != "fixed" or config.bank is None:
        return {}
    sizes: dict[str, int] = {}
    for purpose, family in {(q.purpose, q.family_id) for q in config.bank.questions}:
        role = "tagging.environment" if purpose == "environment" else "errors.score"
        _, largest = _declared(views, config.bank.select(purpose, family), role, models)
        sizes[role] = max(sizes.get(role, 0), largest)
    return sizes


def batch_sizes(views: Views, config: TaggingConfig, models: AnalysisModels) -> dict[str, int]:
    """Bound billable questions per decision dispatch for every pilot and retained bank.

    Fixed banks use their exact largest batch. Before discovery, all new
    questions can target one level, so the scope cap and wire limit apply.
    The environment pilot also compares supplied columns for redundancy.

    Args:
        views: Whole-corpus evidence.
        config: Supplied bank or discovery settings.
        models: Credential-free alias limits.

    Returns:
        Maximum per-call width for each applicable decision role.
    """
    if config.mode == "fixed":
        return _fixed_batch_sizes(views, config, models)
    given = len(config.bank.select("environment")) if config.bank else 0
    env, env_pilot = config.limits("environment", None)
    shared, shared_pilot = config.limits("error", None)
    family, family_pilot = config.limits("error", "family")
    limits = {
        "discovery.pilot": env_pilot + given,
        "tagging.environment": env,
        "errors.pilot": max(shared_pilot, family_pilot),
        "errors.score": max(shared, family),
    }
    return {k: min(n, MAX_DECISION_QUESTIONS) for k, n in limits.items() if n}


def fixed_input_bytes(
    views: Views, config: TaggingConfig, *, aliases: Mapping[str, str], gateway: GatewaySettings
) -> dict[str, int]:
    """Find the largest input reservation per role before repetition and framing.

    Compact the exact known views with the scoring budgets. Use the runtime's
    serialization and reservation logic to include the deployed alias, question
    framing, and full context when media prevent a smaller reservation.

    Args:
        views: All prepared views for the requested work.
        config: Settings containing a fixed bank or an unresolved vocabulary.
        aliases: Resolved gateway alias by role.
        gateway: Local model capability and price pins.

    Returns:
        Byte limits by role. Unresolved banks retain whole-context bounds.
    """
    if config.mode != "fixed" or config.bank is None:
        return {}
    sizes: dict[str, int] = {}
    for purpose, family in {(q.purpose, q.family_id) for q in config.bank.questions}:
        role = "tagging.environment" if purpose == "environment" else "errors.score"
        alias = aliases[role]
        model = gateway.require(alias, "decision")
        questions = config.bank.select(purpose, family)
        for level in {q.level for q in questions}:
            batches, room = question_batches(
                [q for q in questions if q.level == level], model.context_tokens
            )
            for view in views:
                if view.level != level:
                    continue
                state = compact_view(view, room).state
                for batch in batches:
                    request = DecisionRequest(
                        state=state,
                        questions={key: NoulQuestion(instructions=q) for key, q in batch.items()},
                    )
                    tariff = model.tariff(len(batch))
                    bound = request_token_bounds(
                        f"{gateway.base_url}/systemone", request.provider_body(alias), tariff
                    )
                    size = (
                        bound[0] // len(batch) - tariff.input_framing_tokens
                        if bound is not None
                        else model.context_tokens
                    )
                    sizes[role] = max(sizes.get(role, 0), size)
    return sizes


def _unknown(views: Views, candidates: int, role: str, models: AnalysisModels | None) -> int:
    """Bound decisions when question lengths and distribution over levels remain unknown."""
    counts: Counter[Level] = Counter(v.level for v in views)
    if not candidates or not counts:
        return 0
    if role in ("discovery.pilot", "tagging.environment"):
        levels = [counts["conversation"], counts["request"]]
    else:
        levels = list(counts.values())
    # Each applicable level may take a partial batch. Every further batch
    # needs at least width additional proposals at that level. Include the
    # generated ID, JSON framing and the scoring protocol allowance.
    width = 1
    if models:
        room = (models.context_tokens(role) - 512) // 2
        width = max(1, min(MAX_DECISION_QUESTIONS, room // (MAX_AUTHORED_BYTES + 128)))
    return sum(sorted(levels, reverse=True)[:candidates]) + ((candidates - 1) // width) * max(
        levels
    )


def estimate_tagging(
    views: Views,
    config: TaggingConfig,
    *,
    max_families: int,
    models: AnalysisModels | None = None,
    author_costs: dict[str, TokenForecast] | None = None,
) -> dict[str, int]:
    """Estimate maximum first-pass calls by role, excluding repairs and physical retries.

    Shared discovery can preview its deterministic draw and the fixed source
    bank. Family membership is unknown until review, so family work assumes
    each request can appear in one approved family. Discovery can distribute
    new questions across levels, each needing its own decision batch.

    Args:
        views: Canonical evidence for one whole input corpus.
        config: Proposed question bank and discovery budgets.
        max_families: Upper bound on conditional approved family count.
        models: Read-only role capacities, or None for single-question bounds.
        author_costs: Optional destination for measured shared author prompt usage.

    Returns:
        Uncached logical model call counts. No model calls are issued.
    """
    requests = {v.request_id: v for v in views if v.level == "request"}
    families = min(len(requests), max_families)
    if not requests:
        raise ValueError("No prepared requests. Supply a completed preparation with requests.")
    calls: Counter[str] = Counter()
    bank = config.bank
    env = bank.select("environment") if bank else ()
    if config.mode == "fixed" and not any(q.level in ("conversation", "request") for q in env):
        raise ValueError("Supply a fixed environment question at request or conversation level.")
    for purpose in ("environment", "error"):
        domain: Purpose = purpose
        supplied = bank.select(domain) if bank else ()
        author, pilot, scoring = (
            (ENV_AUTHOR, "discovery.pilot", "tagging.environment")
            if domain == "environment"
            else (ERROR_AUTHOR, "errors.pilot", "errors.score")
        )
        calls[scoring] += _declared(views, supplied, scoring, models)[0]
        limit, candidates = config.limits(domain, None)
        if config.mode == "fixed" or len(supplied) >= limit:
            continue
        samples = discovery_samples(views, config)
        examples = tuple(requests[key] for key in samples.author.request_ids)
        if models:
            batches = author_batches(examples, domain, None, supplied, candidates, models)
            calls[author] += len(batches)
            candidates = sum(batch.limit for batch in batches)
            if author_costs is not None:
                forecast = author_costs.setdefault(author, TokenForecast())
                for batch in batches:
                    forecast.chat(batch.instructions, batch.payload, batch.expected_reply_tokens)
        else:
            calls[author] += min(len(examples), candidates)
        subset = pilot_views(views, samples.pilot)
        if domain == "environment":
            calls[pilot] += _declared(subset, supplied, pilot, models)[0]
        else:
            calls[DEDUPLICATE] += 1
        calls[pilot] += _unknown(subset, candidates, pilot, models)
        calls[scoring] += _unknown(views, min(candidates, limit - len(supplied)), scoring, models)
    if families:
        # Conversations may appear in more than one family, but each request
        # introduces at most one conversation row inside its own family.
        family_rows = tuple(
            v.model_copy(update={"level": "conversation"}) for v in requests.values()
        ) + tuple(v for v in views if v.level != "conversation")
        if bank:
            for fid in {q.family_id for q in bank.questions if q.family_id is not None}:
                calls["errors.score"] += _declared(
                    family_rows, bank.select("error", fid), "errors.score", models
                )[0]
        if config.mode != "fixed" and config.family_error_limit:
            limit, candidates = config.limits("error", "family")
            calls[ERROR_AUTHOR] += min(
                len(requests), families * min(candidates, config.author_size)
            )
            calls[DEDUPLICATE] += families
            calls["errors.pilot"] += _unknown(family_rows, candidates, "errors.pilot", models)
            calls["errors.score"] += _unknown(family_rows, limit, "errors.score", models)
    return {role: total for role, total in calls.items() if total}
