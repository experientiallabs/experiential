"""Check held-out tool behavior in bounded, independently repeated gateway calls."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

from pydantic import Field

from exp.build.base.contracts import DEFAULT_CHAT_MODEL
from exp.build.base.costs import TokenForecast
from exp.build.ground.behavior import decode, describe
from exp.build.ground.construction import _PROMPT, Candidate
from exp.build.ground.contracts import (
    FamilyOutcome,
    FidelityReview,
    GroundBinding,
    Probe,
    Replay,
    ReplayFailure,
    ResponseShape,
    ReviewObservation,
    ReviewStatus,
)
from exp.build.ground.world.policy import LOW_REASONING_OUTPUT_TOKENS, POLICY
from exp.common.core.artifacts import (
    ArtifactId,
    ContractModel,
    JsonObject,
    Sha256,
    assert_secret_free,
    canonical_json_bytes,
    sha256_json,
)
from exp.common.project.records import ProjectRecords
from exp.common.project.request_budget import has_duplicate_recorded_json_keys
from exp.runtime.gateway.reservation_tokenizer import count_reservation_tokens
from exp.runtime.models.gateway import (
    GatewayCompletionLimit,
    GatewayInvalidCompletion,
    GatewayModel,
    GatewayOutcomeUnknown,
    GatewayResponseRejected,
    GatewaySession,
)

_ANSWER_TOKENS = 512
_BATCH_ANSWER_TOKENS = 6 * _ANSWER_TOKENS


class Receipt(ContractModel):
    """One settled private replay result.

    Attributes:
        key: Exact context, producer, deployment and repetition identity.
        operation: Previous authorized operation which made this call.
        result: Complete, ordered observations or a content-free failure.
        charged_usd: Amount settled for this call only.
    """

    key: Sha256
    operation: ArtifactId
    result: Replay | ReplayFailure
    charged_usd: float = Field(ge=0, allow_inf_nan=False)


@dataclass(frozen=True)
class Attempt:
    """One group of actions and a previously settled replay if present.

    Attributes:
        key: Content-addressed identity for this batch and repeat.
        receipt: Verified earlier response or None for a new dispatch.
        batch: Ordered held-out actions under review.
        limit: Maximum completion tokens reserved for this batch.
    """

    key: str
    receipt: Receipt | None
    batch: tuple[Probe, ...]
    limit: int


def _effort(alias: str) -> str | None:
    """Use the default compiler's reasoning setting only on the same deployment."""
    return "low" if alias == DEFAULT_CHAT_MODEL else None


def _payload(batch: tuple[Probe, ...]) -> JsonObject:
    """Send only inputs and training-derived guidance, never reference outputs."""
    return {
        "operation": "replay",
        "instructions": (
            "Simulate each action independently. Use the corresponding guide.typical_result "
            "as the template for result. Replace placeholders with plausible typed values. "
            "The failed flag is a sibling of result. Return JSON with one observations array. "
            f"Return exactly {len(batch)} entries, one for EVERY case without skipping errors. "
            "Each entry is an object with two properties, failed (boolean) and result "
            "(the simulated value). Only observations may appear at the JSON root. "
            "For failures use a realistic error message or object matching the error category. "
            "Preserve case order, every applicable field and all nested elements. "
            "Keep lists to one representative item and strings short. Respond once per case."
        ),
        "actions": [case.action for case in batch],
    }


def _batches(candidate: Candidate, model: GatewayModel) -> Iterator[tuple[tuple[Probe, ...], int]]:
    """Bound context and output independently of the family's operation count."""
    assert candidate.world
    capacity = min(model.max_output_tokens, model.context_tokens // 3)
    output = min(_BATCH_ANSWER_TOKENS, capacity)
    fixed = (
        count_reservation_tokens(_PROMPT)
        + (POLICY.private_tokens + 32 if candidate.evidence else 0)
        + count_reservation_tokens(canonical_json_bytes(_payload(())).decode())
        + 512
    )
    available = model.context_tokens - fixed - output
    # Keep case grouping stable. Reasoning shares the completion cap with the
    # answer, and can use only spare capacity after the batched input fits.
    reasoning = (
        LOW_REASONING_OUTPUT_TOKENS - _BATCH_ANSWER_TOKENS
        if candidate.world.simulator.model == DEFAULT_CHAT_MODEL
        else 0
    )

    def limit() -> int:
        """Respect the deployment and context limits for this particular batch."""
        return min(
            len(batch) * _ANSWER_TOKENS + reasoning, capacity, model.context_tokens - fixed - cost
        )

    cost = 0
    batch: list[Probe] = []
    for p in candidate.probes:
        tokens = count_reservation_tokens(canonical_json_bytes(p.action).decode()) + 8
        if tokens > available or output < _ANSWER_TOKENS:
            raise ValueError("A held-out probe exceeds capacity. Choose a larger simulator model.")
        if batch and (cost + tokens > available or (len(batch) + 1) * _ANSWER_TOKENS > output):
            yield tuple(batch), limit()
            batch = []
            cost = 0
        batch.append(p)
        cost += tokens
    if batch:
        yield tuple(batch), limit()


def expected_replay_usd(candidate: Candidate, model: GatewayModel, attempt: Attempt) -> float:
    """Forecast one batch from observed structure with a bounded reply per case."""
    assert candidate.world
    tokens = count_reservation_tokens(
        canonical_json_bytes([p.expected for p in attempt.batch]).decode()
    )
    work = TokenForecast()
    work.chat(
        candidate.world.simulator.system_prompt, _payload(attempt.batch), min(tokens, attempt.limit)
    )
    if candidate.evidence and not candidate.compilation:
        work.input_tokens += POLICY.private_tokens
    return min(work.cost_usd(model), model.bound_usd(max_tokens=attempt.limit))


def blocking_preflight(
    binding: GroundBinding, candidates: tuple[Candidate, ...]
) -> tuple[str, ...]:
    """Refuse spend only when no family could satisfy the strict replay criteria."""
    if binding.review_mode != "blocking":
        return ()
    eligible = [c for c in candidates if c.world]
    if any(c.probes and not c.uncovered for c in eligible):
        return ()
    covered = sum(len(c.probes) for c in eligible)
    total = sum(c.coverage.operations for c in eligible)
    if eligible and not total:
        return (
            "Blocking review requires declared operations with independent replay evidence. "
            "Supply tool declarations and recordings or choose advisory or disabled review.",
        )
    return (
        f"Blocking review cannot pass for any selected family. Independent probes cover "
        f"{covered}/{total} operations across {len(eligible)} eligible families. "
        "Add independent recordings or choose advisory or disabled review.",
    )


def plan_replays(
    records: ProjectRecords,
    binding: GroundBinding,
    candidate: Candidate,
    producer: str,
    model: GatewayModel | None,
) -> tuple[Attempt, ...]:
    """Pin each independent repeat to the exact request, model, seed and budget."""
    if binding.review_mode == "disabled" or not candidate.world or not candidate.probes:
        return ()
    if model is None:
        raise ValueError("Review needs a pinned model. Check simulator settings.")
    attempts = []
    for batch, limit in _batches(candidate, model):
        payload = sha256_json(_payload(batch))
        for ordinal in range(2):
            key = sha256_json(
                [
                    producer,
                    candidate.world.ref.revision,
                    binding.gateway_sha256,
                    payload,
                    limit,
                    _effort(candidate.world.simulator.model),
                    ordinal,
                ]
            )
            raw = None if candidate.evidence and not candidate.compilation else records.read(key)
            if raw == b"pending":
                raise ValueError(
                    "Unresolved grounding probe. Reconcile its charge before resuming."
                )
            receipt = Receipt.model_validate_json(raw) if raw else None
            if receipt is not None:
                if receipt.key != key:
                    raise ValueError("Grounding receipt changed. Restore the exact project.")
                _check(batch, receipt.result)
            attempts.append(Attempt(key, receipt, batch, limit))
    return tuple(attempts)


def _size(result: Replay | ReplayFailure) -> int:
    """Count every attempted case, including batches with no usable reply."""
    return result.count if isinstance(result, ReplayFailure) else len(result.observations)


def _check(batch: tuple[Probe, ...], replay: Replay | ReplayFailure) -> None:
    """Require an exact, secret-free result or failure marker for this scope."""
    if not batch or _size(replay) != len(batch):
        raise ValueError("Incomplete grounding probe. Check simulator settings and resume.")
    assert_secret_free(replay)


def _combine(
    probes: tuple[Probe, ...], replays: tuple[Replay | ReplayFailure, ...]
) -> tuple[Replay, ...] | ReplayFailure:
    """Verify every interleaved pair before returning a failure or two full passes."""
    if len(replays) % 2:
        raise ValueError("Incomplete replay pair. Resume review.")
    cursor = 0
    failure = None
    for a, b in zip(replays[::2], replays[1::2], strict=True):
        batch = probes[cursor : cursor + _size(a)]
        for result in (a, b):
            _check(batch, result)
            if isinstance(result, ReplayFailure) and failure is None:
                failure = result
        cursor += len(batch)
    if cursor != len(probes):
        raise ValueError("Incomplete grounding review. Resume the selected operation.")
    if failure:
        return failure
    if not replays:
        return ()
    return tuple(
        Replay(
            observations=tuple(
                o
                for batch in replays[n::2]
                if isinstance(batch, Replay)
                for o in batch.observations
            )
        )
        for n in range(2)
    )


def replay_once(
    candidate: Candidate,
    attempt: Attempt,
    records: ProjectRecords,
    operation: str,
    session: GatewaySession | None,
) -> Receipt:
    """Reserve one dispatch and retain ambiguous attempts until reconciled."""
    if attempt.receipt:
        return attempt.receipt
    if session is None or candidate.world is None:
        raise ValueError("Missing probe authorization. Preview grounding again.")
    sim = candidate.world.simulator
    records.write(attempt.key, b"pending", exclusive=True)
    try:
        text = session.chat(
            sim.model,
            sim.system_prompt,
            _payload(attempt.batch),
            seed=sim.seed,
            max_tokens=attempt.limit,
            reasoning_effort=_effort(sim.model),
        )
    except GatewayOutcomeUnknown:
        raise
    except GatewayCompletionLimit:
        replay = ReplayFailure(failure="completion_limit", count=len(attempt.batch))
    except GatewayInvalidCompletion:
        replay = ReplayFailure(failure="invalid_response", count=len(attempt.batch))
    except GatewayResponseRejected:
        replay = ReplayFailure(failure="response_rejected", count=len(attempt.batch))
    except ValueError:
        records.replace(attempt.key, expected=b"pending", replacement=None)
        raise
    else:
        try:
            if has_duplicate_recorded_json_keys(text):
                raise ValueError("Ambiguous replay output.")
            replay = Replay.model_validate_json(text)
            _check(attempt.batch, replay)
        except ValueError:
            replay = ReplayFailure(failure="invalid_response", count=len(attempt.batch))
    charge = session.last_charge_usd
    if charge is None:
        raise GatewayOutcomeUnknown(
            "Missing settled replay charge. Inspect the gateway spend ledger."
        )
    receipt = Receipt(
        key=attempt.key,
        operation=operation,
        result=replay,
        charged_usd=charge,
    )
    records.replace(attempt.key, expected=b"pending", replacement=canonical_json_bytes(receipt))
    return receipt


def _matches(probe: Probe, observation: ReviewObservation) -> bool:
    """Compare error state, type and observed fields without requiring copied private values."""
    expected = ResponseShape.model_validate(probe.expected["shape"])
    actual = describe(decode(observation.result), observation.failed)
    return (
        observation.failed == probe.expected["failed"]
        and expected.kind == actual.kind
        and expected.error == actual.error
        and set(expected.fields) <= set(actual.fields)
    )


def _verdict(
    binding: GroundBinding, candidate: Candidate, replays: tuple[Replay, ...] | ReplayFailure
) -> tuple[ReviewStatus, str]:
    """Check exact observed behavior only within the reported review scope."""
    if not candidate.world:
        return "not_applicable", "no_supported_member"
    if binding.review_mode == "disabled":
        return "skipped", "review_disabled"
    if not candidate.world.operations:
        return "inconclusive", "no_declared_operations"
    if not candidate.probes:
        return "inconclusive", "no_recorded_observation"
    if isinstance(replays, ReplayFailure):
        return "inconclusive", f"replay_{replays.failure}"
    first, second = replays
    if sha256_json(first) != sha256_json(second):
        return "fail", "repeatability_mismatch"
    if not all(_matches(p, o) for p, o in zip(candidate.probes, first.observations, strict=True)):
        return "fail", "recorded_observation_mismatch"
    if candidate.uncovered:
        return "inconclusive", "missing_tool_coverage"
    return "pass", "held_out_structure_and_outcome"


def decide_family(
    binding: GroundBinding, candidate: Candidate, replays: tuple[Replay | ReplayFailure, ...]
) -> FamilyOutcome:
    """Preserve fidelity evidence even if the final policy excludes this world."""
    enabled = binding.review_mode != "disabled" and candidate.world and candidate.probes
    candidate_ref = candidate.world.ref if candidate.world else None
    probes = candidate.probes if enabled else ()
    status, reason = _verdict(binding, candidate, _combine(probes, replays))
    review = FidelityReview(
        candidate=candidate_ref,
        status=status,
        reason=reason,
        probes=probes,
        uncovered=candidate.uncovered,
        replays=replays,
        revision=sha256_json(
            [
                sha256_json(candidate.family),
                candidate_ref.revision if candidate_ref else None,
                binding.gateway_sha256,
                status,
                reason,
                [sha256_json(p) for p in probes],
                [sha256_json(r) for r in replays],
                [sha256_json(s) for s in candidate.support],
                list(candidate.uncovered),
            ]
        ),
    )
    usable = candidate.world is not None and (binding.review_mode != "blocking" or status == "pass")
    return FamilyOutcome(
        family_ref=candidate.family,
        reason=reason,
        status="usable" if usable else "excluded",
        member_support=candidate.support,
        coverage=candidate.coverage,
        review_mode=binding.review_mode,
        review=review,
        environment=candidate.world if usable else None,
        compilation=candidate.compilation,
    )
