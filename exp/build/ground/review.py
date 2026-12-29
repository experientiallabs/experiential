"""One bounded simulator replay check with two independent seeded observations."""

from __future__ import annotations

from dataclasses import dataclass

from pydantic import Field

from exp.build.base.costs import TokenForecast
from exp.build.ground.construction import Candidate
from exp.build.ground.contracts import (
    FamilyOutcome,
    FidelityReview,
    GroundBinding,
    Replay,
    ReviewStatus,
)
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
from exp.runtime.gateway.reservation_tokenizer import count_reservation_tokens
from exp.runtime.models.gateway import GatewayModel, GatewayOutcomeUnknown, GatewaySession


class Receipt(ContractModel):
    """One successful private replay result.

    Attributes:
        key: Exact context, producer, deployment and repetition identity.
        operation: Previous authorized operation which made this call.
        result: Complete, ordered observations and inferred effects.
        charged_usd: Amount settled for this successful call only.
    """

    key: Sha256
    operation: ArtifactId
    result: Replay
    charged_usd: float = Field(ge=0, allow_inf_nan=False)


@dataclass(frozen=True)
class Attempt:
    """A single authorized replay to execute or reuse.

    Attributes:
        key: Exact probe identity, distinct across the two repeated probes.
        receipt: Validated successful response when already present.
    """

    key: str
    receipt: Receipt | None


def _payload(candidate: Candidate) -> JsonObject:
    """Ask the simulator to replay one example per retained observation without a judge."""
    return {
        "operation": "replay",
        "instructions": (
            "Replay each example independently from its original starting facts. "
            "Return JSON with two arrays, observations and effects, in input order. "
            "For tool calls return an observation with result and failed. "
            "For chat return the list of assistant messages. Preserve observed values. "
            "For each effect describe the inferred state change or null if unknown."
        ),
        "actions": [p.action for p in candidate.probes],
    }


def expected_replay_usd(candidate: Candidate, model: GatewayModel) -> float:
    """Price one real replay prompt with the recorded observations as a reply-size proxy."""
    if candidate.world is None:
        return 0.0
    reply: JsonObject = {
        "observations": [probe.expected for probe in candidate.probes],
        "effects": [None for _ in candidate.probes],
    }
    tokens = count_reservation_tokens(canonical_json_bytes(reply).decode())
    work = TokenForecast()
    work.chat(
        candidate.world.simulator.system_prompt,
        _payload(candidate),
        min(tokens, model.max_output_tokens),
    )
    return min(work.cost_usd(model), model.bound_usd())


def plan_replays(
    records: ProjectRecords,
    binding: GroundBinding,
    candidate: Candidate,
    producer: str,
) -> tuple[Attempt, ...]:
    """Bind each clean-context replay independently so both calls can be resumed."""
    if binding.review_mode == "disabled" or not candidate.world or not candidate.probes:
        return ()
    key_data = [
        producer,
        candidate.world.ref.revision,
        binding.gateway_sha256,
        sha256_json(_payload(candidate)),
    ]
    attempts = []
    for ordinal in range(2):
        key = sha256_json([*key_data, ordinal])
        raw = records.read(key)
        if raw == b"pending":
            raise ValueError("Unresolved grounding probe. Reconcile its charge before resuming.")
        receipt = Receipt.model_validate_json(raw) if raw else None
        if receipt is not None:
            if receipt.key != key:
                raise ValueError("Grounding receipt changed. Restore the exact project.")
            _check(candidate, receipt.result)
        attempts.append(Attempt(key, receipt))
    return tuple(attempts)


def _check(candidate: Candidate, replay: Replay) -> None:
    """Only complete secret-free response rows may be recorded or replayed."""
    if not len(replay.effects) == len(replay.observations) == len(candidate.probes):
        raise ValueError("Incomplete grounding probe. Check simulator settings and resume.")
    assert_secret_free(replay)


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
        text = session.chat(sim.model, sim.system_prompt, _payload(candidate), seed=sim.seed)
        try:
            replay = Replay.model_validate_json(text)
            _check(candidate, replay)
        except ValueError:
            raise ValueError(
                "Invalid grounding replay. Check simulator limits and resume."
            ) from None
    except GatewayOutcomeUnknown:
        raise
    except ValueError:
        records.replace(attempt.key, expected=b"pending", replacement=None)
        raise
    charge = session.last_charge_usd
    if charge is None:
        raise ValueError("Missing settled replay charge. Inspect the gateway spend ledger.")
    receipt = Receipt(
        key=attempt.key,
        operation=operation,
        result=replay,
        charged_usd=charge,
    )
    records.replace(attempt.key, expected=b"pending", replacement=canonical_json_bytes(receipt))
    return receipt


def _verdict(
    binding: GroundBinding, candidate: Candidate, replays: tuple[Replay, ...]
) -> tuple[ReviewStatus, str]:
    """Check exact observed behavior only within the reported review scope."""
    if not candidate.world:
        return "not_applicable", "no_supported_member"
    if binding.review_mode == "disabled":
        return "skipped", "review_disabled"
    if not candidate.probes:
        return "inconclusive", "no_recorded_observation"
    first, second = replays
    if sha256_json(first) != sha256_json(second):
        return "fail", "repeatability_mismatch"
    expected = [probe.expected for probe in candidate.probes]
    if sha256_json(list(first.observations)) != sha256_json(expected):
        return "fail", "recorded_observation_mismatch"
    if candidate.uncovered:
        return "inconclusive", "missing_tool_coverage"
    return "pass", "exact_recorded_replays_only"


def decide_family(
    binding: GroundBinding, candidate: Candidate, replays: tuple[Replay, ...]
) -> FamilyOutcome:
    """Preserve fidelity evidence even if the final policy excludes this world."""
    enabled = binding.review_mode != "disabled" and candidate.world and candidate.probes
    if len(replays) != (2 if enabled else 0):
        raise ValueError("The grounding review is incomplete. Resume the selected operation.")
    for replay in replays:
        _check(candidate, replay)
    candidate_ref = candidate.world.ref if candidate.world else None
    probes = candidate.probes if enabled else ()
    status, reason = _verdict(binding, candidate, replays)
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
        review_mode=binding.review_mode,
        review=review,
        environment=candidate.world if usable else None,
    )
