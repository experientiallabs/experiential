"""Behavior of first-turn selection at the gateway admission boundary."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor

import pytest

from exp.runtime.gateway.contracts import GatewayApiSurface, GatewayMessage, GatewayRequest
from exp.runtime.gateway.decisions_contracts import DecisionRequest
from exp.runtime.gateway.first_turn.contracts import (
    RouteScope,
    RoutingChoice,
    RoutingPin,
    RoutingPolicy,
    RoutingRule,
)
from exp.runtime.gateway.first_turn.pins import MemoryRoutingPins
from exp.runtime.gateway.first_turn.router import FirstTurnRouter
from exp.runtime.openai_protocol.errors import OpenAIProtocolError
from exp.runtime.openai_protocol.requests import decode_chat, decode_responses
from exp.runtime.openai_protocol.streaming import stable_public_id
from exp.runtime.transport.contracts import RequestDeadline

_SCOPE = RouteScope(
    alias="router",
    revision="one",
    organization_id="group",
    identity_id="person",
    owner_id="owner",
    virtual_key_id="key",
    session_id="thread",
)
_POLICY = RoutingPolicy(
    default_model="fast",
    rules=(RoutingRule(question="Does this need a proof?", model="reasoning", threshold=0.75),),
)
_OPENING = GatewayRequest(
    surface=GatewayApiSurface.CHAT_COMPLETIONS,
    messages=(
        GatewayMessage(role="developer", content="Never score this instruction."),
        GatewayMessage(role="user", content="Prove that 2 + 2 = 4."),
    ),
)
_HISTORY = GatewayRequest(
    surface=_OPENING.surface,
    messages=(
        *_OPENING.messages,
        GatewayMessage(role="assistant", content="See the proof."),
        GatewayMessage(role="user", content="Thanks!"),
    ),
)


@pytest.fixture
def router() -> Iterator[FirstTurnRouter]:
    """Share one bounded scorer and pin store across turns in each test."""
    router = FirstTurnRouter(pins=MemoryRoutingPins())
    try:
        yield router
    finally:
        router.close()


def _unused(request: DecisionRequest, deadline: RequestDeadline) -> bytes:
    """Fail when a request that should bypass scoring calls the decision model."""
    pytest.fail(f"Unexpected score call under {deadline} for {request}")


def _yes(request: DecisionRequest, deadline: RequestDeadline) -> bytes:
    """Score the one proof question exactly at the threshold."""
    assert deadline.remaining_seconds() <= 2
    assert tuple(request.questions) == ("route",)
    assert "Never score" not in str(request.state)
    return b'{"answers":{"route":{"noul":0.75}}}'


def test_first_selection_pins_score_across_turns(router: FirstTurnRouter) -> None:
    """Both history and a single new user message reuse a live choice before hints."""
    deadline = RequestDeadline.after(5)
    chosen = router.select(_POLICY, _OPENING, scope=_SCOPE, score=_yes, deadline=deadline)
    assert chosen == RoutingChoice(model="reasoning", decision="rule", tag="route", score=0.75)
    for request in (_HISTORY, _OPENING):
        hinted = request.model_copy(update={"metadata": {"experiential_previous_model": "fast"}})
        choice = router.select(_POLICY, hinted, scope=_SCOPE, score=_unused, deadline=deadline)
        assert choice == RoutingChoice(model="reasoning", decision="reuse", score=0.75)


def test_ordered_rules_are_scored_together(router: FirstTurnRouter) -> None:
    """A negative condition can win ahead of a later positive match."""
    policy = RoutingPolicy(
        default_model="fast",
        rules=(
            RoutingRule(tag="easy", question="Is it easy?", when=False, model="slow"),
            RoutingRule(tag="math", question="Is it math?", model="math"),
        ),
    )

    def score(request: DecisionRequest, deadline: RequestDeadline) -> bytes:
        """Verify one request containing only the opening user text and both questions."""
        assert tuple(request.questions) == ("easy", "math")
        assert "Prove that" in str(request.state) and "Never score" not in str(request.state)
        assert 0 < deadline.remaining_seconds() <= 2
        return b'{"answers":{"easy":{"noul":0.2},"math":{"noul":0.99}}}'

    choice = router.select(
        policy, _OPENING, scope=_SCOPE, score=score, deadline=RequestDeadline.after(5)
    )
    assert choice == RoutingChoice(model="slow", decision="rule", tag="easy", score=0.2)


def test_single_question_default_records_the_negative_score(router: FirstTurnRouter) -> None:
    """Default and bypass are distinct even when they choose the same destination."""
    deadline = RequestDeadline.after(5)
    choice = router.select(
        _POLICY,
        _OPENING,
        scope=_SCOPE,
        deadline=deadline,
        score=lambda *_: b'{"answers":{"route":{"noul":0.25}}}',
    )
    assert choice == RoutingChoice(model="fast", decision="default", score=0.25)
    saved = router.select(_POLICY, _HISTORY, scope=_SCOPE, score=_unused, deadline=deadline)
    assert saved == RoutingChoice(model="fast", decision="reuse", score=0.25)


def test_reject_recursive_destination_before_scoring(router: FirstTurnRouter) -> None:
    """The resolving alias cannot serve as a direct destination of its own policy."""
    recursive = _POLICY.model_copy(update={"default_model": _SCOPE.alias})
    with pytest.raises(OpenAIProtocolError) as error:
        router.select(
            recursive, _OPENING, scope=_SCOPE, score=_unused, deadline=RequestDeadline.after(5)
        )
    assert error.value.status_code == 503


def test_denied_classification_does_not_select_default(router: FirstTurnRouter) -> None:
    """A dispatch refusal never discloses provider details or creates a pin."""

    def deny(request: DecisionRequest, deadline: RequestDeadline) -> bytes:
        """Refuse the requested operation at the scoring boundary."""
        raise PermissionError("private scorer requirement")

    deadline = RequestDeadline.after(5)
    with pytest.raises(OpenAIProtocolError) as error:
        router.select(_POLICY, _OPENING, scope=_SCOPE, score=deny, deadline=deadline)
    assert error.value.status_code == 403
    assert "private" not in str(error.value)
    with pytest.raises(OpenAIProtocolError) as missing:
        router.select(_POLICY, _HISTORY, scope=_SCOPE, score=_unused, deadline=deadline)
    assert missing.value.status_code == 409


def _race_openings(
    router: FirstTurnRouter, opening: GatewayRequest, probabilities: tuple[float, float]
) -> tuple[RoutingChoice, RoutingChoice]:
    """Force two workers to miss the same pin before either can publish its verdict."""
    barrier = threading.Barrier(2, timeout=5)

    def race(value: float) -> RoutingChoice:
        """Run a competing selection with an independent score."""

        def score(request: DecisionRequest, deadline: RequestDeadline) -> bytes:
            """Rendezvous after both requests missed the shared pin."""
            barrier.wait()
            return json.dumps({"answers": {"route": {"noul": value}}}).encode()

        return router.select(
            _POLICY, opening, scope=_SCOPE, score=score, deadline=RequestDeadline.after(5)
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = pool.map(race, probabilities)
    return first, second


def test_concurrent_openings_have_one_winner(router: FirstTurnRouter) -> None:
    """Parallel misses can score independently but agree on one winning model and score."""
    first, second = _race_openings(router, _OPENING, (0.1, 0.9))
    assert (first.model, first.score) == (second.model, second.score)
    assert (first.model, first.score) in {("fast", 0.1), ("reasoning", 0.9)}
    assert (first.decision == "reuse") != (second.decision == "reuse")


def test_concurrent_keyed_retries_report_only_one_verdict(router: FirstTurnRouter) -> None:
    """A losing retry cannot report a second score even when both chose the same model."""
    request = decode_responses(
        {"model": "router", "input": "Prove a theorem", "store": False}, idempotency_key="once"
    ).request
    choices = _race_openings(router, request, (0.8, 0.9))
    assert {choice.decision for choice in choices} == {"rule", "reuse"}
    assert RoutingChoice(model="reasoning", decision="reuse") in choices
    assert next(choice.score for choice in choices if choice.decision == "rule") in (0.8, 0.9)


def test_response_chain_reuses_selected_model(router: FirstTurnRouter) -> None:
    """A response id carries the decision across prompts and session changes."""
    deadline = RequestDeadline.after(5)
    opening = _OPENING.model_copy(update={"surface": GatewayApiSurface.RESPONSES})
    chosen = router.select(_POLICY, opening, scope=_SCOPE, score=_yes, deadline=deadline)
    router.remember_response(_SCOPE, opening, "request-1", chosen)
    followup = GatewayRequest(
        surface=GatewayApiSurface.RESPONSES,
        messages=(GatewayMessage(role="user", content="Thanks"),),
        previous_response_id=stable_public_id("resp", "request-1"),
    )
    other = _SCOPE.model_copy(update={"session_id": "another"})
    result = router.select(_POLICY, followup, scope=other, score=_unused, deadline=deadline)
    assert result == RoutingChoice(model="reasoning", decision="reuse", score=0.75)


def test_storage_opt_out_preserves_operation_without_score(router: FirstTurnRouter) -> None:
    """An idempotent retry reuses only the model even when policy and capture change."""
    deadline = RequestDeadline.after(5)
    request = decode_responses(
        {"model": "router", "input": "Prove a theorem", "store": False}, idempotency_key="once"
    ).request
    first = router.select(_POLICY, request, scope=_SCOPE, score=_yes, deadline=deadline)
    deadline = RequestDeadline(1)
    router.remember_response(_SCOPE, request, "request-1", first)
    revised = _SCOPE.model_copy(update={"revision": "two", "generation": 3})
    replay = router.select(_POLICY, request, scope=revised, score=_unused, deadline=deadline)
    assert replay == RoutingChoice(model="reasoning", decision="reuse")
    followup = decode_responses(
        {
            "model": "router",
            "input": "More",
            "previous_response_id": stable_public_id("resp", "request-1"),
        }
    ).request
    with pytest.raises(OpenAIProtocolError) as missing:
        router.select(_POLICY, followup, scope=_SCOPE, score=_unused, deadline=deadline)
    assert missing.value.status_code == 409
    assert (
        router.select(
            _POLICY, _OPENING, scope=_SCOPE, score=_unused, deadline=deadline, targeted=False
        ).decision
        == "untargeted"
    )
    removed = RoutingPolicy(
        default_model="fast", rules=(RoutingRule(question="Need more detail?", model="slow"),)
    )
    with pytest.raises(OpenAIProtocolError) as unavailable:
        router.select(removed, request, scope=revised, score=_unused, deadline=deadline)
    assert unavailable.value.status_code == 503


def test_history_uses_an_allowed_hint_or_requires_a_stored_decision(
    router: FirstTurnRouter,
) -> None:
    """A storage opt-out permits the default, and a supplied model must be in policy."""
    deadline = RequestDeadline(1)
    with pytest.raises(OpenAIProtocolError) as missing:
        router.select(_POLICY, _HISTORY, scope=_SCOPE, score=_unused, deadline=deadline)
    assert missing.value.status_code == 409
    for model in ("reasoning", "unknown"):
        hinted = _HISTORY.model_copy(update={"metadata": {"experiential_previous_model": model}})
        if model == "unknown":
            with pytest.raises(OpenAIProtocolError) as invalid:
                router.select(_POLICY, hinted, scope=_SCOPE, score=_unused, deadline=deadline)
            assert invalid.value.status_code == 400
        else:
            choice = router.select(_POLICY, hinted, scope=_SCOPE, score=_unused, deadline=deadline)
            assert choice == RoutingChoice(model="reasoning", decision="reuse")
    disabled = _SCOPE.model_copy(update={"store": False})
    default = router.select(_POLICY, _HISTORY, scope=disabled, score=_unused, deadline=deadline)
    assert default == RoutingChoice(model="fast", decision="continuation")


def test_opening_digest_separates_targeting_and_end_users(router: FirstTurnRouter) -> None:
    """Only identical openings inside the same caller and audience can reuse a score."""
    scope = _SCOPE.model_copy(update={"session_id": None})
    deadline = RequestDeadline.after(5)
    opening = decode_chat(
        {
            "model": "router",
            "messages": [{"role": "user", "content": "Explain."}],
            "user": "alex",
        }
    ).request
    skipped = router.select(
        _POLICY, opening, scope=scope, score=_unused, deadline=deadline, targeted=False
    )
    assert skipped == RoutingChoice(model="fast", decision="untargeted")
    assert (
        router.select(_POLICY, opening, scope=scope, score=_yes, deadline=deadline).decision
        == "rule"
    )
    other = opening.model_copy(update={"user": "lee"})
    assert (
        router.select(_POLICY, other, scope=scope, score=_yes, deadline=deadline).decision == "rule"
    )
    history = opening.model_copy(update={"messages": (*opening.messages, *_HISTORY.messages[-2:])})
    assert (
        router.select(_POLICY, history, scope=scope, score=_unused, deadline=deadline).decision
        == "reuse"
    )


@pytest.mark.parametrize(
    "field", ["organization_id", "identity_id", "owner_id", "revision", "alias"]
)
def test_pin_isolation(router: FirstTurnRouter, field: str) -> None:
    """Matching session ids alone cannot transfer decisions between authorities."""
    deadline = RequestDeadline.after(5)
    router.select(_POLICY, _OPENING, scope=_SCOPE, score=_yes, deadline=deadline)
    other = _SCOPE.model_copy(update={field: "other"})
    with pytest.raises(OpenAIProtocolError) as missing:
        router.select(_POLICY, _HISTORY, scope=other, score=_unused, deadline=deadline)
    assert missing.value.status_code == 409


def test_unavailable_storage_never_starts_a_new_decision() -> None:
    """A failed read is a retryable error even for a fresh opening."""

    class UnavailablePins(MemoryRoutingPins):
        """Store whose lookup cannot confirm the presence or absence of a decision."""

        def get(self, key: str) -> RoutingPin | None:
            """Simulate a failed lookup that includes confidential context."""
            raise OSError("sensitive store detail")

    router = FirstTurnRouter(pins=UnavailablePins())
    try:
        with pytest.raises(OpenAIProtocolError) as unavailable:
            router.select(
                _POLICY, _OPENING, scope=_SCOPE, score=_unused, deadline=RequestDeadline.after(5)
            )
        assert unavailable.value.status_code == 503
        assert "sensitive" not in str(unavailable.value)
    finally:
        router.close()


def test_failed_claim_prevents_dispatch_and_response_linking() -> None:
    """A cache that can read but cannot confirm a winner must fail closed."""

    class FailedWrites(MemoryRoutingPins):
        """Store that can confirm misses but cannot accept claims."""

        def claim(self, key: str, proposal: RoutingPin) -> tuple[RoutingPin, bool]:
            """Fail to confirm a write."""
            raise TimeoutError("private storage details")

    router = FirstTurnRouter(pins=FailedWrites())
    try:
        request = _OPENING.model_copy(update={"surface": GatewayApiSurface.RESPONSES})
        with pytest.raises(OpenAIProtocolError) as failed:
            router.select(
                _POLICY, request, scope=_SCOPE, score=_yes, deadline=RequestDeadline.after(5)
            )
        assert failed.value.status_code == 503
        assert "private" not in str(failed.value)
        with pytest.raises(OpenAIProtocolError) as unlinked:
            router.remember_response(
                _SCOPE, request, "request-1", RoutingChoice(model="fast", decision="untargeted")
            )
        assert unlinked.value.status_code == 503
    finally:
        router.close()


def test_expired_scoring_budget_only_blocks_new_inference(router: FirstTurnRouter) -> None:
    """Untargeted openings and existing pins can be resolved without scoring time."""
    expired = RequestDeadline(1)
    with pytest.raises(OpenAIProtocolError) as timed_out:
        router.select(_POLICY, _OPENING, scope=_SCOPE, score=_unused, deadline=expired)
    assert timed_out.value.status_code == 503
    bypass = router.select(
        _POLICY, _OPENING, scope=_SCOPE, score=_unused, deadline=expired, targeted=False
    )
    assert bypass == RoutingChoice(model="fast", decision="untargeted")
    replay = router.select(_POLICY, _HISTORY, scope=_SCOPE, score=_unused, deadline=expired)
    assert replay == RoutingChoice(model="fast", decision="reuse")


@pytest.mark.parametrize("raw", [b"{}", b'{"answers":{"route":{"noul":true}}}', b"invalid"])
def test_bad_answers_are_retryable_and_never_pinned(router: FirstTurnRouter, raw: bytes) -> None:
    """A failure cannot become a default decision that later turns might reuse."""
    deadline = RequestDeadline.after(5)
    with pytest.raises(OpenAIProtocolError) as failed:
        router.select(_POLICY, _OPENING, scope=_SCOPE, score=lambda *_: raw, deadline=deadline)
    assert failed.value.status_code == 503
    assert (
        router.select(_POLICY, _OPENING, scope=_SCOPE, score=_yes, deadline=deadline).decision
        == "rule"
    )


def test_slow_scorer_holds_its_slot_after_timeout() -> None:
    """A stuck transport cannot turn incoming requests into an unbounded queue."""
    router = FirstTurnRouter(pins=MemoryRoutingPins(), max_concurrency=1)
    release = threading.Event()
    entered = threading.Event()
    policy = _POLICY.model_copy(update={"max_wait_ms": 100})

    def stall(request: DecisionRequest, deadline: RequestDeadline) -> bytes:
        """Simulate a scorer that ignores its deadline."""
        entered.set()
        release.wait(timeout=5)
        return b"{}"

    try:
        deadline = RequestDeadline.after(5)
        with pytest.raises(OpenAIProtocolError) as timeout:
            router.select(policy, _OPENING, scope=_SCOPE, score=stall, deadline=deadline)
        assert timeout.value.status_code == 503
        assert entered.is_set()
        with pytest.raises(OpenAIProtocolError) as busy:
            router.select(_POLICY, _OPENING, scope=_SCOPE, score=_unused, deadline=deadline)
        assert busy.value.status_code == 503
    finally:
        release.set()
        router.close()
