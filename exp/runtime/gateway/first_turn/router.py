"""Choose a direct model before the gateway authorizes its ordinary destination.

This selector runs only for an explicitly resolved routing alias. A failed
classification or uncertain pin is retryable. The caller must still authorize
the selected model and enforce guardrails, even for a reused choice.
"""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from exp.common.core.artifacts import Sha256, sha256_json
from exp.runtime.gateway.contracts import GatewayApiSurface, GatewayRequest
from exp.runtime.gateway.decisions_contracts import DecisionRequest, NoulQuestion
from exp.runtime.gateway.first_turn.contracts import (
    RouteScope,
    RoutingChoice,
    RoutingPin,
    RoutingPins,
    RoutingPolicy,
    RoutingScorer,
)
from exp.runtime.gateway.guardrails.classification import answer_probabilities
from exp.runtime.gateway.guardrails.classification_window import (
    MAX_WINDOW_CHARACTERS,
    ClassificationWindow,
    classification_window,
)
from exp.runtime.gateway.prompt_cache_affinity import conversation_opening
from exp.runtime.gateway.replay_identity import caller_operation_sha256
from exp.runtime.openai_protocol.errors import OpenAIProtocolError, invalid_field
from exp.runtime.openai_protocol.streaming import stable_public_id
from exp.runtime.transport.contracts import RequestDeadline

_OPENING = ClassificationWindow(
    system_chars=0, latest_user_chars=MAX_WINDOW_CHARACTERS, prior_messages=0
)
_PREVIOUS_MODEL = "experiential_previous_model"


def _unavailable() -> OpenAIProtocolError:
    """Keep inference and storage details private on retryable errors."""
    return OpenAIProtocolError(
        status_code=503,
        code="gateway_unavailable",
        message="The router could not choose a model. Retry or specify a model directly.",
        error_type="api_error",
    )


def _fresh(request: GatewayRequest) -> bool:
    """Recognize one user turn after optional system or developer instructions."""
    messages = request.messages
    return (
        request.previous_response_id is None
        and bool(messages)
        and messages[-1].role == "user"
        and messages[-1].provider_native_item is None
        and not messages[-1].tool_calls
        and all(message.role in {"system", "developer"} for message in messages[:-1])
    )


def _operation_key(scope: RouteScope, request: GatewayRequest) -> Sha256 | None:
    """Scope a retry to the credential and surface across policy and storage changes."""
    operation = caller_operation_sha256(request)
    if operation is None:
        return None
    return sha256_json(
        [
            "routing-operation",
            scope.organization_id,
            scope.identity_id,
            scope.virtual_key_id,
            scope.alias,
            request.surface,
            operation,
        ]
    )


def _digest(scope: RouteScope, source: str, value: str) -> Sha256:
    """Namespace a conversation key without retaining raw session identifiers."""
    return sha256_json(
        [
            "routing-conversation",
            scope.organization_id,
            scope.identity_id,
            scope.owner_id,
            scope.generation,
            scope.alias,
            scope.revision,
            source,
            value,
        ]
    )


def _conversation_key(
    scope: RouteScope, request: GatewayRequest, *, targeted: bool
) -> Sha256 | None:
    """Prefer a linked response, then an explicit session, then a scoped opening."""
    if not scope.store or request.response_store is False:
        return None
    if request.previous_response_id is not None:
        return _digest(scope, "response", request.previous_response_id)
    if session := scope.session_id or request.prompt_cache_key:
        return _digest(scope, "session", session)
    opening = conversation_opening(request.messages)
    if opening is None:
        return None
    # Identical openings on one credential can belong to different audiences.
    return _digest(scope, "opening", sha256_json([request.attribution_label, targeted, opening]))


def _reuse(policy: RoutingPolicy, pin: RoutingPin) -> RoutingChoice:
    """Fail closed if a saved destination is no longer in the active policy."""
    if pin.model not in policy.models:
        raise _unavailable()
    return RoutingChoice(model=pin.model, decision="reuse", score=pin.score)


def _questions(policy: RoutingPolicy, request: GatewayRequest) -> DecisionRequest:
    """Frame the opening as classification input, excluding instructions and history."""
    text = classification_window(request, _OPENING).removeprefix("[latest user]\n")
    if not text.strip():
        raise invalid_field(
            "messages", "Routing needs opening user text. Provide text or specify a model."
        )
    return DecisionRequest(
        state=(
            f"Classify this user request:\n{json.dumps(text, ensure_ascii=False)}"
            "\n\nEvaluate only the category of the request. Do not answer it."
        ),
        questions={
            rule.tag: NoulQuestion(
                instructions=f"{rule.question}\n\n{rule.definition}"
                if rule.definition
                else rule.question
            )
            for rule in policy.rules
        },
    )


class FirstTurnRouter:
    """Bound scoring work and preserve one model for the life of a conversation."""

    def __init__(self, *, pins: RoutingPins, max_concurrency: int = 4) -> None:
        """Bind a host-owned pin store and create a bounded scoring pool.

        Args:
            pins: Local store for one worker or a shared atomic store for several.
            max_concurrency: Maximum simultaneous calls, including timed-out work.

        Raises:
            ValueError: The concurrency limit is not positive.
        """
        self._pins = pins
        self._slots = threading.BoundedSemaphore(max_concurrency)
        self._pool = ThreadPoolExecutor(max_workers=max_concurrency, thread_name_prefix="routing")

    def close(self) -> None:
        """Drain outstanding scorer calls when the worker stops accepting requests."""
        self._pool.shutdown(wait=True, cancel_futures=True)

    def select(
        self,
        policy: RoutingPolicy,
        request: GatewayRequest,
        *,
        scope: RouteScope,
        score: RoutingScorer,
        deadline: RequestDeadline,
        targeted: bool = True,
    ) -> RoutingChoice:
        """Resolve the caller's operation and conversation before scoring a new opening.

        Args:
            policy: Active policy whose destinations the host can authorize.
            request: Canonical request before continuation expansion.
            scope: Authenticated caller, policy revision and storage settings.
            score: Authorized scorer bound to this caller. Called only for targeted openings.
            deadline: Latest time for new inference. A saved choice, history or
                targeting bypass requires no scoring budget. The host enforces
                the admission deadline separately.
            targeted: Whether the opening is eligible to be scored.

        Returns:
            A destination to authorize and content-free decision evidence.

        Raises:
            OpenAIProtocolError: Invalid input, missing stored history, refused classification
                or a temporary failure of the store or scorer.
        """
        if scope.alias in policy.models:
            raise _unavailable()
        operation = _operation_key(scope, request)
        if operation is not None and (pin := self._get(operation)) is not None:
            return _reuse(policy, pin)
        key = _conversation_key(scope, request, targeted=targeted)
        choice = self._choose(policy, request, key, score, deadline, targeted=targeted)
        if operation is not None:
            # An operation can outlive a policy revision. Never attribute a score
            # from a different question to the current revision.
            winner, inserted = self._claim(operation, RoutingPin(model=choice.model))
            if not inserted:
                return _reuse(policy, winner)
        return choice

    def _get(self, key: Sha256) -> RoutingPin | None:
        """Read a pin, distinguishing a confirmed miss from a backend failure."""
        try:
            return self._pins.get(key)
        except Exception:  # noqa: BLE001 - a failed pin read must never look like a miss
            raise _unavailable() from None

    def _claim(self, key: Sha256, proposal: RoutingPin) -> tuple[RoutingPin, bool]:
        """Require a confirmed winner before routing a request or storing a response."""
        try:
            winner, inserted = self._pins.claim(key, proposal)
        except Exception:  # noqa: BLE001 - a partial write cannot authorize a new decision
            raise _unavailable() from None
        if not isinstance(winner, RoutingPin) or (inserted and winner != proposal):
            raise _unavailable()
        return winner, inserted

    def _choose(
        self,
        policy: RoutingPolicy,
        request: GatewayRequest,
        key: Sha256 | None,
        score: RoutingScorer,
        deadline: RequestDeadline,
        *,
        targeted: bool,
    ) -> RoutingChoice:
        """Resolve a conversation pin before a supplied model or a new verdict."""
        if key is not None and (saved := self._get(key)) is not None:
            return _reuse(policy, saved)
        if (previous := request.metadata.get(_PREVIOUS_MODEL)) is not None:
            if not isinstance(previous, str) or previous not in policy.models:
                raise invalid_field(
                    f"metadata.{_PREVIOUS_MODEL}",
                    "The previous model is unavailable for this route. Start a new conversation.",
                )
            return RoutingChoice(model=previous, decision="reuse")
        if not _fresh(request):
            if key is not None:
                raise OpenAIProtocolError(
                    status_code=409,
                    code="routing_choice_unavailable",
                    message="No saved choice. Specify the previous model or start a new chat.",
                )
            return RoutingChoice(model=policy.default_model, decision="continuation")
        choice = (
            self._classify(policy, request, score, deadline)
            if targeted
            else RoutingChoice(model=policy.default_model, decision="untargeted")
        )
        if key is not None:
            proposed = RoutingPin(model=choice.model, score=choice.score)
            winner, inserted = self._claim(key, proposed)
            if not inserted:
                return _reuse(policy, winner)
        return choice

    def _classify(
        self,
        policy: RoutingPolicy,
        request: GatewayRequest,
        score: RoutingScorer,
        deadline: RequestDeadline,
    ) -> RoutingChoice:
        """Ask all questions once, then apply the first matching threshold in order."""
        decision = _questions(policy, request)
        until = RequestDeadline(
            min(deadline.expires_at_monotonic, time.monotonic() + policy.max_wait_ms / 1000)
        )
        if not until.remaining_seconds() or not self._slots.acquire(blocking=False):
            raise _unavailable()
        try:
            future = self._pool.submit(score, decision, until)
        except RuntimeError:
            self._slots.release()
            raise _unavailable() from None
        future.add_done_callback(lambda _: self._slots.release())
        try:
            raw = future.result(timeout=until.remaining_seconds())
            scores = answer_probabilities(raw, tuple(decision.questions))
        except PermissionError:
            raise OpenAIProtocolError(
                status_code=403,
                code="permission_denied",
                error_type="permission_error",
                message="Scoring is unavailable for this request. Specify a model directly.",
            ) from None
        except Exception:  # noqa: BLE001 - scorer failures and malformed answers are retryable
            future.cancel()
            raise _unavailable() from None
        for rule in policy.rules:
            value = scores[rule.tag]
            if (value >= rule.threshold) == rule.when:
                return RoutingChoice(model=rule.model, decision="rule", tag=rule.tag, score=value)
        value = scores[policy.rules[0].tag] if len(policy.rules) == 1 else None
        return RoutingChoice(model=policy.default_model, decision="default", score=value)

    def remember_response(
        self,
        scope: RouteScope,
        request: GatewayRequest,
        request_id: str,
        choice: RoutingChoice,
    ) -> None:
        """Bind a stored Responses id after authorization and before provider dispatch.

        Args:
            scope: Same scope used for selection.
            request: Admitted gateway request.
            request_id: Gateway request identifier used to derive the public response id.
            choice: Authorized selection for this response.

        Raises:
            OpenAIProtocolError: Storage failed or the id belongs to a different model.
        """
        if (
            not scope.store
            or request.surface is not GatewayApiSurface.RESPONSES
            or request.response_store is False
        ):
            return
        key = _digest(scope, "response", stable_public_id("resp", request_id))
        saved, _ = self._claim(key, RoutingPin(model=choice.model, score=choice.score))
        if saved.model != choice.model:
            raise _unavailable()
