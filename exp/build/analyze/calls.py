"""Pinned, resumable Experiential model calls with checked response replay."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from threading import Lock

from pydantic import Field, TypeAdapter, ValidationError

from exp.build.analyze.contracts import AnalysisBinding, AnalyzeInput, ModelPin
from exp.build.analyze.tagging.service import CHAT_ROLES, DECISION_ROLES
from exp.common.core.artifacts import (
    ContractModel,
    JsonObject,
    assert_secret_free,
    canonical_json_bytes,
    sha256_json,
)
from exp.common.project import ProjectStore
from exp.common.project.records import ProjectRecords
from exp.runtime.models.gateway import GatewayOutcomeUnknown, GatewaySession

_REVIEW = "review"
_ROLES = CHAT_ROLES | DECISION_ROLES | {_REVIEW}
_ANSWERS = TypeAdapter(dict[str, float])


def model_pins(options: AnalyzeInput) -> dict[str, ModelPin]:
    """Check every configured role against its gateway capability without opening a client."""
    if set(options.roles) - _ROLES:
        raise ValueError(
            "Unknown model role. Check the analysis role aliases in your configuration."
        )
    resolved = {}
    for role in sorted(_ROLES):
        decision = role in DECISION_ROLES
        alias = options.roles.get(role, options.decision_model if decision else options.llm_model)
        model = options.gateway.require(alias, "decision" if decision else "chat")
        if model.context_tokens <= 1024 or (
            not decision
            and (model.max_output_tokens < 256 or model.max_output_tokens >= model.context_tokens)
        ):
            raise ValueError(
                f"Insufficient capacity for {role}. Check the pinned context and output limits."
            )
        resolved[role] = ModelPin(alias=alias, model=model)
    return resolved


def operation_directory(store: ProjectStore, operation: str) -> Path:
    """Keep accounting separate from the transferable artifact graph."""
    return store.paths.runtime_directory / "build-analyze" / operation


def _events(store: ProjectStore, operation: str) -> ProjectRecords:
    """Bind only the exact operation's private event stream."""
    return ProjectRecords(store.paths.root, store.paths.project_id, "analysis-events-" + operation)


class CallEvent(ContractModel):
    """Verified logical call accounting without prompts or replies.

    Attributes:
        role: Analysis role that used the result.
        reused: Whether a prior operation had already purchased this response.
    """

    role: str
    reused: bool


def progress(store: ProjectStore, operation: str) -> tuple[dict[str, int], dict[str, int]]:
    """Count completed and reused logical calls once, even across process restarts."""
    calls: Counter[str] = Counter()
    reused: Counter[str] = Counter()
    for data in _events(store, operation).events():
        item = CallEvent.model_validate_json(data)
        (reused if item.reused else calls)[item.role] += 1
    return dict(calls), dict(reused)


class _Receipt(ContractModel):
    """Completed decision or typed generation for one exact cache key.

    Attributes:
        key: Digest of model, protocol, view and questions or schema.
        operation: Operation that originally dispatched the call.
        role: First role requesting the result, independent of reuse in later passes.
        response: Verified response encoded as canonical JSON.
    """

    key: str
    operation: str
    role: str
    response: str = Field(repr=False)


class BoundModels:
    """Bind model limits for dry runs and a paid session only after authorization."""

    def __init__(
        self,
        binding: AnalysisBinding,
        *,
        store: ProjectStore | None = None,
        operation: str = "",
        session: GatewaySession | None = None,
        refresh: bool = False,
    ) -> None:
        """Bind one immutable configuration without loading keys or creating storage."""
        self.binding = binding
        self._session = session
        self._operation = operation
        self._refresh = refresh
        self._cache = (
            ProjectRecords(store.paths.root, store.paths.project_id, "analysis-call")
            if store
            else None
        )
        self._events = _events(store, operation) if store else None
        # Equal prompts from different evidence units share one paid receipt.
        # Stripes bound lock storage independently of corpus size.
        self._key_locks = tuple(Lock() for _ in range(256))

    def context_tokens(self, role: str) -> int:
        """Resolve the context capacity of this model role."""
        return self.binding.models[role].model.context_tokens

    def output_tokens(self, role: str) -> int:
        """Resolve the numeric output ceiling declared for this role."""
        return self.binding.models[role].model.max_output_tokens

    def _resolve[T](
        self,
        role: str,
        request: JsonObject,
        parse: Callable[[str], T],
        invoke: Callable[[GatewaySession, str], str],
    ) -> T:
        """Claim each dispatch before spending, leaving ambiguous attempts blocked."""
        if self._session is None or self._events is None or self._cache is None:
            raise ValueError("Preview cannot dispatch model calls. Authorize analysis first.")
        pin = self.binding.models[role]
        key = sha256_json(
            [
                self.binding.producer,
                self.binding.gateway_sha256,
                pin.model_dump(mode="json"),
                self._operation if self._refresh else None,
                request,
            ]
        )
        with self._key_locks[int(key[:2], 16)]:
            return self._resolve_key(role, key, pin.alias, parse, invoke)

    def _resolve_key[T](
        self,
        role: str,
        key: str,
        alias: str,
        parse: Callable[[str], T],
        invoke: Callable[[GatewaySession, str], str],
    ) -> T:
        """Read or create one exact receipt while equal prompts share a stripe."""
        assert self._session is not None and self._events is not None and self._cache is not None
        cached = self._cache.read(key)
        if cached is not None:
            if cached == b"pending":
                raise ValueError(
                    f"Unresolved {role} call {key}. Reconcile the operation before retrying."
                )
            receipt = _Receipt.model_validate_json(cached)
            if receipt.key != key:
                raise ValueError("Analysis call binding changed. Restore the original project.")
            result = parse(receipt.response)
        else:
            self._cache.write(key, b"pending", exclusive=True)
            try:
                raw = invoke(self._session, alias)
                result = parse(raw)
            except GatewayOutcomeUnknown:
                raise
            except ValueError:
                # The gateway returned a known failure or refused before dispatch.
                self._cache.replace(key, expected=b"pending", replacement=None)
                raise
            receipt = _Receipt(key=key, operation=self._operation, role=role, response=raw)
            self._cache.replace(key, expected=b"pending", replacement=canonical_json_bytes(receipt))
        event = CallEvent(
            role=role, reused=receipt.operation != self._operation or receipt.role != role
        )
        self._events.append(f"{role}:{key}", canonical_json_bytes(event))
        return result

    def chat[T: ContractModel](
        self,
        role: str,
        instructions: str,
        payload: JsonObject,
        response: type[T],
        *,
        max_tokens: int = 4096,
    ) -> T:
        """Validate the exact typed response and permit one bounded repair of malformed JSON."""

        def parse(raw: str) -> T:
            """Validate the payload-dependent output without exposing private model text."""
            try:
                parsed = response.model_validate_json(raw, context=payload)
                assert_secret_free(parsed)
                return parsed
            except ValueError:
                raise ValueError(
                    f"Invalid {role} reply. Check the model and response limit, then resume."
                ) from None

        def invoke(session: GatewaySession, alias: str) -> str:
            """Keep only validated results and send no invalid content into repair prompts."""
            prompt = instructions
            for attempt in range(2):
                raw = session.chat(
                    alias, prompt, payload, max_tokens=max_tokens, reasoning_effort="none"
                )
                try:
                    value = parse(raw)
                    return canonical_json_bytes(value).decode()
                except ValueError:
                    if attempt:
                        raise
                    prompt += "\nInvalid output. Return the required JSON including all IDs."
            raise AssertionError("missing chat attempts")

        return self._resolve(
            role,
            {
                "instructions": instructions,
                "payload": payload,
                "max_tokens": max_tokens,
                "schema": response.__name__,
            },
            parse,
            invoke,
        )

    def decide(self, role: str, state: JsonObject, questions: dict[str, str]) -> dict[str, float]:
        """Require one answer per ordered question, preserving probabilities on replay."""

        def parse(raw: str) -> dict[str, float]:
            """Reject mismatched, missing or invalid decisions during replay."""
            try:
                answers = _ANSWERS.validate_json(raw, strict=True)
            except ValidationError:
                raise ValueError(
                    "Invalid cached probabilities. Restore verified analysis records."
                ) from None
            if answers.keys() != questions.keys() or any(
                not math.isfinite(x) or not 0 <= x <= 1 for x in answers.values()
            ):
                raise ValueError("Decision evidence differs. Restore verified analysis records.")
            return {key: answers[key] for key in questions}

        def invoke(session: GatewaySession, alias: str) -> str:
            """Use the admitted gateway's native decisions surface."""
            return canonical_json_bytes(session.decide(alias, state, questions)).decode()

        return self._resolve(
            role,
            {"state": state, "questions": [[k, v] for k, v in questions.items()]},
            parse,
            invoke,
        )
