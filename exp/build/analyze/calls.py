"""Pinned, resumable Experiential model calls with checked response replay."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from pathlib import Path
from threading import Lock

from pydantic import Field, TypeAdapter

from exp.build.analyze.contracts import AnalysisBinding, AnalyzeInput, ModelPin
from exp.build.analyze.errors.contracts import Probability
from exp.common.core.artifacts import (
    ContractModel,
    JsonObject,
    canonical_json_bytes,
    sha256_json,
)
from exp.common.models import Embedding
from exp.common.project import ProjectStore
from exp.common.project.records import ProjectRecords
from exp.runtime.models.gateway import GatewayOutcomeUnknown, GatewaySession

TOOL_ROLE = "tools.embed"
_SCORES = TypeAdapter(dict[str, Probability])


def model_pins(options: AnalyzeInput, *, include_tools: bool = True) -> dict[str, ModelPin]:
    """Resolve precisely the selected roles without opening a provider session."""
    endpoint = sha256_json(options.gateway.base_url)
    result: dict[str, ModelPin] = {}
    if include_tools:
        alias = options.embedding_model
        result[TOOL_ROLE] = ModelPin(
            endpoint_sha256=endpoint, alias=alias, model=options.gateway.require(alias, "embedding")
        )
    if options.decision_roles:
        alias = options.require_decision_alias(options.decision_model)
        decision = ModelPin(
            endpoint_sha256=endpoint,
            alias=alias,
            model=options.gateway.require(alias, "decision"),
        )
        result.update(dict.fromkeys(options.decision_roles, decision))
    return result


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
    """Completed embedding or decision for one exact cache key.

    Attributes:
        key: Digest of model, protocol, request and response schema.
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
        store: ProjectStore,
        operation: str,
        session: GatewaySession | None = None,
    ) -> None:
        """Bind one immutable configuration without loading keys or creating storage."""
        self.binding = binding
        self._session = session
        self._operation = operation
        self._cache = ProjectRecords(store.paths.root, store.paths.project_id, "analysis-call")
        self._events = _events(store, operation)
        # Equal prompts from different evidence units share one paid receipt.
        # Stripes bound lock storage independently of corpus size.
        self._key_locks = tuple(Lock() for _ in range(256))

    def _key(self, role: str, request: JsonObject) -> str:
        """Bind receipts to the exact deployed model independently of other roles."""
        pin = self.binding.models[role]
        return sha256_json([self.binding.producer, pin.model_dump(mode="json"), role, request])

    def _receipt(self, role: str, key: str) -> _Receipt | None:
        """Reject incomplete work or mismatched pins before admitting another request."""
        raw = self._cache.read(key)
        if raw is None:
            return None
        if raw == b"pending":
            raise ValueError(
                f"Unresolved {role} call {key}. Reconcile the operation before retrying."
            )
        receipt = _Receipt.model_validate_json(raw)
        if receipt.key != key or receipt.role != role:
            raise ValueError("Analysis call binding changed. Restore the original project.")
        return receipt

    def has_tool_embedding(self, text: str) -> bool:
        """Inspect verified stored vectors without creating events or loading credentials."""
        receipt = self._receipt(TOOL_ROLE, self._key(TOOL_ROLE, {"input": text}))
        if not receipt:
            return False
        Embedding.model_validate_json(receipt.response)
        return True

    @staticmethod
    def _scores(raw: str, questions: dict[str, str]) -> dict[str, float]:
        """Require finite probabilities for exactly the selected questions on every replay."""
        scores = _SCORES.validate_json(raw, strict=True)
        if scores.keys() != questions.keys():
            raise ValueError(
                "Decision receipt differs from the selected questions. Restore verified evidence."
            )
        return scores

    def cached_decision(
        self, role: str, digest: str, questions: dict[str, str]
    ) -> dict[str, float] | None:
        """Return verified prior scores for a dependent preview, without recording any calls."""
        receipt = self._receipt(role, self._key(role, {"digest": digest}))
        return self._scores(receipt.response, questions) if receipt else None

    def decide(
        self, role: str, digest: str, data: JsonObject, questions: dict[str, str]
    ) -> dict[str, float]:
        """Resolve a decision receipt independently of downstream score cutoffs."""

        def parse(raw: str) -> dict[str, float]:
            """Verify the scores before recording the response."""
            return self._scores(raw, questions)

        def invoke(session: GatewaySession, alias: str) -> str:
            """Ask the packet's questions in one metered SystemOne batch."""
            return canonical_json_bytes(session.decide(alias, data, questions)).decode()

        return self._resolve(role, {"digest": digest}, parse, invoke)

    def _resolve[T](
        self,
        role: str,
        request: JsonObject,
        parse: Callable[[str], T],
        invoke: Callable[[GatewaySession, str], str],
    ) -> T:
        """Claim each dispatch before spending, leaving ambiguous attempts blocked."""
        pin = self.binding.models[role]
        key = self._key(role, request)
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
        receipt = self._receipt(role, key)
        if receipt is not None:
            result = parse(receipt.response)
        else:
            if self._session is None:
                raise ValueError("Missing a cached model result. Review a fresh analysis preview.")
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
        event = CallEvent(role=role, reused=receipt.operation != self._operation)
        self._events.append(f"{role}:{key}", canonical_json_bytes(event))
        return result

    def embed(self, text: str) -> Embedding:
        """Resolve one unique text against the pinned vector model."""

        def parse(raw: str) -> Embedding:
            """Require finite, unit-normalized coordinates on every replay."""
            return Embedding.model_validate_json(raw)

        def invoke(session: GatewaySession, alias: str) -> str:
            """Embed a single definition so additions reuse every prior definition."""
            (vector,) = session.embed(alias, (text,))
            return canonical_json_bytes(vector).decode()

        return self._resolve(TOOL_ROLE, {"input": text}, parse, invoke)
