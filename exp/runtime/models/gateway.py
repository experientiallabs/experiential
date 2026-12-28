"""Run budgeted embedding, chat and decision requests against pinned Experiential gateway aliases.

A caller authorizes the budget after local planning, then owns one GatewaySession
for the operation. The gateway owns upstream routing and retries. The client
never redials an HTTP request with an unknown outcome.
"""

from __future__ import annotations

import ipaddress
import json
import math
import os
import random
import sqlite3
import time
from collections.abc import Mapping
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Lock, local
from types import TracebackType
from typing import Literal, Self
from urllib.parse import urlsplit

import httpx
from pydantic import Field, JsonValue, field_validator, model_validator

from exp.common.core.artifacts import (
    ArtifactId,
    ContractModel,
    JsonObject,
    assert_text_secret_free,
    canonical_json_bytes,
    sha256_json,
)
from exp.common.models import Embedding
from exp.common.models.client import RequestAdmissionRefused
from exp.common.project import ArtifactStore, ArtifactStoreError
from exp.runtime.gateway.decisions_contracts import (
    MAX_DECISION_QUESTIONS,
    DecisionRequest,
    NoulQuestion,
)
from exp.runtime.models.dispatch_ledger import DispatchLedger
from exp.runtime.models.providers.admitted_transport import (
    AdmittedJsonTransport,
    DispatchDeadlineExpired,
    RejectedProviderResponse,
)
from exp.runtime.models.providers.backpressure import (
    HostProviderAdmission,
    ProviderAdmissionRefused,
)
from exp.runtime.models.providers.openai_compatible import (
    OpenAICompatibleResponseError,
    openai_embedding_request,
    openai_embedding_response,
)
from exp.runtime.models.registry import gateway_admission_origin
from exp.runtime.models.spend_ceiling import (
    AliasTariff,
    OperationSpendCeiling,
    SpendSummary,
    is_embedding_endpoint,
    observed_token_usage,
)
from exp.runtime.models.spend_ceiling import (
    read_spend_summary as read_gateway_spend,
)
from exp.runtime.transport.contracts import (
    JsonHttpResponse,
    JsonHttpTransport,
    ProviderTransportError,
    public_error_code,
)
from exp.runtime.transport.httpx_transport import HttpxJsonTransport, provider_ssl_context
from exp.runtime.transport.retry import RetryPolicy, retry_delay_seconds

__all__ = [
    "GatewayAdmissionRefused",
    "GatewayCallError",
    "GatewayCompletionLimit",
    "GatewayInvalidCompletion",
    "GatewayModel",
    "GatewayOutcomeUnknown",
    "GatewayResponseRejected",
    "GatewaySession",
    "GatewaySettings",
    "read_gateway_spend",
    "rejected_gateway_response",
]

type ModelKind = Literal["chat", "decision", "embedding"]
_FRAMING_TOKENS = 1024


def _loopback(host: str) -> bool:
    """Recognize local IPv4, IPv6 and localhost gateway names."""
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host == "localhost"


class GatewayCallError(ValueError):
    """Report a local refusal or a completed response that cannot be used."""


class GatewayAdmissionRefused(GatewayCallError):
    """A temporary refusal before billable dispatch. Resume the saved operation later."""


class GatewayCompletionLimit(GatewayCallError):
    """A metered chat completion ended at its length limit without a usable answer."""

    def __init__(self, *, reasoning_only: bool) -> None:
        """Distinguish a truncated answer from a budget spent entirely on reasoning."""
        self.reasoning_only = reasoning_only
        super().__init__(
            "Reasoning exhausted the completion limit without an answer. "
            "Check the reasoning effort or select a different deployment."
            if reasoning_only
            else "Chat reached its completion limit. Increase the output allowance."
        )


class GatewayInvalidCompletion(GatewayCallError):
    """A settled chat request returned no usable completed text."""


class GatewayResponseRejected(GatewayCallError):
    """A settled response failed the provider output boundary and was discarded."""


class GatewayOutcomeUnknown(GatewayCallError):
    """Require investigation before dispatching again after an ambiguous request."""

    def __init__(self, message: str, *, timed_out: bool = False) -> None:
        """Keep explicit deadline evidence separate from uncertain billing."""
        self.timed_out = timed_out
        self.attempt_id: str | None = None
        self.failure_kind = "timeout" if timed_out else "unconfirmed_response"
        super().__init__(message)


class GatewayModel(ContractModel):
    """One authorized gateway alias revision and its operator-declared cost bounds.

    Attributes:
        identity: Exact expected x-gateway-alias-revision receipt.
        kind: Embeddings, chat completions or native probability decisions.
        context_tokens: Maximum context available to a single model call.
        max_output_tokens: Output limit for chat or per decision question, zero for embeddings.
        input_usd_per_million: Upper bound on billed input rates for this revision.
        output_usd_per_million: Upper bound on billed output rates for this revision.
    """

    identity: str = Field(min_length=1, max_length=256, pattern=r"^[A-Za-z0-9_.:-]+$")
    kind: ModelKind
    context_tokens: int = Field(gt=0, strict=True)
    max_output_tokens: int = Field(ge=0, strict=True)
    input_usd_per_million: float = Field(ge=0, strict=True, allow_inf_nan=False)
    output_usd_per_million: float = Field(ge=0, strict=True, allow_inf_nan=False)

    @model_validator(mode="after")
    def _output_limit(self) -> Self:
        """Allow zero output capacity only for input-priced embeddings."""
        if self.kind == "embedding":
            if self.max_output_tokens or self.output_usd_per_million:
                raise ValueError("Use zero output capacity and price for embeddings.")
        elif not self.max_output_tokens:
            raise ValueError("Set a positive output token limit.")
        return self

    @field_validator("identity")
    @classmethod
    def _validate_pin(cls, value: str) -> str:
        """Keep secrets out of saved model identifiers."""
        assert_text_secret_free(value)
        return value

    def tariff(self, question_count: int = 1) -> AliasTariff:
        """Reserve repeated state and output for each question in native decisions."""
        if not 1 <= question_count <= MAX_DECISION_QUESTIONS:
            raise ValueError(f"Use between 1 and {MAX_DECISION_QUESTIONS} questions per call.")
        if self.kind != "decision" and question_count != 1:
            raise ValueError("Only decision models accept multiple questions.")
        return AliasTariff(
            input_usd_per_million=self.input_usd_per_million,
            output_usd_per_million=self.output_usd_per_million,
            context_window_tokens=self.context_tokens,
            default_output_tokens=self.max_output_tokens * question_count,
            repeated_input=question_count,
            input_framing_tokens=_FRAMING_TOKENS,
        )

    def bound_usd(
        self,
        question_count: int = 1,
        *,
        input_bytes: int | None = None,
        max_tokens: int | None = None,
    ) -> float:
        """Bound one logical request including the optional decision repair.

        Args:
            question_count: Number of repeated decision propositions, one for chat.
            input_bytes: Conservative upper bound on encoded request body bytes, or
                None to reserve the full model window.
            max_tokens: Explicit chat output limit, or the configured maximum.

        Returns:
            Worst-case USD under the operator's pinned prices. A separately
            requested chat repair needs its own call allowance.
        """
        tariff = self.tariff(question_count)
        size = self.context_tokens if input_bytes is None else min(input_bytes, self.context_tokens)
        output = (
            self.max_output_tokens if max_tokens is None or self.kind == "decision" else max_tokens
        )
        if self.kind == "embedding":
            if input_bytes is None or input_bytes <= 0 or max_tokens is not None:
                raise ValueError("Supply the encoded input size for embeddings.")
            size = input_bytes
        elif size < 0 or output <= 0 or output > self.max_output_tokens:
            raise ValueError("Use a nonnegative byte bound and an output limit within capacity.")
        amount = tariff.cost_usd(
            (size + tariff.input_framing_tokens) * question_count,
            output * question_count,
        )
        if amount is None or not math.isfinite(amount * 2):
            raise ValueError("Set complete, finite upper-bound gateway prices.")
        return amount * (2 if self.kind == "decision" else 1)


class GatewaySettings(ContractModel):
    """Credential-free connection settings and permitted model revision pins.

    Attributes:
        base_url: Experiential gateway API root. Cleartext requires loopback.
        key_env: Name of the gateway key variable, read only at execution.
        models: Allowed gateway aliases and their exact capability and price pins.
        timeout_seconds: Maximum time for one gateway request, in seconds.
    """

    base_url: str = "http://127.0.0.1:8000/v1"
    key_env: str = Field(default="EXP_GATEWAY_KEY", pattern=r"^[A-Za-z_][A-Za-z_0-9]*$")
    models: dict[ArtifactId, GatewayModel] = Field(default_factory=dict)
    timeout_seconds: float = Field(default=300.0, gt=0, allow_inf_nan=False)

    @field_validator("base_url")
    @classmethod
    def _gateway_url(cls, value: str) -> str:
        """Refuse embedded credentials and sending trace evidence over remote HTTP."""
        parsed = urlsplit(value)
        host = parsed.hostname or ""
        if (
            not host
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
            or parsed.path not in ("/v1", "/v1/")
            or parsed.scheme not in ("https", "http")
            or (parsed.scheme == "http" and not _loopback(host))
            or parsed.port == 0
            or "\\" in value
            or any(c.isspace() for c in value)
        ):
            raise ValueError(
                "Use an Experiential /v1 gateway URL without credentials, HTTPS or local loopback."
            )
        return value.rstrip("/")

    @property
    def loopback(self) -> bool:
        """Return whether local alias configuration can supply revision and rate pins."""
        return _loopback(urlsplit(self.base_url).hostname or "")

    def require(self, alias: str, kind: ModelKind) -> GatewayModel:
        """Return the matching configured model or refuse before credentials or I/O."""
        model = self.models.get(alias)
        if model is None or model.kind != kind:
            raise GatewayCallError(
                f"Configure a pinned gateway {kind} model with prices for the selected alias."
            )
        return model

    @property
    def fingerprint(self) -> str:
        """Identify endpoint, revisions, limits and rates independently of credentials."""
        return sha256_json(self)


def _probabilities(body: JsonObject, questions: dict[str, str]) -> dict[str, float]:
    """Validate exact response IDs and finite probabilities, including exact zeros."""
    answers = body.get("answers")
    if not isinstance(answers, dict) or set(answers) != set(questions):
        raise GatewayCallError("Decision answer IDs differ. Check the decision model and retry.")
    results: dict[str, float] = {}
    for key in questions:
        value = answers[key]
        if not isinstance(value, dict) or value.get("type") != "noul":
            raise GatewayCallError("Invalid decision answer type. Use a SystemOne gateway alias.")
        number = value.get("noul")
        if (
            isinstance(number, bool)
            or not isinstance(number, (float, int))
            or not 0.0 <= number <= 1.0
        ):
            raise GatewayCallError(
                "Invalid decision probability. Check the decision model and retry."
            )
        results[key] = float(number)
    return results


def rejected_gateway_response(
    response: JsonHttpResponse, *, alias: str, embedding: bool
) -> JsonHttpResponse:
    """Reduce a rejected gateway reply to verified usage and an opaque digest for host meters.

    Args:
        response: Decoded reply refused by the host receipt validator.
        alias: Authorized alias from the original request.
        embedding: Whether the request used the input-only embedding endpoint.

    Returns:
        A rejection marker for the admitted transport to settle without retaining content.

    Raises:
        GatewayOutcomeUnknown: The gateway did not confirm the model and usage.
    """
    usage = observed_token_usage(response.body, embedding=embedding)
    if (
        response.status_code != 200
        or response.body.get("model") != alias
        or not usage
        or usage == (0, 0)
    ):
        raise GatewayOutcomeUnknown("Unverified rejected response. Reconcile gateway usage.")
    return JsonHttpResponse(
        status_code=200,
        body={"model": alias, "usage": {"prompt_tokens": usage[0], "completion_tokens": usage[1]}},
        rejected_body_sha256=sha256_json(response.body),
    )


class _VerifiedResponses(JsonHttpTransport):
    """Check the gateway's billing evidence inside an admitted transport attempt.

    Validation happens before settlement so an unknown response retains the
    reservation. A valid but malformed application reply can still be charged
    and repaired once under the remaining budget.
    """

    def __init__(self, inner: JsonHttpTransport) -> None:
        """Bind the single-attempt transport that owns HTTP and authentication."""
        self._inner = inner

    def get(
        self, url: str, *, headers: Mapping[str, str], timeout_seconds: float
    ) -> JsonHttpResponse:
        """Pass unbilled metadata through to the underlying transport."""
        return self._inner.get(url, headers=headers, timeout_seconds=timeout_seconds)

    def post(
        self,
        url: str,
        *,
        headers: Mapping[str, str],
        payload: JsonObject,
        timeout_seconds: float,
    ) -> JsonHttpResponse:
        """Require authenticated response identity and usage before charging."""
        try:
            response = self._inner.post(
                url, headers=headers, payload=payload, timeout_seconds=timeout_seconds
            )
        except TimeoutError:
            raise GatewayOutcomeUnknown(
                "Gateway request timed out. Reconcile usage before retrying.", timed_out=True
            ) from None
        except ProviderTransportError as exc:
            if isinstance(exc.__cause__, httpx.TimeoutException) or exc.status_code in (408, 504):
                raise GatewayOutcomeUnknown(
                    "Gateway request timed out. Reconcile usage before retrying.", timed_out=True
                ) from None
            # The authenticated receipt survives an empty or undecodable error body.
            if not exc.known_unbilled or exc.status_code != 429:
                raise
            return JsonHttpResponse(
                status_code=429,
                body={},
                known_unbilled=True,
                retry_after_seconds=exc.retry_after_seconds,
            )
        if response.known_unbilled:
            # Retain only the trusted refusal. Error text is unnecessary for a retry.
            return JsonHttpResponse(
                429, {}, known_unbilled=True, retry_after_seconds=response.retry_after_seconds
            )
        if response.status_code != 200:
            if response.status_code in (400, 401, 403, 404, 422):
                return response
            unknown = GatewayOutcomeUnknown(
                "Gateway call did not succeed. Reconcile usage before retrying.",
                timed_out=response.status_code in (408, 504)
                or public_error_code(response.body) == "deadline_exceeded",
            )
            unknown.failure_kind = f"http_{response.status_code}"
            raise unknown
        usage = observed_token_usage(response.body, embedding=is_embedding_endpoint(url))
        if response.body.get("model") != payload["model"] or usage is None or usage == (0, 0):
            raise GatewayOutcomeUnknown(
                "Gateway model or usage is missing or inconsistent. "
                "Reconcile the call before retrying."
            )
        return response


class GatewaySession:
    """Issue admitted requests to an Experiential gateway using one operation ledger.

    The caller must authorize the supplied dollar limit before constructing the
    session. Use it as a context manager. An injected transport is caller-owned
    and trusted to bind response metadata to the configured alias revisions.
    """

    def __init__(
        self,
        settings: GatewaySettings,
        *,
        ledger: Path,
        max_usd: float,
        artifacts: ArtifactStore,
        transport: JsonHttpTransport | None = None,
    ) -> None:
        """Bind immutable settings, credentials, spend authority and attempt receipts."""
        self._settings = settings.model_copy(deep=True)
        self._last_charge = local()
        self._cooldown_lock = Lock()
        self._not_before: dict[str, float] = {}
        self._key = os.environ.get(settings.key_env, "").strip()
        if (
            not self._key
            or not self._key.isascii()
            or any(ord(c) < 33 or ord(c) > 126 for c in self._key)
        ):
            raise GatewayCallError(f"Set {settings.key_env} to a valid Experiential gateway key.")
        tariffs = {
            _tariff_id(alias, count): replace(model.tariff(count), accounting_alias=alias)
            for alias, model in self._settings.models.items()
            for count in range(1, 1 + (MAX_DECISION_QUESTIONS if model.kind == "decision" else 1))
        }
        self._ledger = DispatchLedger(
            ledger.with_name(ledger.name + ".attempts"),
            cap=2**63 - 1,
            phase_config_sha256=self.fingerprint,
        )
        self._ceiling = OperationSpendCeiling(ledger, tariffs=tariffs, maximum_wait_seconds=0)
        self._ceiling.authorize_policy(ceiling_usd=max_usd, unpriced_attempts=0)
        self._artifacts = artifacts
        self._admission = HostProviderAdmission.for_host()
        self._client = None
        if transport is None:
            self._client = httpx.Client(
                follow_redirects=False,
                trust_env=False,
                verify=provider_ssl_context(),
                event_hooks={"response": [self._verify_pin]},
            )
            transport = HttpxJsonTransport(
                self._client,
                trusted_admission_origin=gateway_admission_origin(self._settings.base_url),
            )
        self._transport = _VerifiedResponses(transport)
        self._closed = False

    @property
    def fingerprint(self) -> str:
        """Return the configured gateway model and pricing identity."""
        return self._settings.fingerprint

    def __enter__(self) -> Self:
        """Return this operation's gateway session."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Release resources regardless of whether a provider call failed."""
        self.close()

    def close(self) -> None:
        """Close the owned HTTP client, retaining all spend history."""
        self._closed = True
        if self._client is not None:
            self._client.close()

    def summary(self) -> SpendSummary:
        """Return durable cumulative spend and unknown reservations."""
        return self._ceiling.summary()

    @property
    def last_charge_usd(self) -> float | None:
        """Return the charge for this thread's latest completed gateway request."""
        return getattr(self._last_charge, "value", None)

    def _verify_pin(self, response: httpx.Response) -> None:
        """Refuse missing or mismatched gateway routing receipts before accepting results."""
        if response.status_code != 200:
            return
        alias = json.loads(response.request.content)["model"]
        if (
            response.headers.get("x-gateway-alias") != alias
            or response.headers.get("x-gateway-alias-revision")
            != self._settings.models[alias].identity
        ):
            raise GatewayOutcomeUnknown(
                "Gateway alias revision differs. Confirm its identity and reconcile spend "
                "before retrying."
            )

    def _post(
        self, alias: str, path: str, body: JsonObject, *, question_count: int = 1
    ) -> JsonObject:
        """Retry only certified non-dispatches within one deadline and one retry budget."""
        if self._closed:
            raise GatewayCallError("Gateway session closed. Start an authorized session.")
        deadline = datetime.now(UTC) + timedelta(seconds=self._settings.timeout_seconds)
        policy = RetryPolicy()
        for attempt in range(policy.maximum_attempts):
            self._last_charge.value = None
            self._wait_for_admission(alias, deadline)
            response = self._attempt(alias, path, body, question_count, deadline)
            if not response.known_unbilled:
                return response.body
            refusal = ProviderTransportError(
                "Certified admission refusal",
                status_code=429,
                known_unbilled=True,
                retry_after_seconds=response.retry_after_seconds,
            )
            delay = retry_delay_seconds(
                refusal,
                delay=min(policy.initial_delay_seconds * 2**attempt, policy.maximum_delay_seconds),
                policy=policy,
                random_sample=random.random,
                server_wait_ceiling_seconds=(deadline - datetime.now(UTC)).total_seconds(),
            )
            with self._cooldown_lock:
                until = time.monotonic() + (
                    delay if delay is not None else response.retry_after_seconds or 0
                )
                self._not_before[alias] = max(self._not_before.get(alias, 0), until)
            if delay is None:
                break
        raise GatewayAdmissionRefused("Gateway rate limit (HTTP 429). Resume the operation later.")

    def _wait_for_admission(self, alias: str, deadline: datetime) -> None:
        """Share the latest server minimum across calls without holding a provider slot."""
        while True:
            with self._cooldown_lock:
                wait = self._not_before.get(alias, 0) - time.monotonic()
            if max(0.0, wait) >= (deadline - datetime.now(UTC)).total_seconds():
                raise GatewayAdmissionRefused(
                    "Gateway rate limit (HTTP 429). Resume the operation later."
                )
            if wait <= 0:
                return
            time.sleep(wait)

    def _attempt(
        self, alias: str, path: str, body: JsonObject, question_count: int, deadline: datetime
    ) -> JsonHttpResponse:
        """Re-enter both admission and the spend ledger for every physical attempt."""
        call = AdmittedJsonTransport(
            self._transport,
            ledger=self._ledger,
            artifacts=self._artifacts,
            code_revision=self.fingerprint,
            deadline=deadline,
            spend_ceiling=self._ceiling,
            admission=self._admission,
            recorded_gateway_input=path != "embeddings",
        ).priced_as(_tariff_id(alias, question_count))
        try:
            response = call.post(
                f"{self._settings.base_url}/{path}",
                headers={"Authorization": f"Bearer {self._key}"},
                payload=body,
                timeout_seconds=self._settings.timeout_seconds,
            )
        except GatewayOutcomeUnknown as exc:
            exc.attempt_id = call.last_attempt_id
            raise
        except DispatchDeadlineExpired:
            raise GatewayAdmissionRefused(
                "Gateway deadline expired before dispatch. Resume later."
            ) from None
        except ProviderAdmissionRefused:
            raise GatewayAdmissionRefused(
                "Local provider capacity unavailable. Resume later."
            ) from None
        except RejectedProviderResponse as exc:
            if call.settled_usd is None:
                raise GatewayOutcomeUnknown(
                    "Rejected response. Reconcile gateway usage first."
                ) from None
            self._last_charge.value = call.settled_usd
            raise GatewayResponseRejected(str(exc)) from None
        except RequestAdmissionRefused as exc:
            raise GatewayCallError(f"Gateway request stopped before dispatch. {exc}") from None
        except TimeoutError:
            timed_out = GatewayOutcomeUnknown(
                "Gateway request timed out. Reconcile usage before retrying.", timed_out=True
            )
            timed_out.attempt_id = call.last_attempt_id
            raise timed_out from None
        except (
            ProviderTransportError,
            ArtifactStoreError,
            OSError,
            sqlite3.Error,
        ) as exc:
            unknown = GatewayOutcomeUnknown(
                "Gateway call outcome unknown. Check the gateway and reconcile "
                "the operation before retrying."
            )
            unknown.attempt_id = call.last_attempt_id
            unknown.failure_kind = (
                "transport" if isinstance(exc, ProviderTransportError) else "storage"
            )
            raise unknown from None
        self._last_charge.value = call.settled_usd
        if response.status_code != 200 and not response.known_unbilled:
            raise GatewayCallError(
                f"Gateway refused the request (HTTP {response.status_code}). "
                "Check the key, model grant and request."
            )
        return response

    def embed(self, alias: str, texts: tuple[str, ...]) -> tuple[Embedding, ...]:
        """Return ordered unit vectors through the same verified, metered gateway."""
        self._settings.require(alias, "embedding")
        if not texts or any(not text.strip() for text in texts):
            raise GatewayCallError("Supply at least one nonempty embedding input.")
        body = self._post(alias, "embeddings", openai_embedding_request(alias, texts))
        try:
            return openai_embedding_response(body, expected_count=len(texts))
        except (ValueError, OpenAICompatibleResponseError) as exc:
            raise GatewayCallError(
                "Invalid embedding response. Verify the embedding alias."
            ) from exc

    def complete_chat(self, alias: str, request: JsonObject) -> JsonObject:
        """Send one bounded non-streaming actor or simulator turn to a pinned chat alias.

        Args:
            alias: Approved chat deployment.
            request: Conversation, tools and sampling settings from the trial.

        Returns:
            The authenticated gateway response including usage and tool calls.

        Raises:
            ValueError: The payload exceeds the approved scope or dispatch fails.
        """
        model = self._settings.require(alias, "chat")
        if (
            request.get("model") != alias
            or request.get("stream")
            or request.get("n", 1) != 1
            or not isinstance(request.get("messages"), list)
        ):
            raise GatewayCallError("Use one non-streaming chat completion on the approved model.")
        limit = request.get(
            "max_completion_tokens", request.get("max_tokens", model.max_output_tokens)
        )
        if type(limit) is not int or not 0 < limit <= model.max_output_tokens:
            raise GatewayCallError("Choose an output limit within the approved model capacity.")
        allowed = {
            "messages",
            "tools",
            "tool_choice",
            "response_format",
            "temperature",
            "seed",
            "reasoning_effort",
            "top_p",
            "stop",
            "parallel_tool_calls",
        }
        body: JsonObject = {key: value for key, value in request.items() if key in allowed}
        body.update({"model": alias, "max_completion_tokens": limit})
        return self._post(alias, "chat/completions", body)

    def chat(
        self,
        alias: str,
        instructions: str,
        payload: JsonObject,
        *,
        max_tokens: int | None = None,
        seed: int | None = None,
        reasoning_effort: str | None = None,
        response_format: JsonObject | None = None,
    ) -> str:
        """Request a JSON message with optional reasoning and a structured response format."""
        model = self._settings.require(alias, "chat")
        limit = model.max_output_tokens if max_tokens is None else max_tokens
        if not 0 < limit <= model.max_output_tokens:
            raise GatewayCallError("Choose a chat output limit within the model's capabilities.")
        body: JsonObject = {
            "model": alias,
            "messages": [
                {"role": "system", "content": instructions},
                {"role": "user", "content": canonical_json_bytes(payload).decode()},
            ],
            "max_completion_tokens": limit,
            "response_format": response_format
            if response_format is not None
            else {"type": "json_object"},
        }
        if seed is not None:
            body["seed"] = seed
            # Fixed-temperature replay and reasoning-enabled generation have
            # different needs. Let a thinking deployment use its sampling defaults.
            if reasoning_effort in (None, "none"):
                body["temperature"] = 0
        if reasoning_effort is not None:
            body["reasoning_effort"] = reasoning_effort
        response = self._post(alias, "chat/completions", body)
        choices = response.get("choices")
        if (
            isinstance(choices, list)
            and len(choices) == 1
            and isinstance(choice := choices[0], dict)
        ):
            message = choice.get("message")
            if choice.get("finish_reason") == "length":
                usage = response.get("usage")
                details = (
                    usage.get("completion_tokens_details") if isinstance(usage, dict) else None
                )
                raise GatewayCompletionLimit(
                    reasoning_only=isinstance(details, dict)
                    and isinstance(usage, dict)
                    and usage.get("completion_tokens") == limit
                    and details.get("reasoning_tokens") == limit
                    and isinstance(message, dict)
                    and not message.get("content")
                )
            if choice.get("finish_reason") == "stop" and isinstance(message, dict):
                content = message.get("content")
                if isinstance(content, str):
                    return content
        raise GatewayInvalidCompletion(
            "Gateway chat returned no completed message. Check the alias and output limit."
        )

    def decide(self, alias: str, state: JsonValue, questions: dict[str, str]) -> dict[str, float]:
        """Answer a batch of propositions, repairing a malformed response at most once."""
        self._settings.require(alias, "decision")
        request = DecisionRequest(
            state=state,
            questions={key: NoulQuestion(instructions=text) for key, text in questions.items()},
        )
        for attempt in (1, 2):
            response = self._post(
                alias, "systemone", request.provider_body(alias), question_count=len(questions)
            )
            try:
                return _probabilities(response, questions)
            except GatewayCallError:
                if attempt == 2:
                    raise
        raise AssertionError("no decision attempts")


def _tariff_id(alias: str, count: int) -> str:
    """Name the reservation multiplier without changing the wire alias."""
    return alias if count == 1 else f"{alias}:{count}"
