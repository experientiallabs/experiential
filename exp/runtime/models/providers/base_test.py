"""Tests for the shared HTTP provider template that every concrete client inherits.

The per-provider suites already cover their own wire shapes, so these tests pin only what the
base owns: constructor validation, the authenticated header set including the per-class
`default_headers` merge, and the URL/timing plumbing of the `complete` template.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from typing import ClassVar

import pytest

from exp.common.core.artifacts import JsonObject
from exp.common.models import (
    AssistantAction,
    BillingSource,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ModelSnapshot,
    ReasoningEffort,
)
from exp.runtime.models.providers.attempt_timeouts import (
    completion_deadline_seconds,
    request_timeout_seconds,
)
from exp.runtime.models.providers.base import (
    DEFAULT_RETRY_POLICY,
    DEFAULT_TIMEOUT_SECONDS,
    MAXIMUM_COMPLETION_TIMEOUT_SECONDS,
    GatewayWireProfile,
    ProviderHttpClient,
    completion_timeout_seconds,
)
from exp.runtime.models.providers.errors import ProviderPricingUnavailableError
from exp.runtime.models.providers.transport import (
    JsonHttpResponse,
    JsonHttpTransport,
    RetryPolicy,
    ScriptedJsonTransport,
)


class _TimeoutRecordingTransport(ScriptedJsonTransport):
    """Scripted transport that also records the timeout given to every POST."""

    def __init__(self, responses: list[JsonHttpResponse]) -> None:
        """Store the scripted answers and start an empty timeout log.

        Args:
            responses: Responses to return, consumed in order.
        """
        super().__init__(responses)
        self.timeouts: list[float] = []

    def post(
        self,
        url: str,
        *,
        headers: Mapping[str, str],
        payload: JsonObject,
        timeout_seconds: float,
    ) -> JsonHttpResponse:
        """Record the per-attempt timeout, then delegate to the scripted answer.

        Args:
            url: Absolute provider endpoint URL.
            headers: Request headers sent by the caller.
            payload: JSON request object sent by the caller.
            timeout_seconds: Bounded per-attempt timeout given by the client.

        Returns:
            The next scripted response.
        """
        self.timeouts.append(timeout_seconds)
        return super().post(url, headers=headers, payload=payload, timeout_seconds=timeout_seconds)


def _ok_transport() -> ScriptedJsonTransport:
    """Build a transport scripted with the single success body these tests expect."""
    return ScriptedJsonTransport([JsonHttpResponse(status_code=200, body={"answer": "ok"})])


class _EchoClient(ProviderHttpClient):
    """Minimal concrete client that exposes exactly what the base template supplies."""

    # This timing/economics fixture models a protocol with a defined deduplication header.
    supports_idempotency_key: ClassVar[bool] = True
    default_headers: ClassVar[Mapping[str, str]] = {"X-Fixture": "echo"}

    def _completion_path(self) -> str:
        """Return the fixture completion route."""
        return "echo/completions"

    def _build_request(self, request: ModelRequest) -> JsonObject:
        """Serialize just enough of the request to assert it reached the wire."""
        return {"first_content": request.messages[0].content}

    def _parse_response(self, payload: JsonObject, *, latency_seconds: float) -> ModelResponse:
        """Surface the payload and observed latency the template measured."""
        return ModelResponse.completed(
            output=AssistantAction(content=str(payload["answer"])),
            configured_model=self._model,
            served_model_id=None,
            usage=None,
            latency_seconds=latency_seconds,
        )


def _snapshot() -> ModelSnapshot:
    """Build an immutable identity fixture for the echo client."""
    return ModelSnapshot(
        billing_source=BillingSource.CUSTOMER_MANAGED,
        provider="echo",
        model_id="echo-1",
        revision="fixture-revision",
        capabilities_sha256="a" * 64,
        connection_sha256="a" * 64,
    )


def _client(
    transport: JsonHttpTransport,
    *,
    base_url: str = "https://echo.test/v1/",
    reasoning_effort: ReasoningEffort | None = None,
) -> _EchoClient:
    """Build the client under test against a deterministic transport."""
    return _EchoClient(
        model=_snapshot(),
        api_key="secret-key",
        base_url=base_url,
        transport=transport,
        reasoning_effort=reasoning_effort,
    )


def test_completed_pricing_error_never_retries_the_http_request() -> None:
    """Only a fresh uncapped rollout may retry; the completed HTTP operation runs once.

    Raises:
        AssertionError: A completed pricing failure causes more than one HTTP request.
    """

    class UnpriceableClient(_EchoClient):
        """Reject a completed provider response with the typed pricing error."""

        def _parse_response(self, payload: JsonObject, *, latency_seconds: float) -> ModelResponse:
            """Model a pricing failure after the provider has completed the HTTP request.

            Args:
                payload: Completed HTTP response body intentionally rejected by this fixture.
                latency_seconds: Observed request duration supplied by the provider client.

            Raises:
                ProviderPricingUnavailableError: Every completed response has unknown metering.
            """
            raise ProviderPricingUnavailableError("saved response has unknown metering")

    transport = _ok_transport()
    client = UnpriceableClient(
        model=_snapshot(), api_key="fixture", base_url="https://echo.test", transport=transport
    )
    with pytest.raises(ProviderPricingUnavailableError):
        client.complete(ModelRequest(messages=(ModelMessage(role="user", content="hello"),)))
    assert len(transport.requests) == 1


def test_rejects_an_empty_api_key_naming_the_concrete_client() -> None:
    """Failing fast on a blank credential must name the client the operator configured."""
    with pytest.raises(ValueError, match="_EchoClient requires a non-empty API key"):
        _EchoClient(model=_snapshot(), api_key="", base_url="https://echo.test")


def test_rejects_a_nonpositive_timeout() -> None:
    """A zero timeout would turn every request into an immediate transport failure."""
    with pytest.raises(ValueError, match="timeout_seconds must be positive"):
        _EchoClient(
            model=_snapshot(),
            api_key="secret-key",
            base_url="https://echo.test",
            timeout_seconds=0,
        )


def test_gateway_wire_profile_rejects_malformed_generation_contracts() -> None:
    """Operator metadata cannot create an incoherent admission contract."""
    constructors = (
        lambda: GatewayWireProfile(
            dialect="openai_compatible",
            url="https://provider.test/v1/chat/completions",
            minimum_temperature=1.0,
            maximum_temperature=0.5,
        ),
        lambda: GatewayWireProfile(
            dialect="openai_compatible",
            url="https://provider.test/v1/chat/completions",
            minimum_top_p=0.8,
            maximum_top_p=0.2,
        ),
        lambda: GatewayWireProfile(
            dialect="openai_compatible",
            url="https://provider.test/v1/chat/completions",
            minimum_top_k=10,
            maximum_top_k=5,
        ),
        lambda: GatewayWireProfile(
            dialect="openai_compatible",
            url="https://provider.test/v1/chat/completions",
            maximum_temperature=float("nan"),
        ),
        lambda: GatewayWireProfile(
            dialect="openai_compatible",
            url="https://provider.test/v1/chat/completions",
            minimum_temperature=-0.1,
        ),
        lambda: GatewayWireProfile(
            dialect="openai_compatible",
            url="https://provider.test/v1/chat/completions",
            maximum_top_p=1.1,
        ),
        lambda: GatewayWireProfile(
            dialect="openai_compatible",
            url="https://provider.test/v1/chat/completions",
            maximum_output_tokens=0,
        ),
        lambda: GatewayWireProfile(
            dialect="openai_compatible",
            url="https://provider.test/v1/chat/completions",
            minimum_temperature=True,
        ),
        lambda: GatewayWireProfile(
            dialect="openai_compatible",
            url="https://provider.test/v1/chat/completions",
            maximum_output_tokens=True,
        ),
        lambda: GatewayWireProfile(
            dialect="not_implemented",
            url="https://provider.test/v1/chat/completions",
        ),
        lambda: GatewayWireProfile(
            dialect="openai_compatible",
            url="https://provider.test/v1/chat/completions",
            reasoning_effort="high",
        ),
        lambda: GatewayWireProfile(
            dialect="openai_compatible",
            url="https://provider.test/v1/chat/completions",
            sampling_requires_reasoning_none=True,
        ),
        lambda: GatewayWireProfile(
            dialect="openai_compatible",
            url="https://provider.test/v1/chat/completions",
            supports_reasoning=True,
            reasoning_wire_format="reasoning",
            supported_reasoning_efforts=("high", "low"),
        ),
        lambda: GatewayWireProfile(
            dialect="openai_compatible",
            url="https://provider.test/v1/chat/completions",
            supports_reasoning=True,
            reasoning_wire_format="reasoning",
            supported_reasoning_efforts=("high",),
            reasoning_effort="medium",
        ),
        lambda: GatewayWireProfile(
            dialect="openai_compatible",
            url="https://provider.test/v1/chat/completions",
            supports_reasoning=True,
            reasoning_wire_format="reasoning",
            supported_reasoning_efforts=("high",),
            reasoning_effort_required=True,
        ),
    )
    for constructor in constructors:
        with pytest.raises(ValueError):
            constructor()


def test_gateway_wire_profile_accepts_an_exact_required_reasoning_contract() -> None:
    """A required provider default must be one member of its exact allowed set."""
    profile = GatewayWireProfile(
        dialect="openai_compatible",
        url="https://provider.test/v1/chat/completions",
        supports_reasoning=True,
        reasoning_wire_format="reasoning",
        reasoning_effort="max",
        supported_reasoning_efforts=("low", "high", "max"),
        reasoning_effort_required=True,
    )

    assert profile.reasoning_effort == "max"


def test_complete_posts_bearer_headers_and_class_defaults_to_the_completion_route() -> None:
    """The template owns the URL join, the auth headers, and the `default_headers` merge."""
    transport = _ok_transport()
    client = _client(transport)

    response = client.complete(ModelRequest(messages=(ModelMessage(role="user", content="hi"),)))

    (url, headers, payload) = transport.requests[0]
    assert url == "https://echo.test/v1/echo/completions"  # trailing slash stripped, path joined
    assert headers["Authorization"] == "Bearer secret-key"
    assert headers["Content-Type"] == "application/json"
    assert headers["X-Fixture"] == "echo"
    assert payload == {"first_content": "hi"}
    assert response.output.content == "ok"


def test_complete_reports_an_observed_nonnegative_latency() -> None:
    """`_parse_response` must receive the latency the template measured around the post."""
    client = _client(_ok_transport())

    response = client.complete(ModelRequest(messages=(ModelMessage(role="user", content="hi"),)))

    latency = response.economics.latency_seconds
    assert latency is not None
    assert latency.provenance == "observed"
    assert latency.value >= 0.0


def test_completion_timeout_keeps_the_configured_floor_for_small_or_absent_budgets() -> None:
    """Requests without a large output budget keep the configured per-attempt timeout."""
    assert completion_timeout_seconds(DEFAULT_TIMEOUT_SECONDS, None) == DEFAULT_TIMEOUT_SECONDS
    assert completion_timeout_seconds(DEFAULT_TIMEOUT_SECONDS, 1000) == DEFAULT_TIMEOUT_SECONDS


def test_completion_timeout_scales_with_the_requested_output_budget() -> None:
    """An 8000-token request gets a proportionally longer bounded attempt timeout."""
    assert completion_timeout_seconds(DEFAULT_TIMEOUT_SECONDS, 8_000) == pytest.approx(400.0)


def test_completion_timeout_caps_the_scaled_value_at_the_module_ceiling() -> None:
    """No output budget can push the derived attempt timeout past the finite ceiling."""
    derived = completion_timeout_seconds(DEFAULT_TIMEOUT_SECONDS, 10_000_000)
    assert derived == MAXIMUM_COMPLETION_TIMEOUT_SECONDS


def test_completion_timeout_never_reduces_an_explicitly_configured_timeout() -> None:
    """An operator floor above the scaled value and the ceiling is respected exactly."""
    assert completion_timeout_seconds(900.0, 16_000) == 900.0
    assert completion_timeout_seconds(120.0, 1000) == 120.0


def test_complete_passes_the_derived_timeout_to_the_transport() -> None:
    """The completion template posts each attempt under the request-derived timeout."""
    transport = _TimeoutRecordingTransport(
        [
            JsonHttpResponse(status_code=200, body={"answer": "ok"}),
            JsonHttpResponse(status_code=200, body={"answer": "ok"}),
        ]
    )
    client = _client(transport)
    message = ModelMessage(role="user", content="hi")

    client.complete(ModelRequest(messages=(message,), maximum_output_tokens=8_000))
    client.complete(ModelRequest(messages=(message,)))

    # The tiny request adds well under a second of input allowance to the output-scaled 400 s,
    # and scheduling jitter may land the observed value slightly below the derivation. The
    # contract under test is WHICH timeout reached the transport, so a second of slack on each
    # side still distinguishes 400 s from the configured 60 s unambiguously.
    assert len(transport.timeouts) == 2
    for observed, derived in zip(transport.timeouts, (400.0, DEFAULT_TIMEOUT_SECONDS), strict=True):
        assert derived - 1.0 < observed <= derived + 1.0


def test_complete_scales_the_attempt_timeout_with_the_request_size() -> None:
    """A large prompt lengthens the attempt even when its output budget alone would not."""
    transport = _TimeoutRecordingTransport(
        [JsonHttpResponse(status_code=200, body={"answer": "ok"})]
    )
    client = _client(transport)
    prompt = "x" * 300_000

    client.complete(
        ModelRequest(
            messages=(ModelMessage(role="user", content=prompt),), maximum_output_tokens=2_048
        )
    )

    # 2,048 output tokens alone allow 102.4 s; 300 KB of input adds about 100 s more.
    assert len(transport.timeouts) == 1
    assert 200.0 < transport.timeouts[0] <= 205.0


def test_a_catalog_pinned_reasoning_effort_lengthens_the_attempt() -> None:
    """A client that pins an effort on the wire gets that effort's allowance on every attempt."""
    transport = _TimeoutRecordingTransport(
        [JsonHttpResponse(status_code=200, body={"answer": "ok"})]
    )
    client = _client(transport, reasoning_effort="high")
    request = ModelRequest(
        messages=(ModelMessage(role="user", content="hi"),), maximum_output_tokens=2_048
    )

    client.complete(request)

    # 102.4 s for 2,048 output tokens plus the registered 120 s for high effort.
    assert len(transport.timeouts) == 1
    assert 221.0 < transport.timeouts[0] <= 223.0
    # The request deadline gives each allowed attempt that same whole allowance.
    attempt = request_timeout_seconds(
        DEFAULT_TIMEOUT_SECONDS, request, default_reasoning_effort="high"
    )
    assert client._completion_deadline_seconds(request) == completion_deadline_seconds(
        attempt, DEFAULT_RETRY_POLICY
    )


def test_a_retry_after_a_slow_failed_attempt_gets_its_whole_attempt_timeout() -> None:
    """A retry is never starved by the time its predecessor spent under one shared allowance.

    The SpreadsheetBench wide pilot lost most actor retries this way: the request deadline equaled
    one attempt's timeout, so a retry after a slow empty or throttled first attempt received only
    the remainder and timed out as an unknown outcome.
    """

    class SlowFirstAttempt(_TimeoutRecordingTransport):
        """Spend most of the first attempt's allowance before answering HTTP 503."""

        def post(
            self,
            url: str,
            *,
            headers: Mapping[str, str],
            payload: JsonObject,
            timeout_seconds: float,
        ) -> JsonHttpResponse:
            """Delay only the first attempt, then answer from the script."""
            if not self.timeouts:
                time.sleep(0.4)
            return super().post(
                url, headers=headers, payload=payload, timeout_seconds=timeout_seconds
            )

    transport = SlowFirstAttempt(
        [
            JsonHttpResponse(status_code=503, body={}),
            JsonHttpResponse(status_code=200, body={"answer": "ok"}),
        ]
    )
    client = _EchoClient(
        model=_snapshot(),
        api_key="secret-key",
        base_url="https://echo.test",
        transport=transport,
        retry_policy=RetryPolicy(initial_delay_seconds=0.0, maximum_delay_seconds=0.0),
        timeout_seconds=0.5,
    )

    response = client.complete(ModelRequest(messages=(ModelMessage(role="user", content="hi"),)))

    assert response.economics.provider_attempts == 2
    # Under a single shared 0.5 s allowance the retry would have had about 0.1 s left.
    assert transport.timeouts[1] > 0.45


def test_forwards_tier_requires_a_card_and_a_tier_capable_dialect() -> None:
    """Require both a price card and a supported wire for tier forwarding.

    `forwards_tier` is the single FORWARD == BILL gate: per-tier card AND a
    tier-capable wire dialect, with BYOK forwarding any tier.
    """
    # Host lane carded for flex on a tier-capable dialect: flex forwards,
    # priority (no card) and auto/None do not.
    flex_host = GatewayWireProfile(
        dialect="openai_compatible",
        url="https://house.test",
        service_tier_pricing_enabled=True,
        service_tier_cards=frozenset({"flex"}),
    )
    assert flex_host.forwards_tier("flex") is True
    assert flex_host.forwards_tier("priority") is False
    assert flex_host.forwards_tier("auto") is False
    assert flex_host.forwards_tier(None) is False

    # The SAME flex card on a non-tier dialect never forwards (the wire would
    # strip or decline the tier) -> reprice must not fire either.
    flex_on_anthropic = GatewayWireProfile(
        dialect="anthropic_messages",
        url="https://anthropic.test",
        service_tier_pricing_enabled=True,
        service_tier_cards=frozenset({"flex"}),
    )
    assert flex_on_anthropic.forwards_tier("flex") is False

    # BYOK forwards any tier on a tier-capable dialect without a platform card,
    # but still not on a non-tier dialect.
    byok = GatewayWireProfile(
        dialect="openai_responses", url="https://byok.test", billing_customer_managed=True
    )
    assert byok.forwards_tier("flex") is True
    assert byok.forwards_tier("priority") is True
    byok_anthropic = GatewayWireProfile(
        dialect="anthropic_messages", url="https://byok.test", billing_customer_managed=True
    )
    assert byok_anthropic.forwards_tier("flex") is False


@pytest.mark.parametrize("failures", [0, 1, 2])
def test_success_reports_actual_provider_attempts(failures: int) -> None:
    """Economics expose how many attempts actually happened, not the configured retry ceiling."""
    transport = ScriptedJsonTransport(
        [
            *[JsonHttpResponse(status_code=503, body={}) for _ in range(failures)],
            JsonHttpResponse(status_code=200, body={"answer": "ok"}),
        ]
    )
    response = _client(transport).complete(
        ModelRequest(
            messages=(ModelMessage(role="user", content="hello"),),
            maximum_output_tokens=100,
        )
    )
    assert response.economics.provider_attempts == failures + 1
    assert len(transport.requests) == failures + 1
