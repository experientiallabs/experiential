"""Automatic-router approved-judge execution tests."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from exp.common.models import (
    BillingSource,
    ModelCapabilities,
    ModelClient,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ModelSnapshot,
    OperationEconomics,
    Usage,
    completion_cost_reservation,
)
from exp.optimize.evaluation.errors import (
    JudgeDispatchExhaustedError,
    JudgeTranscriptAdmissionError,
)
from exp.optimize.evaluation.judging.runtime import ReservedJudgeClient
from exp.runtime.models.providers.errors import ProviderRetryableResponseError
from exp.runtime.models.providers.openai import openai_responses_response
from exp.simulation.engines.text.tokens import Utf8UpperBoundTokenCounter


def _parallel_model() -> ModelSnapshot:
    """Return the exact identity shared by concurrent judge fixtures."""
    return ModelSnapshot(
        billing_source=BillingSource.CUSTOMER_MANAGED,
        provider="openai",
        model_id="judge-model",
        capabilities_sha256="a" * 64,
        connection_sha256="b" * 64,
    )


class _UsageClient:
    """Report distinct input usage so accounting from neighboring judgments is detectable."""

    def complete(self, request: ModelRequest) -> ModelResponse:
        """Return usage encoded in this fixture's sole message."""
        content = request.messages[0].content
        assert isinstance(content, str)
        return _unused_response(_parallel_model()).model_copy(
            update={
                "economics": OperationEconomics(
                    provider_attempts=1,
                    usage=Usage(input_tokens=int(content), output_tokens=1),
                )
            }
        )


def _reserved_client(client: ModelClient, *, maximum_calls: int) -> ReservedJudgeClient:
    """Wrap a fixture in the actual frozen request and global call-count boundaries."""
    model = _parallel_model()
    reservation = completion_cost_reservation(
        model=model,
        input_usd_per_million_tokens=1.0,
        output_usd_per_million_tokens=4.0,
        cached_input_usd_per_million_tokens=0.5,
        cache_write_usd_per_million_tokens=2.0,
        maximum_attempts=1,
        maximum_input_tokens=1_000,
        maximum_output_tokens=500,
    )
    return ReservedJudgeClient(
        client,
        reservation=reservation,
        model=model,
        capabilities=ModelCapabilities(
            supports_completions=True,
            context_window_tokens=2_000,
            maximum_output_tokens=500,
            input_cost_per_million_tokens_usd=1.0,
            output_cost_per_million_tokens_usd=4.0,
            cached_input_cost_per_million_tokens_usd=0.5,
            cache_write_cost_per_million_tokens_usd=2.0,
        ),
        maximum_attempts=1,
        maximum_provider_calls=maximum_calls,
    )


def test_judge_accounting_is_isolated_across_overlapping_scopes() -> None:
    """Every scope sees only its own responses even after all siblings have completed."""
    client = _reserved_client(_UsageClient(), maximum_calls=4)
    barrier = threading.Barrier(4)

    def complete(tokens: int) -> tuple[int, tuple[int, ...]]:
        """Inspect one local ledger only after every concurrent call recorded usage."""
        with client.accounting_scope() as accounting:
            client.complete(
                ModelRequest(
                    messages=(ModelMessage(role="user", content=str(tokens)),),
                    maximum_output_tokens=32,
                )
            )
            barrier.wait(timeout=5)
            return accounting.calls, tuple(
                item.usage.input_tokens for item in accounting.economics if item.usage
            )

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = tuple(pool.map(complete, (100, 200, 300, 400)))
    assert results == ((1, (100,)), (1, (200,)), (1, (300,)), (1, (400,)))
    assert client.calls == 4
    assert len(client.economics) == 4
    with client.accounting_scope() as fresh:
        assert fresh.calls == 0
        assert fresh.economics == []


def test_concurrent_judge_calls_cannot_exceed_one_shared_call_reservation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Concurrent preflight completion cannot multiply the global dispatch allowance."""
    client = _reserved_client(_UsageClient(), maximum_calls=3)
    barrier = threading.Barrier(8)

    def count(request: ModelRequest) -> int:
        """Hold all threads at the preflight/admission boundary simultaneously."""
        barrier.wait(timeout=5)
        return 10

    monkeypatch.setattr(client._counter, "count", count)

    def complete(index: int) -> bool:
        """Attempt one bounded call and identify rejected excess admissions."""
        try:
            client.complete(
                ModelRequest(
                    messages=(ModelMessage(role="user", content="100"),),
                    maximum_output_tokens=32,
                )
            )
            return True
        except ValueError as exc:
            assert "call reservation is exhausted" in str(exc)
            return False

    with ThreadPoolExecutor(max_workers=8) as pool:
        admitted = tuple(pool.map(complete, range(8)))
    assert sum(admitted) == 3
    assert client.calls == 3
    assert len(client.economics) == 3


class _Client:
    """Return one production-shaped provider response."""

    def __init__(self, response: ModelResponse) -> None:
        """Retain the response returned by the reservation boundary.

        Args:
            response: Parsed provider response with usage and no direct cost.
        """
        self.response = response

    def complete(self, request: ModelRequest) -> ModelResponse:
        """Return the retained response.

        Args:
            request: Exact judge request accepted by the wrapper.

        Returns:
            Production-shaped provider response.
        """
        del request
        return self.response


def test_reserved_judge_prices_openai_usage_without_observed_cost() -> None:
    """Reconcile a native OpenAI response under the frozen retry and cache rates.

    The retry allowance charges the observed request input at the highest input rate plus the
    full reserved output budget, not the hard admission ceiling.
    """
    model = ModelSnapshot(
        billing_source=BillingSource.CUSTOMER_MANAGED,
        provider="openai",
        model_id="judge-model",
        capabilities_sha256="a" * 64,
        connection_sha256="b" * 64,
    )
    response = openai_responses_response(
        {
            "id": "resp_judge",
            "object": "response",
            "created_at": 1.0,
            "status": "completed",
            "model": "judge-model",
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
            "output": [
                {
                    "type": "message",
                    "id": "msg_judge",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": '{"score":4}', "annotations": []}],
                }
            ],
            "usage": {
                "input_tokens": 100,
                "output_tokens": 10,
                "total_tokens": 110,
                "input_tokens_details": {"cached_tokens": 25, "cache_write_tokens": 0},
                "output_tokens_details": {"reasoning_tokens": 0},
            },
        },
        configured_model=model,
        latency_seconds=0.1,
    )
    reservation = completion_cost_reservation(
        model=model,
        input_usd_per_million_tokens=1.0,
        output_usd_per_million_tokens=4.0,
        cached_input_usd_per_million_tokens=0.5,
        cache_write_usd_per_million_tokens=2.0,
        maximum_attempts=2,
        maximum_input_tokens=1_000,
        maximum_output_tokens=500,
    )
    client = ReservedJudgeClient(
        _Client(response),
        reservation=reservation,
        model=model,
        capabilities=ModelCapabilities(
            supports_completions=True,
            context_window_tokens=2_000,
            maximum_output_tokens=500,
            input_cost_per_million_tokens_usd=1.0,
            output_cost_per_million_tokens_usd=4.0,
            cached_input_cost_per_million_tokens_usd=0.5,
            cache_write_cost_per_million_tokens_usd=2.0,
        ),
        maximum_attempts=2,
        maximum_provider_calls=1,
    )

    result = client.complete(
        ModelRequest(
            messages=(ModelMessage(role="user", content="Judge this."),),
            maximum_output_tokens=500,
        )
    )

    assert result.economics.cost_usd is not None
    assert result.economics.cost_usd.provenance == "estimated"
    # The explicitly reported zero writes price fresh input at its ordinary rate.
    assert result.economics.cost_usd.value == 0.0023275


def test_reserved_judge_rejects_an_over_ceiling_transcript_without_a_provider_call() -> None:
    """An over-ceiling request raises the typed admission error before any provider dispatch."""
    model = ModelSnapshot(
        billing_source=BillingSource.CUSTOMER_MANAGED,
        provider="openai",
        model_id="judge-model",
        capabilities_sha256="a" * 64,
        connection_sha256="b" * 64,
    )
    reservation = completion_cost_reservation(
        model=model,
        input_usd_per_million_tokens=1.0,
        output_usd_per_million_tokens=4.0,
        cached_input_usd_per_million_tokens=0.5,
        cache_write_usd_per_million_tokens=2.0,
        maximum_attempts=2,
        maximum_input_tokens=1_000,
        maximum_output_tokens=500,
    )
    client = ReservedJudgeClient(
        _Client(_unused_response(model)),
        reservation=reservation,
        model=model,
        capabilities=ModelCapabilities(
            supports_completions=True,
            context_window_tokens=2_000,
            maximum_output_tokens=500,
            input_cost_per_million_tokens_usd=1.0,
            output_cost_per_million_tokens_usd=4.0,
            cached_input_cost_per_million_tokens_usd=0.5,
            cache_write_cost_per_million_tokens_usd=2.0,
        ),
        maximum_attempts=2,
        maximum_provider_calls=1,
    )
    oversized = ModelRequest(
        messages=(ModelMessage(role="user", content="x" * 100_000),),
        maximum_output_tokens=500,
    )

    with pytest.raises(JudgeTranscriptAdmissionError):
        client.complete(oversized)

    assert client.calls == 0


def test_reserved_judge_prices_an_exhausted_empty_output_dispatch_conservatively() -> None:
    """An exhausted empty-output dispatch surfaces its conservative retry-bound spend."""
    model = ModelSnapshot(
        billing_source=BillingSource.CUSTOMER_MANAGED,
        provider="openai",
        model_id="judge-model",
        capabilities_sha256="a" * 64,
        connection_sha256="b" * 64,
    )
    reservation = completion_cost_reservation(
        model=model,
        input_usd_per_million_tokens=1.0,
        output_usd_per_million_tokens=4.0,
        cached_input_usd_per_million_tokens=0.5,
        cache_write_usd_per_million_tokens=2.0,
        maximum_attempts=2,
        maximum_input_tokens=1_000,
        maximum_output_tokens=500,
    )
    client = ReservedJudgeClient(
        _ExhaustedClient(),
        reservation=reservation,
        model=model,
        capabilities=ModelCapabilities(
            supports_completions=True,
            context_window_tokens=2_000,
            maximum_output_tokens=500,
            input_cost_per_million_tokens_usd=1.0,
            output_cost_per_million_tokens_usd=4.0,
            cached_input_cost_per_million_tokens_usd=0.5,
            cache_write_cost_per_million_tokens_usd=2.0,
        ),
        maximum_attempts=2,
        maximum_provider_calls=1,
    )
    request = ModelRequest(
        messages=(ModelMessage(role="user", content="Judge this."),),
        maximum_output_tokens=500,
    )

    with pytest.raises(JudgeDispatchExhaustedError) as excinfo:
        client.complete(request)

    counted_input = Utf8UpperBoundTokenCounter().count(request)
    expected = 2 * (counted_input * 2.0 + 500 * 4.0) / 1_000_000
    assert excinfo.value.conservative_cost_usd == expected
    assert client.calls == 1


class _ExhaustedClient:
    """Raise the retryable empty-output error for every dispatched request."""

    def complete(self, request: ModelRequest) -> ModelResponse:
        """Raise the exhausted empty-output signal.

        Args:
            request: Exact judge request accepted by the wrapper.

        Raises:
            ProviderRetryableResponseError: Always, modeling exhausted bounded retries.
        """
        del request
        raise ProviderRetryableResponseError("OpenAI Responses output has no text or tool call")


def _unused_response(model: ModelSnapshot) -> ModelResponse:
    """Return one minimal parsed response that the admission test never dispatches.

    Args:
        model: Configured judge model identity.

    Returns:
        Production-shaped provider response.
    """
    return openai_responses_response(
        {
            "id": "resp_unused",
            "object": "response",
            "created_at": 1.0,
            "status": "completed",
            "model": "judge-model",
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
            "output": [
                {
                    "type": "message",
                    "id": "msg_unused",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": "unused", "annotations": []}],
                }
            ],
        },
        configured_model=model,
        latency_seconds=0.1,
    )
