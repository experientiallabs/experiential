"""Exercise inline OpenRouter batches over mock HTTP."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from exp.runtime.gateway.batch.contracts import BatchStatus, BatchSubmitError
from exp.runtime.gateway.batch.openrouter import OpenRouterBatchClient
from exp.runtime.gateway.batch.providers_test import _job


def test_provider_rejection_carries_the_provider_message() -> None:
    """A 400 on submit names the provider's own error.message, bounded."""

    def handler(request: httpx.Request) -> httpx.Response:
        """Serve the scripted provider response for this exchange."""
        return httpx.Response(
            400,
            json={
                "error": {
                    "message": "  openai/gpt-4.1-nano:batch is not a valid\n model ID  ",
                    "code": 400,
                }
            },
        )

    client = OpenRouterBatchClient(transport=httpx.MockTransport(handler))
    with pytest.raises(BatchSubmitError) as raised:
        asyncio.run(client.submit(job=_job("openrouter"), api_key="ork"))
    assert raised.value.code == "provider_error"
    assert raised.value.message == (
        "provider batch create failed with status 400: "
        "openai/gpt-4.1-nano:batch is not a valid model ID"
    )


def test_openrouter_submit_orders_fields_and_uses_one_model() -> None:
    """Serialize the endpoint and model from the first line before the requests."""

    def handler(request: httpx.Request) -> httpx.Response:
        """Serve the scripted provider response for this exchange."""
        raw = request.content.decode("utf-8")
        assert raw.index('"endpoint"') < raw.index('"requests"')
        assert raw.index('"model"') < raw.index('"requests"')
        body = json.loads(raw)
        assert body["model"] == "prov/model:batch"
        assert len(body["requests"]) == 2
        return httpx.Response(202, json={"id": "orb_1", "status": "validating"})

    client = OpenRouterBatchClient(transport=httpx.MockTransport(handler))
    assert asyncio.run(client.submit(job=_job("openrouter"), api_key="ork")) == "orb_1"


def test_openrouter_results_parse_the_inline_array() -> None:
    """Completed batches carry results inline in the batch object."""

    def handler(request: httpx.Request) -> httpx.Response:
        """Serve the scripted provider response for this exchange."""
        return httpx.Response(
            200,
            json={
                "status": "completed",
                "request_counts": {"total": 1, "completed": 1, "failed": 0},
                "results": [
                    {
                        "custom_id": "line-0",
                        "response": {
                            "status_code": 200,
                            "body": {"usage": {"prompt_tokens": 1, "completion_tokens": 2}},
                        },
                        "error": None,
                    }
                ],
            },
        )

    client = OpenRouterBatchClient(transport=httpx.MockTransport(handler))
    snapshot = asyncio.run(client.poll(job=_job("openrouter"), api_key="ork"))
    assert snapshot.status is BatchStatus.COMPLETED and snapshot.results_ready
    results = asyncio.run(client.results(job=_job("openrouter"), api_key="ork"))
    assert results[0].output_tokens == 2


def test_openrouter_cancel_is_refused_as_unsupported() -> None:
    """The provider exposes no cancel endpoint; the client says so."""
    client = OpenRouterBatchClient()
    with pytest.raises(BatchSubmitError, match="cannot be cancelled"):
        asyncio.run(client.cancel(job=_job("openrouter"), api_key="ork"))
