"""A lost completed keyed result remains unknown; another sampled answer is not recovery."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest

from exp.common.core.artifacts import JsonObject, sha256_json
from exp.common.models import ModelCapabilities
from exp.common.models.unknown_outcome import DispatchOutcomeUnknown
from exp.common.project import ProjectConfig, ProjectStore
from exp.common.project.request_budget import RequestBudgetStore
from exp.runtime.models.budget import RequestBudget
from exp.runtime.models.dispatch_ledger import DispatchLedger
from exp.runtime.models.providers.admitted_transport import AdmittedJsonTransport
from exp.runtime.models.providers.openai_compatible import OpenAICompatibleClient
from exp.runtime.models.providers.openai_compatible_test import _snapshot
from exp.runtime.models.structured_completion import CompletionPlan, StructuredCompletion
from exp.runtime.transport.contracts import ProviderTransportError
from exp.runtime.transport.httpx_transport import HttpxJsonTransport
from exp.runtime.transport.retry import RetryPolicy


def test_lost_keyed_result_never_rotates_or_buys_available_third_response(tmp_path: Path) -> None:
    """Actual HTTP503→409 must stop on the same key/body and retain an unknown logical receipt."""
    project = ProjectStore(tmp_path, "unknown-replay")
    project.initialize(ProjectConfig(project_id="unknown-replay"))
    requests: list[httpx.Request] = []

    def response(request: httpx.Request) -> httpx.Response:
        """Record each request and return the next scripted replay outcome."""
        requests.append(request)
        bodies = [
            (503, {"error": {"code": "deadline_exceeded"}}),
            (409, {"error": {"code": "idempotency_replay_unavailable"}}),
            (
                200,
                {
                    "choices": [{"finish_reason": "stop", "message": {"content": '{"ok":true}'}}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1},
                },
            ),
        ]
        status, body = bodies[len(requests) - 1]
        return httpx.Response(status, json=body)

    ledger = DispatchLedger(tmp_path / "physical.sqlite", 3, "a" * 64)
    caps = ModelCapabilities(
        supports_structured_output=True, context_window_tokens=10000, maximum_output_tokens=1024
    )
    model = _snapshot().model_copy(update={"capabilities_sha256": caps.identity_sha256()})
    budget = RequestBudget(project, identity="replay-boundary")
    with httpx.Client(transport=httpx.MockTransport(response)) as http:
        admitted = AdmittedJsonTransport(
            HttpxJsonTransport(http),
            ledger=ledger,
            artifacts=project.artifacts,
            code_revision="fixture",
            deadline=datetime.now(UTC) + timedelta(minutes=1),
        )
        client = OpenAICompatibleClient(
            model=model,
            base_url="https://fixture.test/v1",
            api_key="fixture",
            transport=admitted,
            retry_policy=RetryPolicy(maximum_attempts=3, initial_delay_seconds=0),
        )
        complete = StructuredCompletion(
            client=client,
            plan=CompletionPlan(
                model=model,
                capabilities=caps,
                deadline=datetime.now(UTC) + timedelta(minutes=1),
                output_tokens=1024,
                maximum_cost_per_call=1,
                code_revision="fixture",
                json_object_output=True,
            ),
            budget=budget,
            artifacts=project.artifacts,
        )
        body: JsonObject = {"messages": [{"role": "user", "content": "Return a JSON object."}]}
        with pytest.raises(ProviderTransportError) as failure:
            complete(body, "one-logical-request")
        assert failure.value.error_code == "idempotency_replay_unavailable"
        assert len(requests) == ledger.used() == 2
        assert requests[0].content == requests[1].content
        assert requests[0].headers["Idempotency-Key"] == requests[1].headers["Idempotency-Key"]
        key = sha256_json({"scope": "one-logical-request", "role": "structured", "ordinal": 0})
        receipt = RequestBudgetStore(project, "replay-boundary").read(key)
        assert receipt is not None and receipt.state == "unknown" and receipt.response is None
        with pytest.raises(DispatchOutcomeUnknown):
            complete(body, "one-logical-request")
        assert len(requests) == 2
    physical_ids = [
        x
        for x in project.artifacts.list_ids()
        if x.startswith("provider-attempt-") and x.endswith("-intent")
    ]
    saved = [json.loads(project.artifacts.read_bytes(x, "receipt.json")) for x in physical_ids]
    assert len(saved) == 2
    assert len({x["idempotency_key"] for x in saved}) == 1
    assert len({x["request_sha256"] for x in saved}) == 1
    assert len({x["canonical_request"]["artifact_id"] for x in saved}) == 1
    assert all(x["request_body"] == json.loads(requests[0].content) for x in saved)
