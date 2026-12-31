"""Real prepared projects and controlled gateway replies for analysis integration tests."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import pytest

from exp.build.analyze.contracts import AnalyzeInput
from exp.build.analyze.service import execute_analyze, plan_analyze
from exp.build.analyze.state.vocabulary import vocabulary as state_vocabulary
from exp.build.base.contracts import DEFAULT_CHAT_MODEL
from exp.build.prepare.contracts import PrepareInput
from exp.build.prepare.service import execute_prepare, plan_prepare
from exp.common.core.artifacts import ArtifactInput, JsonObject
from exp.common.project import ProjectStore
from exp.runtime.models.gateway import GatewayModel, GatewaySettings
from exp.runtime.transport.contracts import JsonHttpResponse
from exp.runtime.transport.scripted import ScriptedJsonTransport

KEY_ENV = "EXP_ANALYSIS_FIXTURE_KEY"


def settings() -> GatewaySettings:
    """Provide pinned embedding and simulator aliases for staged build tests."""
    return GatewaySettings(
        key_env=KEY_ENV,
        models={
            "text-embedding-3-small": GatewayModel(
                identity="embedding-rev",
                kind="embedding",
                context_tokens=65536,
                max_output_tokens=0,
                input_usd_per_million=1.0,
                output_usd_per_million=0.0,
            ),
            DEFAULT_CHAT_MODEL: GatewayModel(
                identity="chat-rev",
                kind="chat",
                context_tokens=65536,
                max_output_tokens=8192,
                input_usd_per_million=1.0,
                output_usd_per_million=2.0,
            ),
        },
    )


def fixed_input() -> AnalyzeInput:
    """Allow a tiny fixture with one shared history and no tool observations."""
    return AnalyzeInput(
        gateway=settings(),
        min_family_size=1,
        min_observations=0,
        state_enabled=False,
        errors="local",
    )


def tool(name: str = "lookup") -> JsonObject:
    """Declare one public function without requiring recorded calls."""
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": f"Order {name}.",
            "parameters": {"type": "object"},
        },
    }


def prepared_project(path: Path) -> tuple[ProjectStore, ArtifactInput]:
    """Retain an answered request and an unanswered follow-up in a fresh store."""
    store = ProjectStore(path / "root", "demo")
    source = path / "orders.json"
    source.write_text(
        json.dumps(
            {
                "id": "customer",
                "tools": [tool(), tool("refund")],
                "messages": [
                    {"role": "user", "content": "Refund my order."},
                    {"role": "assistant", "content": "Provide the number."},
                    {"role": "user", "content": "Order 42."},
                ],
            }
        )
    )
    inputs = PrepareInput(path=source, source="chat-json")
    return store, execute_prepare(store, inputs, plan_prepare(store, inputs))


class FixtureGateway(ScriptedJsonTransport):
    """Serve tool embeddings and reject any other dispatch."""

    def __init__(self) -> None:
        """Record each requested role in dispatch order."""
        super().__init__()
        self.history: list[str] = []

    def post(
        self, url: str, *, headers: Mapping[str, str], payload: JsonObject, timeout_seconds: float
    ) -> JsonHttpResponse:
        """Produce a vector for the submitted tool definition."""
        assert url.endswith("/embeddings")
        self.history.append("embed")
        vector = [1.0, 0.0] if "lookup" in str(payload["input"]) else [0.0, 1.0]
        body: JsonObject = {
            "model": payload["model"],
            "data": [{"index": 0, "embedding": vector}],
            "usage": {"prompt_tokens": 20, "total_tokens": 20},
        }
        return JsonHttpResponse(status_code=200, body=body)


def analyzed_project(path: Path) -> tuple[ProjectStore, ArtifactInput]:
    """Round-trip through a real preparation, analysis service and spend ledger."""
    store, upstream = prepared_project(path)
    options = fixed_input()
    preview = plan_analyze(store, upstream, options)
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv(KEY_ENV, "fixture")
        result = execute_analyze(store, upstream, options, preview, transport=FixtureGateway())
    return store, result


def state_input() -> AnalyzeInput:
    """Configure a pinned native decision model alongside the embedding alias."""
    inputs = fixed_input()
    inputs.gateway.models["clef"] = GatewayModel(
        identity="pinned-revision",
        kind="decision",
        context_tokens=32000,
        max_output_tokens=2048,
        input_usd_per_million=0.042,
        output_usd_per_million=0,
    )
    return inputs.model_copy(update={"state_enabled": True, "state_depth": 1})


class StateGateway(FixtureGateway):
    """Respond with different probabilities to the two user turns."""

    def post(
        self, url: str, *, headers: Mapping[str, str], payload: JsonObject, timeout_seconds: float
    ) -> JsonHttpResponse:
        """Check all leaf questions are sent together and preserve the original call shape."""
        if not url.endswith("/systemone"):
            return super().post(
                url, headers=headers, payload=payload, timeout_seconds=timeout_seconds
            )
        self.history.append("state")
        packet = payload["state"]
        assert isinstance(packet, dict)
        assert payload["questions"] == {
            key: {"type": "noul", "instructions": text}
            for key, text in state_vocabulary(depth=1).questions.items()
        }
        score = 0.5 if "previous_user_context" in packet else 0.2
        answers: JsonObject = {
            key: {"type": "noul", "noul": score if key == "CONTENT" else float(key == "FIELD")}
            for key in state_vocabulary(depth=1).questions
        }
        return JsonHttpResponse(
            status_code=200,
            body={
                "model": "clef",
                "answers": answers,
                "usage": {"input_tokens": 100, "output_tokens": 2},
            },
        )
