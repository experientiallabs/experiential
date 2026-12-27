"""Real prepared projects and controlled gateway replies for analysis integration tests."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import pytest

from exp.build.analyze.contracts import AnalyzeInput
from exp.build.analyze.service import execute_analyze, plan_analyze
from exp.build.analyze.tagging.contracts import Question, QuestionBank, TaggingConfig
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
    """Return a pair of priced, pinned test aliases."""
    return GatewaySettings(
        key_env=KEY_ENV,
        models={
            "clef": GatewayModel(
                identity="decision-rev",
                kind="decision",
                context_tokens=65536,
                max_output_tokens=32,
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
    """Specify one capability question at each input level and one actor error."""
    questions = (
        Question(
            id="account", purpose="environment", level="conversation", text="Is there an account?"
        ),
        Question(
            id="refund", purpose="environment", level="request", text="Can payments be refunded?"
        ),
        Question(
            id="wrong",
            purpose="error",
            level="request",
            text="Did the actor change the wrong order?",
        ),
    )
    return AnalyzeInput(
        gateway=settings(),
        tagging=TaggingConfig(
            mode="fixed", bank=QuestionBank(bank_id="support", version=1, questions=questions)
        ),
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


def chat_response(data: JsonObject) -> JsonObject:
    """Supply well-formed answers to a family review or question authoring call."""
    task = data.get("operation")
    if task in ("draft", "combine"):
        return {"description": "Handle order records", "tools": ["lookup"], "state": ["purchases"]}
    if task == "review":
        units = data["requests"]
        assert isinstance(units, list)
        return {
            "verdicts": [
                {"request_id": unit["request_id"], "verdict": "accept", "reason": "Order records."}
                for unit in units
                if isinstance(unit, dict)
            ]
        }
    if task == "reconcile":
        return {"changes": []}
    if "candidates" in data:
        return {"groups": []}
    if data.get("purpose") == "environment":
        return {"questions": [{"text": "Can the agent issue refunds?", "level": "request"}]}
    if data.get("purpose") == "error":
        text = (
            "Did the actor duplicate a refund?"
            if data.get("family_id")
            else "Did the actor skip a check?"
        )
        return {
            "questions": [
                {
                    "text": text,
                    "level": "request",
                    "severity": 0.8,
                    "plausibility": 0.6,
                    "training_value": 0.7,
                }
            ]
        }
    raise AssertionError("unrecognized fixture operation")


class FixtureGateway(ScriptedJsonTransport):
    """Answer the native decisions and chat request shapes without a network call."""

    def __init__(self) -> None:
        """Record each requested role in dispatch order."""
        super().__init__()
        self.history: list[str] = []

    def post(
        self, url: str, *, headers: Mapping[str, str], payload: JsonObject, timeout_seconds: float
    ) -> JsonHttpResponse:
        """Return a response shaped by the exact incoming question or request IDs."""
        if url.endswith("/systemone"):
            questions = payload["questions"]
            assert isinstance(questions, dict)
            keys = tuple(questions)
            self.history.append("decide")
            value = 0.94 if "refund" in str(payload["state"]).lower() else 0.04
            body: JsonObject = {
                "model": payload["model"],
                "answers": {key: {"type": "noul", "noul": value} for key in keys},
                "usage": {"input_tokens": 120, "output_tokens": 2},
            }
        else:
            messages = payload["messages"]
            assert isinstance(messages, list) and isinstance(messages[-1], dict)
            content = messages[-1]["content"]
            assert isinstance(content, str)
            data = json.loads(content)
            reply = chat_response(data)
            self.history.append(data.get("operation", data.get("purpose", "dedup")))
            body = {
                "model": payload["model"],
                "choices": [{"message": {"content": json.dumps(reply)}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 48},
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
