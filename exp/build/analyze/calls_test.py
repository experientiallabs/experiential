"""Test reusable pinned model results and single-repair accounting."""

from pathlib import Path

import pytest

from exp.build.analyze.calls import BoundModels, model_pins, progress
from exp.build.analyze.contracts import AnalysisBinding
from exp.build.analyze.families.contracts import Description
from exp.build.analyze.tests.support import KEY_ENV, FixtureGateway, fixed_input, prepared_project
from exp.build.base.parallel import ordered_map
from exp.runtime.models.gateway import GatewaySession
from exp.runtime.transport.contracts import JsonHttpResponse
from exp.runtime.transport.scripted import ScriptedJsonTransport


def test_default_model_pins_separate_chat_from_probability_scoring() -> None:
    """Use one dated chat deployment across authors, deduplication and family review."""
    pins = model_pins(fixed_input())
    chat = "deepseek-v4.1-flash-1214-uncensored"
    assert {role: pin.alias for role, pin in pins.items()} == {
        "discovery.author": chat,
        "discovery.pilot": "clef",
        "errors.author": chat,
        "errors.deduplicate": chat,
        "errors.pilot": "clef",
        "errors.score": "clef",
        "review": chat,
        "tagging.environment": "clef",
    }


def test_same_questions_reused_across_pilot_and_scoring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A matched pilot answer is reusable for a retained column with identical text."""
    monkeypatch.setenv(KEY_ENV, "test")
    options = fixed_input()
    store, upstream = prepared_project(tmp_path)
    binding = AnalysisBinding(
        upstream=upstream,
        producer="test",
        policy=options.policy,
        gateway_sha256=options.gateway.fingerprint,
        models=model_pins(options),
    )
    fixture = FixtureGateway()
    with GatewaySession(
        options.gateway,
        ledger=tmp_path / "ledger",
        max_usd=1,
        artifacts=store.artifacts,
        transport=fixture,
    ) as session:
        models = BoundModels(binding, store=store, operation="test", session=session)
        expected = models.decide("discovery.pilot", {"request": "refund"}, {"q": "Can it refund?"})
        assert (
            models.decide("tagging.environment", {"request": "refund"}, {"q": "Can it refund?"})
            == expected
        )
        assert fixture.history == ["decide"]
        assert progress(store, "test") == ({"discovery.pilot": 1}, {"tagging.environment": 1})
        models.decide("tagging.environment", {"request": "refund"}, {"q": "Can it ship?"})
        assert fixture.history == ["decide", "decide"]


def test_invalid_chat_is_repaired_once_then_replayed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Invalid structured data is never cached as a successful review."""
    monkeypatch.setenv(KEY_ENV, "test")
    options = fixed_input()
    store, upstream = prepared_project(tmp_path)
    binding = AnalysisBinding(
        upstream=upstream,
        producer="test",
        policy=options.policy,
        gateway_sha256=options.gateway.fingerprint,
        models=model_pins(options),
    )
    replies = ScriptedJsonTransport(
        [
            JsonHttpResponse(
                status_code=200,
                body={
                    "model": options.llm_model,
                    "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 42, "completion_tokens": 13},
                },
            )
            for content in ("{}", '{"description":"Orders","tools":[],"state":["orders"]}')
        ]
    )
    with GatewaySession(
        options.gateway,
        ledger=tmp_path / "ledger",
        max_usd=1,
        artifacts=store.artifacts,
        transport=replies,
    ) as session:
        models = BoundModels(binding, store=store, operation="test", session=session)
        for _ in range(2):
            answer = models.chat("review", "Return JSON", {"operation": "draft"}, Description)
            assert answer.description == "Orders"
        assert len(replies.requests) == 2
        assert all(request.payload["reasoning_effort"] == "none" for request in replies.requests)
        assert session.summary().settled_usd == pytest.approx(2 * (42 + 13 * 2) / 1e6)


def test_parallel_equal_prompts_share_one_paid_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Equal requests synchronize on their cache key and retain one gateway attempt."""
    monkeypatch.setenv(KEY_ENV, "test")
    options = fixed_input()
    store, upstream = prepared_project(tmp_path)
    binding = AnalysisBinding(
        upstream=upstream,
        producer="test",
        policy=options.policy,
        gateway_sha256=options.gateway.fingerprint,
        models=model_pins(options),
    )
    response = JsonHttpResponse(
        status_code=200,
        body={
            "model": options.llm_model,
            "choices": [
                {
                    "message": {
                        "content": '{"description":"Orders","tools":[],"state":["purchases"]}'
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 80, "completion_tokens": 24},
        },
    )
    transport = ScriptedJsonTransport([response])
    with GatewaySession(
        options.gateway,
        ledger=tmp_path / "parallel-ledger",
        max_usd=1,
        artifacts=store.artifacts,
        transport=transport,
    ) as session:
        models = BoundModels(binding, store=store, operation="parallel", session=session)

        def ask(_index: int) -> Description:
            """Ask the exact same question from an independent worker."""
            return models.chat("review", "Return JSON", {"operation": "draft"}, Description)

        assert [item.description for item in ordered_map(range(4), ask)] == ["Orders"] * 4
        assert len(transport.requests) == 1
        assert session.summary().settled_usd > 0
        assert progress(store, "parallel") == ({"review": 1}, {})
