"""Check chronological whole-request judgments with sparse action compression."""

import json

import pytest

from exp.build.analyze.calls import model_pins
from exp.build.analyze.contracts import AnalysisBinding, AnalyzeInput
from exp.build.analyze.errors.context import Packet
from exp.build.analyze.errors.contracts import REQUEST_ROLE, TURN_ROLE
from exp.build.analyze.errors.evidence_test import _corpus, record
from exp.build.analyze.errors.pipeline import ActorChecks
from exp.build.analyze.errors.vocabulary import vocabulary
from exp.build.analyze.inventory import Corpus
from exp.build.analyze.tests.support import state_input
from exp.common.core.artifacts import ArtifactInput


def actor(context: int = 32000) -> ActorChecks:
    """Pin a local test alias without credentials."""
    gateway = state_input().gateway
    gateway.models["clef"] = gateway.models["clef"].model_copy(update={"context_tokens": context})
    config = AnalyzeInput(gateway=gateway, state_enabled=False)
    return ActorChecks(
        AnalysisBinding(
            upstream=ArtifactInput(artifact_id="prep", sha256="a" * 64),
            policy=config.policy,
            producer="test",
            gateway_sha256=config.gateway.fingerprint,
            models=model_pins(config),
            error_vocabulary=vocabulary(),
        )
    )


def recording(*sizes: int) -> Corpus:
    """Make variable-sized recorded results with visible identity and status."""
    source = record("test", count=len(sizes))
    messages = source["messages"]
    assert isinstance(messages, list)
    for index, size in enumerate(sizes):
        message = messages[2 * index + 2]
        assert isinstance(message, dict)
        message["content"] = json.dumps(
            {"status": "queued", "name": f"B{index}", "records": " word" * size}
        )
    return _corpus(source)


def test_only_selected_actions_are_tagged_and_the_result_is_rebound() -> None:
    """First reserve all tags locally, then dispatch exactly two real action batches."""
    corpus = recording(15000, 500, 19000, 12500)
    request = corpus.evidence.requests[0]
    engine = actor()
    keys = []

    def exercise(mode: str) -> None:
        """Resolve different subsets of cached and uncached action decisions."""
        calls = []

        def resolve(
            role: str, packet: Packet, questions: dict[str, str], pending: str | None
        ) -> dict[str, float] | None:
            """Require source-visible action inputs and the untouched request timeline."""
            calls.append(role)
            if role == TURN_ROLE:
                assert pending is None and questions == engine.bank.turn_questions
                assert "resolution" not in packet.data and "trajectory" not in packet.data
                assert ("B2" if len(calls) == 1 else "B0") in str(packet.data["choice"])
                if mode == "preview" or (mode == "partial" and len(calls) == 2):
                    return None
                return {k: float(mode != "negative" and k == "QUEUED") for k in questions}
            assert role == REQUEST_ROLE and questions == engine.bank.questions
            keys.append(packet.digest)
            assert bool(pending) == (mode in ("preview", "partial"))
            assert packet.shortened and engine.requests.fits(packet.data)
            groups = packet.data["trajectory"]
            assert isinstance(groups, list) and len(groups) == 5
            for index, group in enumerate(groups[:4]):
                assert isinstance(group, dict)
                rows = group["actions"]
                assert isinstance(rows, list) and isinstance(rows[0], dict)
                step = rows[0]
                assert f"B{index}" in str(step["arguments"])
                if index in (0, 2):
                    assert "result" not in step and "queued" in str(step["references"])
                    assert ("QUEUED" in str(step["tags"])) == (mode != "negative")
                    if not pending:
                        assert step["tags"] == ([] if mode == "negative" else ["QUEUED"])
                else:
                    assert "tags" not in step and " word" in str(step["result"])
            assert packet.data["resolution"] == "Delivery completed."
            return None if pending else dict.fromkeys(questions, 0.1)

        result = engine.assess(corpus, request, resolve)
        assert calls == [TURN_ROLE, TURN_ROLE, REQUEST_ROLE]
        if mode in ("positive", "negative"):
            assert result.request and result.request.shortened and result.intact_results == 2
            assert [t.call_id for t in result.turns] == [request.call_ids[i] for i in (0, 2)]
            assert not result.abstention

    for mode in ("preview", "partial", "positive", "negative"):
        exercise(mode)
    assert len(set(keys)) == 4


@pytest.mark.parametrize("mode", ["unsafe", "too_long", "no_response"])
def test_no_dispatch_when_a_whole_judgment_is_impossible(mode: str) -> None:
    """A missing answer, unsafe evidence or impossible budget never causes a paid action."""
    source = record("case", count=1)
    messages = source["messages"]
    assert isinstance(messages, list) and isinstance(messages[0], dict)
    if mode == "no_response":
        source["messages"] = messages[:1]
    elif mode == "too_long":
        messages[0]["content"] = " premise" * 32000
    corpus = _corpus(source)
    request = corpus.evidence.requests[0]
    if mode == "unsafe":
        call = corpus.calls[request.call_ids[0]]
        action = call.actions[0].model_copy(update={"result": '{"id":1,"id":2}'})
        corpus.calls[call.call_id] = call.model_copy(update={"actions": (action,)})

    def reject(role: str, packet: Packet, questions: dict[str, str], pending: str | None) -> None:
        """Any attempt to resolve a decision is a regression."""
        pytest.fail(role)

    out = actor().assess(corpus, request, reject)
    assert not out.turns and out.request is None
    assert (
        out.abstention
        == {
            "unsafe": "invalid_evidence",
            "too_long": "context_limit",
            "no_response": "no_response",
        }[mode]
    )


def test_action_window_capacity_reports_context_limit_without_dispatch() -> None:
    """The request fits after substitution but even the smallest action cannot fit."""
    corpus = recording(40000)
    engine = actor()
    engine.turns._tokens = 1

    def reject(role: str, packet: Packet, questions: dict[str, str], pending: str | None) -> None:
        """Do not request a model decision for a plan that cannot fit."""
        pytest.fail(role)

    out = engine.assess(corpus, corpus.evidence.requests[0], reject)
    assert out.abstention == "context_limit" and not out.turns and out.request is None
