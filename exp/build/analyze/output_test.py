"""Exercise the analysis reader from an exact checkpoint without caller-side evidence joins."""

from pathlib import Path

import pytest
from pydantic import JsonValue

from exp.build.analyze.artifacts import load_analysis
from exp.build.analyze.base import Level
from exp.build.analyze.bundle import restore_analyze_bundle, write_analyze_bundle
from exp.build.analyze.service import execute_analyze, plan_analyze
from exp.build.analyze.tagging.contracts import Question, TaggingConfig
from exp.build.analyze.tests import support
from exp.build.analyze.tests.support import KEY_ENV, FixtureGateway, analyzed_project, fixed_input
from exp.build.prepare.service_test import conversation, execute, source_file
from exp.common.core.artifacts import JsonObject
from exp.common.project import ProjectStore


def test_approved_requests_include_exact_cutoffs_and_scoped_scores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Read approved members in stable order without provider access or original exports."""
    store, checkpoint = analyzed_project(tmp_path)
    (tmp_path / "orders.json").unlink()
    monkeypatch.delenv(KEY_ENV, raising=False)
    analysis = load_analysis(store, checkpoint)
    assert analysis.checkpoint == checkpoint
    (family,) = analysis.approved_families
    evidence = analysis.family_evidence(family.family_id, revision=family.revision)
    assert evidence.checkpoint == checkpoint
    assert evidence.family == family
    assert tuple(r.request_id for r in evidence.requests) == family.members
    first, draft = sorted(evidence.requests, key=lambda r: r.ordinal)
    assert first.leakage_group_id == draft.leakage_group_id
    assert first.conversation_id == draft.conversation_id
    assert first.input.messages == ({"role": "user", "content": "Refund my order."},)
    assert first.input.exact and first.calls[0].input == first.input
    assert "Provide the number." in str(first.calls[0].output)
    assert draft.status == "unanswered" and not draft.calls
    assert draft.input.messages[-1]["content"] == "Order 42."
    assert draft.input.messages[1]["content"] == "Provide the number."
    assert [s.question.id for s in draft.environment] == ["account", "refund"]
    assert draft.environment[0].unit_id == first.conversation_id
    assert draft.environment[1].unit_id == draft.request_id
    assert draft.environment_vector == (0.04, 0.94)
    assert [s.question.id for s in draft.shared_errors] == ["wrong"]
    assert not draft.family_errors
    assert draft.review_reason == "Order records."
    assert first.traces[0].trace_ref == first.calls[0].trace_ref
    assert "Refund my order." not in repr(evidence)
    # Nested JSON may be edited by the caller. Later resolutions remain authoritative.
    draft.input.messages[0].clear()
    again = analysis.family_evidence(family.family_id)
    assert all(r.input.messages[0]["content"] == "Refund my order." for r in again.requests)
    with pytest.raises(ValueError, match="approved family"):
        analysis.family_evidence("unknown")
    with pytest.raises(ValueError, match="revision"):
        analysis.family_evidence(family.family_id, revision="0" * 64)
    with pytest.raises(ValueError, match="digest"):
        load_analysis(store, checkpoint.model_copy(update={"sha256": "0" * 64}))


def test_restored_tool_evidence_links_each_scored_unit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A portable snapshot can resolve repeated actions and independent call histories."""
    source = source_file(tmp_path, [conversation(secret=True)])
    store, upstream = execute(tmp_path / "origin", source)
    source.path.unlink()
    options = fixed_input()
    bank = options.tagging.bank
    assert bank
    levels: tuple[Level, ...] = ("call", "action", "observation")
    extra = tuple(
        Question(id=level, level=level, purpose="error", text=f"Was this {level} mishandled?")
        for level in levels
    )
    extended = bank.model_copy(update={"questions": bank.questions + extra})
    options = options.model_copy(update={"tagging": TaggingConfig(mode="fixed", bank=extended)})
    monkeypatch.setenv(KEY_ENV, "fixture")
    checkpoint = execute_analyze(
        store, upstream, options, plan_analyze(store, upstream, options), transport=FixtureGateway()
    )
    bundle = tmp_path / "analysis.json"
    write_analyze_bundle(store, checkpoint, bundle)
    monkeypatch.delenv(KEY_ENV)
    store.paths.root.rename(tmp_path / "offline")
    fresh = ProjectStore(tmp_path / "fresh", "recovered")
    assert restore_analyze_bundle(fresh, bundle) == checkpoint
    reader = load_analysis(fresh, checkpoint)
    fresh.paths.root.rename(tmp_path / "closed")
    (family,) = reader.approved_families
    evidence = reader.family_evidence(family.family_id)
    (request,) = evidence.requests
    assert "sensitive-value" not in evidence.model_dump_json()
    assert [len(call.input.messages) for call in request.calls] == [1, 3, 5]
    actions = [action for call in request.calls for action in call.actions]
    assert [a.tool_call_id for a in actions] == ["call-0", "call-1"]
    assert all(a.failed and "failed lookup" in str(a.result) for a in actions)
    assert len({a.action_id for a in actions}) == len({a.observation_id for a in actions}) == 2
    for level, expected in (
        ("call", [call.call_id for call in request.calls]),
        ("action", [action.action_id for action in actions]),
        ("observation", [action.observation_id for action in actions]),
    ):
        assert [s.unit_id for s in request.shared_errors if s.question.level == level] == expected


def test_final_review_scopes_members_and_preserves_conversation_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A split can cross a conversation without importing other requests or predictions."""
    messages: list[JsonValue] = []
    for prompt in ("Unrelated", "Payment", "Delivery", "Unclear"):
        messages.extend(
            [{"role": "user", "content": prompt}, {"role": "assistant", "content": "OK"}]
        )
    source = source_file(tmp_path, [{"id": "orders", "messages": messages}])
    store, upstream = execute(tmp_path / "origin", source)
    original = support.chat_response

    def reply(data: JsonObject) -> JsonObject:
        """Split one cluster and retain only the two middle requests."""
        operation = data.get("operation")
        if operation == "reconcile":
            clusters = data["clusters"]
            assert (
                isinstance(clusters, list) and len(clusters) == 1 and isinstance(clusters[0], dict)
            )
            return {
                "changes": [
                    {
                        "kind": "split",
                        "cluster_ids": [clusters[0]["cluster_id"]],
                        "reason": "Different record systems.",
                        "proposals": [
                            {"description": "Payment", "tools": [], "state": ["Invoices"]},
                            {"description": "Delivery", "tools": [], "state": ["Shipments"]},
                        ],
                    }
                ]
            }
        if operation not in ("review", "recheck"):
            return original(data)
        decisions: list[JsonValue] = []
        records = data["requests"]
        assert isinstance(records, list)
        for record in records:
            assert isinstance(record, dict)
            state = record["state"]
            assert isinstance(state, dict)
            user = state["user_request"]
            assert isinstance(user, dict)
            prompt = str(user["content"])
            verdict = {"Unrelated": "reject", "Unclear": "uncertain"}.get(prompt, "accept")
            row: JsonObject = {
                "request_id": record["request_id"],
                "reason": prompt,
                "verdict": verdict,
            }
            if operation == "recheck":
                row["proposal_index"] = int(prompt == "Delivery")
            decisions.append(row)
        return {"verdicts": decisions}

    monkeypatch.setattr(support, "chat_response", reply)
    monkeypatch.setenv(KEY_ENV, "fixture")
    options = fixed_input()
    options = options.model_copy(
        update={"tagging": TaggingConfig(mode="extend", bank=options.tagging.bank)}
    )
    ref = execute_analyze(
        store, upstream, options, plan_analyze(store, upstream, options), transport=FixtureGateway()
    )
    analysis = load_analysis(store, ref)
    assert len(analysis.approved_families) == 2
    requests = []
    for family in analysis.approved_families:
        evidence = analysis.family_evidence(family.family_id)
        (member,) = evidence.requests
        assert member.review_reason == family.description.description
        assert member.environment[0].unit_id == member.conversation_id
        assert member.family_errors and all(
            score.question.family_id == family.family_id for score in member.family_errors
        )
        assert all(s.question.family_id is None for s in member.shared_errors)
        assert "Unclear" not in evidence.model_dump_json()
        requests.append(member)
    payment, delivery = sorted(requests, key=lambda r: r.ordinal)
    assert (payment.ordinal, delivery.ordinal) == (2, 3)
    assert payment.leakage_group_id == delivery.leakage_group_id
    assert delivery.input.messages[2]["content"] == "Payment"
    assert "Delivery" not in str(payment.input.messages)
