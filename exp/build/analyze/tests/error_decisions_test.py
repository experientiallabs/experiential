"""Drive optional error scoring through preparation, accounting, replay and transfer."""

import json
from collections.abc import Mapping
from pathlib import Path

import pytest

from exp.build.analyze.artifacts import load_analysis, load_analyzed_corpus
from exp.build.analyze.bundle import restore_analyze_bundle, write_analyze_bundle
from exp.build.analyze.contracts import AnalyzeInput
from exp.build.analyze.errors.evidence_test import record
from exp.build.analyze.errors.vocabulary import vocabulary
from exp.build.analyze.inventory import Corpus
from exp.build.analyze.regroup import SavedFeatures
from exp.build.analyze.service import execute_analyze, plan_analyze
from exp.build.analyze.tests.support import KEY_ENV, StateGateway, state_input
from exp.build.analyze.verify import verify_analysis
from exp.build.prepare.service import load_prepared_evidence
from exp.build.prepare.service_test import execute, source_file
from exp.common.core.artifacts import JsonObject
from exp.common.project import ProjectStore
from exp.runtime.transport.contracts import JsonHttpResponse


def _oversized(identity: str) -> JsonObject:
    """Create a result larger than the request and action windows with a concise status."""
    row = record(identity)
    messages = row["messages"]
    assert isinstance(messages, list) and isinstance(messages[2], dict)
    messages[2]["content"] = json.dumps({"status": "queued", "records": " word" * 27500})
    return row


class _Gateway(StateGateway):
    """Return distinct state and error answers even under one shared alias."""

    def post(
        self, url: str, *, headers: Mapping[str, str], payload: JsonObject, timeout_seconds: float
    ) -> JsonHttpResponse:
        """Require the actual routed, pinned propositions on each error dispatch."""
        questions = payload.get("questions")
        if not isinstance(questions, dict) or (
            "LOOKUP" not in questions and "STATUS_APPLIES" not in questions
        ):
            return super().post(
                url, headers=headers, payload=payload, timeout_seconds=timeout_seconds
            )
        assert url.endswith("/systemone") and payload["model"] == "clef"
        turn = "LOOKUP" in questions
        self.history.append("turn" if turn else "request")
        data = payload["state"]
        assert isinstance(data, dict)
        if turn:
            assert "choice" in data and "observation" in data and "resolution" not in data
        else:
            if "tags" in str(data["trajectory"]):
                assert "EXTRA_ITEM" in str(data["trajectory"])
                assert " word" not in str(data["trajectory"])
            else:
                assert "private-result" in str(data["trajectory"])
            assert "queued" in str(data["trajectory"])
            assert data["resolution"] == "Delivery completed."
        expected = vocabulary().turn_questions if turn else vocabulary().questions
        assert questions == {k: {"type": "noul", "instructions": v} for k, v in expected.items()}
        answers: JsonObject = {
            key: {
                "type": "noul",
                "noul": (
                    float(key == "EXTRA_ITEM") if turn else 0.1 if key.endswith("_HANDLED") else 0.9
                ),
            }
            for key in questions
        }
        return JsonHttpResponse(
            status_code=200,
            body={
                "model": "clef",
                "answers": answers,
                "usage": {"input_tokens": 200, "output_tokens": 8},
            },
        )


def test_decisions_are_optional_deduplicated_and_separate_from_local_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pay only for new comparisons and keep the same state-aware families and signals."""
    rows = [_oversized(k) for k in ("first", "second")]
    for row in rows:
        row["tools"] = [
            {"name": "send", "input_schema": {"type": "object", "required": ["missing"]}}
        ]
    store, ref = execute(tmp_path / "root", source_file(tmp_path, rows))
    config = state_input()
    monkeypatch.setenv(KEY_ENV, "fixture")
    gateway = _Gateway()
    base = execute_analyze(store, ref, config, plan_analyze(store, ref, config), transport=gateway)
    original = load_analyzed_corpus(store, base)
    assert gateway.history == ["embed", "state"]
    assert original.binding.error_vocabulary is None and original.report.error_checks is None
    assert all("error_checks" not in r.model_dump() for r in original.result.requests)
    options = config.model_copy(update={"errors": "decision"})
    preview = plan_analyze(store, ref, options)
    assert {item.role: item.calls for item in preview.estimates} == {
        "errors.turn": 1,
        "errors.request": 1,
    }
    saved = execute_analyze(store, ref, options, preview, transport=gateway)
    out = load_analyzed_corpus(store, saved)
    assert gateway.history == ["embed", "state", "turn", "request"]
    assert out.report.calls == {"errors.turn": 1, "errors.request": 1}
    assert out.report.reused == {"tools.embed": 1, "state.decide": 1}
    assert 0 < out.report.spent_usd <= preview.upper_bound_usd
    assert out.report.signals == original.report.signals
    assert out.report.incidents == original.report.incidents == {"invalid_arguments": 2}
    assert out.result.families == original.result.families
    summary = out.report.error_checks
    assert (
        summary
        and summary.turns == summary.shortened_requests == 2
        and summary.intact_results == 0
        and summary.tags == {"EXTRA_ITEM": 2}
        and summary.requests == 2
    )
    assert summary.verdicts == {
        k: {"conflict": 2} for k in (c.check_id for c in vocabulary().checks)
    }
    reader = load_analysis(store, saved)
    assert reader.error_vocabulary == vocabulary()
    for member in reader.family_evidence(reader.approved_families[0].family_id).requests:
        evidence = member.profile.error_checks
        assert evidence and len(evidence.turns) == 1 and evidence.request
        action = evidence.turns[0]
        observed = member.calls[0].actions[0]
        assert (
            action.action_id == observed.action_id
            and action.observation_id == observed.observation_id
        )
        assert action.call_id == member.calls[0].call_id
        assert len(evidence.request.scores) == len(vocabulary().checks)
    monkeypatch.delenv(KEY_ENV)
    changed = options.model_copy(update={"error_ambiguity": (0.05, 0.95)})
    plan = plan_analyze(store, ref, changed)
    assert not plan.estimates and not plan.ceiling_usd
    other = load_analyzed_corpus(store, execute_analyze(store, ref, changed, plan))
    assert other.report.error_checks and other.report.error_checks.verdicts["SCOPE"] == {
        "unknown": 2
    }
    assert (
        other.report.reused["errors.turn"] == other.report.reused["errors.request"] == 1
        and not other.report.calls
    )
    assert other.result.families == original.result.families


def test_error_only_replay_without_aliases_or_current_prompts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A restored artifact supplies every raw score, reference and question to offline regroup."""
    store, ref = execute(tmp_path / "root", source_file(tmp_path, [_oversized("one")]))
    config = AnalyzeInput(
        gateway=state_input().gateway,
        min_family_size=1,
        state_enabled=False,
    )
    monkeypatch.setenv(KEY_ENV, "fixture")
    gateway = _Gateway()
    saved = execute_analyze(store, ref, config, plan_analyze(store, ref, config), transport=gateway)
    assert gateway.history == ["embed", "embed", "turn", "request"]
    out = load_analyzed_corpus(store, saved)
    assert set(out.binding.models) == {"tools.embed", "errors.turn", "errors.request"}
    (row,) = out.result.requests
    assert row.error_checks
    (action,) = row.error_checks.turns
    report = row.error_checks.request
    assert report
    corpus = Corpus(load_prepared_evidence(store, ref))
    for changes in (
        {"turns": (action.model_copy(update={"call_id": "wrong"}),)},
        {"turns": (action.model_copy(update={"tags": ()}),)},
        {"turns": (action.model_copy(update={"evidence_sha256": "0" * 64}),)},
        {"request": report.model_copy(update={"evidence_sha256": "0" * 64})},
        {
            "request": report.model_copy(
                update={
                    "scores": (
                        report.scores[0].model_copy(update={"verdict": "handled"}),
                        *report.scores[1:],
                    )
                }
            )
        },
    ):
        data = row.error_checks.model_copy(update=changes)
        broken = out.result.model_copy(
            update={"requests": (row.model_copy(update={"error_checks": data}),)}
        )
        with pytest.raises(ValueError, match="differs|Missing"):
            verify_analysis(out.model_copy(update={"result": broken}), corpus)
    archive = tmp_path / "portable.json"
    write_analyze_bundle(store, saved, archive)
    monkeypatch.delenv(KEY_ENV)
    monkeypatch.setattr("exp.build.analyze.errors.vocabulary.EXAMPLE", tmp_path / "missing.toml")
    restored = ProjectStore(tmp_path / "restore", "offline")
    restore_analyze_bundle(restored, archive)
    features = SavedFeatures(restored, saved)
    policy = features.policy.model_copy(update={"error_ambiguity": (0.01, 0.99)})
    cp, receipt = features.publish(policy)
    assert receipt.reused == out.report.calls and not receipt.calls and not receipt.spent_usd
    assert receipt.error_checks and receipt.error_checks.verdicts["STATUS"] == {"unknown": 1}
    view = load_analyzed_corpus(restored, cp)
    assert view.binding.error_vocabulary == out.binding.error_vocabulary
    assert view.result.families == out.result.families
    local = features.regroup(
        policy.model_copy(update={"errors": "local", "error_ambiguity": (0.2, 0.8)})
    )
    assert local.report.error_checks is None and local.report.reused == {"tools.embed": 2}
    with pytest.raises(ValueError, match="decision model"):
        features.regroup(policy.model_copy(update={"decision_model": "different"}))


def test_intact_requests_never_dispatch_turn_questions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Direct requests share one score receipt across duplicate evidence and regrouping."""
    store, upstream = execute(
        tmp_path / "root", source_file(tmp_path, [record("a", count=7), record("b", count=7)])
    )
    options = AnalyzeInput(
        gateway=state_input().gateway,
        min_family_size=1,
        state_enabled=False,
    )
    plan = plan_analyze(store, upstream, options)
    assert {r.role: r.calls for r in plan.estimates} == {"tools.embed": 2, "errors.request": 1}
    monkeypatch.setenv(KEY_ENV, "fixture")
    gateway = _Gateway()
    saved = execute_analyze(store, upstream, options, plan, transport=gateway)
    assert gateway.history == ["embed", "embed", "request"]
    out = load_analyzed_corpus(store, saved)
    summary = out.report.error_checks
    assert summary and summary.intact_results == 14 and summary.requests == 2
    assert not summary.turns and not summary.tags and not summary.shortened_requests
    assert not summary.abstentions
    for row in out.result.requests:
        checks = row.error_checks
        assert checks and not checks.turns and checks.request and not checks.request.shortened
        assert checks.intact_results == 7 and not checks.abstention
    monkeypatch.delenv(KEY_ENV)
    features = SavedFeatures(store, saved)
    new, report = features.publish(
        features.policy.model_copy(update={"error_ambiguity": (0.05, 0.95)})
    )
    assert report.reused == out.report.calls and not report.spent_usd
    assert report.error_checks and report.error_checks.verdicts["STATUS"] == {"unknown": 2}
    assert load_analyzed_corpus(store, new).result.families == out.result.families
