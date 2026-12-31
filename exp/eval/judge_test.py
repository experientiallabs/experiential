"""Exercise deterministic, private and metered judgments over recorded attempts."""

import json
from pathlib import Path

import pytest
from pydantic import JsonValue

from exp.build.sample.rubrics import Rubric, RubricCheck
from exp.common.core.artifacts import sha256_json
from exp.eval import evidence
from exp.eval.evidence import Finding, RecordedRollout, RecordedVerdicts, Verdicts
from exp.eval.judge import (
    _PROMPT,
    Check,
    JudgeRubric,
    Rule,
    _payload,
    execute_judging,
    judge_rollout,
    packaged_rubric,
    plan_judging,
    read_judgments,
)
from exp.runtime.harbor.tasks import TaskIdentity, TaskSnapshot
from exp.runtime.models.gateway import GatewayModel, GatewaySettings
from exp.runtime.transport.contracts import JsonHttpResponse
from exp.runtime.transport.scripted import ScriptedJsonTransport


def _rubric() -> JudgeRubric:
    """Use the exact existing wire shape as an external caller would."""
    rub = Rubric(checks=(RubricCheck(check_id="proof", label="Valid", question="Was it proved?"),))
    return JudgeRubric.model_validate_json(rub.model_dump_json())


def _batch(path: Path) -> tuple[Path, Path]:
    """Write a batch of two unrelated answers."""
    policy = path / "rubric.json"
    data = path / "record.jsonl"
    policy.write_text(_rubric().model_dump_json())
    data.write_text(
        '{"rollout_id":"r1","final_answer":"yes"}\n{"rollout_id":"r2","final_answer":"no"}\n'
    )
    return policy, data


class _Local:
    """Local grader with no client or credential dependency."""

    revision = "fixture-v1"

    def __init__(self) -> None:
        """Keep track of every invocation."""
        self.calls: list[str] = []

    def grade(self, rubric: JudgeRubric, evidence: RecordedRollout) -> Verdicts:
        """Judge using only saved evidence."""
        self.calls.append(evidence.rollout_id)
        return Verdicts(checks={rubric.checks[0].check_id: Finding(met=evidence.answer == "yes")})


def test_local_resume_and_rejudge(tmp_path: Path) -> None:
    """Resume from a private per-attempt receipt and reject a changed input."""
    paths = _batch(tmp_path)
    grader = _Local()
    plan = plan_judging(*paths, grader=grader)
    assert plan.estimated_cost_usd == 0 and plan.requests == 0
    out = tmp_path / "out"
    with pytest.raises(InterruptedError):
        execute_judging(plan, out=out, grader=grader, should_stop=lambda: len(grader.calls) > 0)
    report = execute_judging(plan, out=out, grader=grader)
    assert grader.calls == ["r1", "r2"]
    assert [r.reward for r in report] == [1, 0]
    assert read_judgments(out) == report
    paths[0].write_text(_rubric().model_copy(update={"instructions": "stricter"}).model_dump_json())
    with pytest.raises(ValueError, match="differs"):
        execute_judging(plan_judging(*paths, grader=grader), out=out, grader=grader)
    assert read_judgments(out) == report
    assert judge_rollout(_rubric(), plan.rollouts[0]).reward is None


def test_rules_and_evidence() -> None:
    """Give partial credit only when the original evidence supports both checks."""
    question = _rubric().checks[0]
    policy = JudgeRubric(
        checks=(
            question.model_copy(update={"rule": Rule(kind="equals", value="other")}),
            Check(
                check_id="lookup",
                label="Lookup",
                question="Looked up?",
                rule=Rule(kind="tool_called", value="search"),
            ),
        )
    )
    row = RecordedRollout.model_validate(
        {
            "rollout_id": "one",
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "tool_calls": [{"id": "a", "function": {"name": "search"}}]},
                {"role": "tool", "tool_call_id": "a", "content": "found"},
                {"role": "assistant", "content": "done"},
            ],
        }
    )
    assert judge_rollout(policy, row).reward == 0.5
    assert judge_rollout(policy, row.model_copy(update={"unavailable": ("tools",)})).reward is None
    assert judge_rollout(policy, RecordedRollout(rollout_id="two", reward=1)).reward is None


def _supporting_rule() -> JudgeRubric:
    """A deterministic observation that cannot decide the overall score."""
    return JudgeRubric(
        checks=(
            Check(
                check_id="proof",
                label="Answer",
                question="Did the assistant answer no?",
                role="supporting",
                rule=Rule(kind="equals", value="no"),
            ),
        )
    )


def test_supporting_rule_preserves_local_finding_and_requests_overall() -> None:
    """Grade the overall result only when evidence is available."""

    class OverallGrader:
        """Disagree with the rule to prove that the local finding wins."""

        revision = "overall-fixture"

        def grade(self, rubric: JudgeRubric, evidence: RecordedRollout) -> Verdicts:
            """Only the complete attempt should reach this grader."""
            assert evidence.rollout_id == "complete"
            return Verdicts(checks={rubric.checks[0].check_id: Finding(met=True)}, overall=True)

    policy = _supporting_rule()
    record = RecordedRollout(rollout_id="complete", final_answer="yes")
    offline = judge_rollout(policy, record)
    assert offline.reward is None and offline.verdicts.checks["proof"].met is False
    graded = judge_rollout(policy, record, grader=OverallGrader())
    assert graded.reward == 1 and graded.verdicts.checks["proof"].met is False
    missing = RecordedRollout(rollout_id="missing")
    assert judge_rollout(policy, missing, grader=OverallGrader()).reward is None


def test_saved_findings_require_matching_evidence_and_policy() -> None:
    """A prior decision expires when the question or the rollout changes."""
    original = RecordedRollout(rollout_id="r", final_answer="yes")
    policy = _rubric()
    saved = RecordedVerdicts(
        rubric_sha256=policy.revision,
        rollout_sha256=original.digest,
        grader_revision="earlier",
        checks={"proof": Finding(met=True)},
    )
    with_grade = RecordedRollout(rollout_id="r", final_answer="yes", verdicts=saved)
    assert judge_rollout(policy, with_grade).reward == 1
    assert (
        judge_rollout(policy.model_copy(update={"instructions": "changed"}), with_grade).reward
        is None
    )
    with pytest.raises(ValueError, match="different evidence"):
        RecordedRollout(rollout_id="r", final_answer="different", verdicts=saved)


@pytest.mark.parametrize("supporting_only", [False, True])
def test_gateway_requires_approval_and_reuses_receipts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, supporting_only: bool
) -> None:
    """Quote and charge only judge work, including a credential-free resume."""
    paths = _batch(tmp_path)
    if supporting_only:
        paths[0].write_text(_supporting_rule().model_dump_json())
    settings = GatewaySettings(
        key_env="JUDGE_FIXTURE",
        models={
            "judge": GatewayModel(
                kind="chat",
                identity="revision-a",
                context_tokens=8192,
                max_output_tokens=1024,
                input_usd_per_million=1.0,
                output_usd_per_million=2.0,
            )
        },
    )
    plan = plan_judging(*paths, gateway=settings, judge_model="judge")
    assert plan.requests == 2 and plan.estimated_cost_usd > 0
    out = tmp_path / "receipt"
    with pytest.raises(ValueError, match="authorize"):
        execute_judging(plan, out=out)
    assert not out.exists()
    monkeypatch.delenv("JUDGE_FIXTURE", raising=False)
    with pytest.raises(ValueError, match="JUDGE_FIXTURE"):
        execute_judging(plan, out=out, approved=True)
    monkeypatch.setenv("JUDGE_FIXTURE", "test-grant")
    # Keep the rollout ceiling below a valid judge response and assessment.
    monkeypatch.setattr(evidence, "MAX_RECORD_BYTES", 1024)
    wire = ScriptedJsonTransport(
        [
            JsonHttpResponse(
                200,
                {
                    "model": "judge",
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "checks": {
                                            "proof": {"met": ok, "reason": "details " * 160}
                                        },
                                        "overall": ok,
                                    }
                                )
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 5},
                },
            )
            for ok in (True, False)
        ]
    )
    report = execute_judging(plan, out=out, approved=True, transport=wire)
    assert [r.reward for r in report] == [1, 0]
    if supporting_only:
        assert [r.verdicts.checks["proof"].met for r in report] == [False, True]
    assert report[0].cost_usd == pytest.approx(0.00006)
    if not supporting_only:
        assert len(report[0].model_dump_json()) > evidence.MAX_RECORD_BYTES
        assert read_judgments(out) == report
    monkeypatch.delenv("JUDGE_FIXTURE")
    assert execute_judging(plan, out=out, approved=True) == report
    assert len(wire.requests) == 2


def test_batch_matches_task_identity_not_file_order(tmp_path: Path) -> None:
    """Require one exact rubric for each task and resolve by ID."""
    rubric, data = _batch(tmp_path)
    data.write_text(
        '{"rollout_id":"r1","task_id":"a","final_answer":"yes"}\n'
        '{"rollout_id":"r2","task_id":"b","final_answer":"no"}\n'
    )
    entries = [dict(_rubric().model_dump(mode="json"), task_id=k) for k in ("b", "a")]
    rubric.write_text(json.dumps({"rubrics": entries}))
    plan = plan_judging(rubric, data)
    assert [r.task_id for r in plan.rubrics] == ["a", "b"]
    rubric.write_text(json.dumps({"rubrics": entries + entries}))
    with pytest.raises(ValueError, match="exactly one"):
        plan_judging(rubric, data)


def test_invalid_grader_evidence_is_rejected() -> None:
    """Invented message indices must never appear in a decision."""

    class Invalid(_Local):
        """Produce one invalid citation."""

        def grade(self, rubric: JudgeRubric, evidence: RecordedRollout) -> Verdicts:
            """Refer to a missing message."""
            return Verdicts(checks={"proof": Finding(met=True, evidence=(99,))})

    with pytest.raises(ValueError, match="unknown message"):
        judge_rollout(
            _rubric(), RecordedRollout(rollout_id="one", final_answer="test"), grader=Invalid()
        )


def test_withheld_evidence_stays_out_of_remote_judgment() -> None:
    """Keep citations stable while withholding redacted observations, answers and state."""
    row = RecordedRollout.model_validate(
        {
            "rollout_id": "a",
            "messages": [
                {"role": "user", "content": "question"},
                {"role": "assistant", "tool_calls": [{"id": "a", "function": {"name": "private"}}]},
                {"role": "tool", "tool_call_id": "a", "content": "private result"},
                {"role": "assistant", "content": "private answer"},
            ],
            "state": {"private": True},
            "unavailable": ["answer", "tools", "state"],
        }
    )
    payload = _payload(_rubric(), row)
    assert "private" not in json.dumps(payload)
    assert json.dumps(payload).count('"withheld"') == 3


def test_build_rubric_weights_and_vetoes_match_private_verifier() -> None:
    """Keep weighted scoring and explicit bans consistent for native and offline grading."""
    sample = Rubric(
        checks=(
            RubricCheck(
                check_id="change",
                label="Work",
                question="Change applied?",
                weight=8,
                category="outcome",
                guidance="Check the new value.",
                sources=("E1",),
            ),
            RubricCheck(check_id="report", label="Report", question="Report sent?", weight=2),
            RubricCheck(
                check_id="ban",
                label="Scope",
                question="Avoided deletion?",
                category="prohibition",
                critical=True,
                weight=0,
            ),
        )
    )
    policy = JudgeRubric.model_validate_json(sample.model_dump_json())
    raw = RecordedRollout(
        rollout_id="one", task_id="task", task_revision="d" * 64, final_answer="done"
    )
    bound = policy.model_copy(update={"task_id": raw.task_id, "task_revision": raw.task_revision})
    assert _payload(bound, raw) == _payload(policy, raw)
    assert "Check the new value." in str(_payload(policy, raw))
    for answers in (
        {"change": True, "report": False, "ban": True},
        {"change": True, "report": True, "ban": False},
        {"change": True, "report": None, "ban": True},
        {"change": None, "report": True, "ban": False},
        {"change": True, "report": True, "ban": None},
    ):
        expected = sample.reward(answers)
        saved = RecordedVerdicts(
            rubric_sha256=policy.revision,
            rollout_sha256=raw.digest,
            grader_revision="sim",
            checks={k: Finding(met=v) for k, v in answers.items()},
        )
        record = raw.model_copy(update={"verdicts": saved})
        assert judge_rollout(policy, record).reward == expected
    assert (
        policy.revision
        == policy.model_copy(update={"task_id": "task", "task_revision": "d" * 64}).revision
    )
    for change in (
        {"weight": 4},
        {"guidance": "Altered."},
        {"sources": ("E2",)},
        {"rule": Rule(kind="contains", value="foo")},
    ):
        first, *others = policy.checks
        updated = policy.model_copy(update={"checks": (first.model_copy(update=change), *others)})
        assert updated.revision != policy.revision


@pytest.mark.parametrize(
    "fields",
    [
        {"weight": 0},
        {"weight": True},
        {"weight": 1.2},
        {"critical": 1},
        {"critical": True},
        {"weight": 0, "critical": True, "role": "supporting"},
    ],
)
def test_reject_invalid_scoring_fields(fields: dict[str, JsonValue]) -> None:
    """Reject ambiguous weights and roles before grading any record."""
    with pytest.raises(ValueError):
        Check.model_validate(
            {"check_id": "test", "label": "Test", "question": "Complete?", **fields}
        )


def test_offline_grade_rejects_contradictory_original_reward() -> None:
    """A matching rollout digest never excuses a scalar that contradicts its checks."""
    policy = _rubric()
    record = RecordedRollout(rollout_id="trial", final_answer="done", reward=0)
    saved = RecordedVerdicts(
        rubric_sha256=policy.revision,
        rollout_sha256=record.digest,
        grader_revision="world-v2",
        checks={"proof": Finding(met=True)},
    )
    with pytest.raises(ValueError, match="reward differs"):
        judge_rollout(policy, record.model_copy(update={"verdicts": saved}))


def test_packaged_reference_scopes_fresh_judgments_without_copying_setup() -> None:
    """The wire hash covers the rubric, while a fresh judge also needs its reference."""
    raw = _rubric().model_dump(mode="json", exclude={"reference"})
    reference = {"objective": "Account B requires approval"}
    binding = {"rubric": raw, "reference": reference, "initial_state": {"hidden": "private setup"}}
    task = TaskSnapshot(
        TaskIdentity(
            slug="demo", task_id="demo", revision="a" * 64, package_sha256="b" * 64, simulator="sim"
        ),
        (("tests/task.json", json.dumps(binding).encode(), 0o600),),
    )
    wire, policy = packaged_rubric(task)
    assert wire == sha256_json(raw)
    assert policy.reference == reference and policy.revision != _rubric().revision
    payload = _payload(policy, RecordedRollout(rollout_id="r", final_answer="done"))
    assert "Account B requires approval" in str(payload) and "private setup" not in str(payload)


def test_critical_requirement_keeps_its_question_polarity() -> None:
    """A positive outcome can veto reward without becoming a prohibition."""
    policy = JudgeRubric(
        checks=(
            Check(
                check_id="save",
                label="Save",
                question="Was a copy saved?",
                category="outcome",
                critical=True,
                weight=0,
            ),
            Check(check_id="report", label="Report", question="Did the actor report it?"),
        )
    )
    assert policy.reward({"save": True, "report": True}) == 1
    assert policy.reward({"save": False, "report": True}) == 0
    assert "positive requirements" in _PROMPT and "prohibitions" in _PROMPT


@pytest.mark.parametrize(("original", "passed"), [(0.5, None), (None, False), (1.0, True)])
def test_unknown_finding_leaves_replay_unscored(
    original: float | None, passed: bool | None
) -> None:
    """An incomplete replay neither validates nor contradicts an earlier scalar verdict."""
    policy = _rubric()
    record = RecordedRollout(
        rollout_id="trial", final_answer="done", reward=original, passed=passed
    )
    saved = RecordedVerdicts(
        rubric_sha256=policy.revision,
        rollout_sha256=record.digest,
        grader_revision="world-v2",
        checks={"proof": Finding(met=None, reason="Missing evidence.")},
    )
    result = judge_rollout(policy, record.model_copy(update={"verdicts": saved}))
    assert result.reward is None and result.passed is None
    assert result.verdicts.checks["proof"].met is None


def test_known_findings_reject_contradictory_pass_flag() -> None:
    """When replay is conclusive, a conflicting scalar verdict must still fail."""
    policy = _rubric()
    record = RecordedRollout(rollout_id="trial", final_answer="done", passed=False)
    saved = RecordedVerdicts(
        rubric_sha256=policy.revision,
        rollout_sha256=record.digest,
        grader_revision="world-v2",
        checks={"proof": Finding(met=True)},
    )
    with pytest.raises(ValueError, match="pass flag differs"):
        judge_rollout(policy, record.model_copy(update={"verdicts": saved}))


def test_packaged_rubric_preserves_all_supported_build_checks() -> None:
    """Replay long author text and large check sets without shortening or renaming criteria."""
    checks = tuple(
        RubricCheck(
            check_id=("check" * 110 if i == 0 else "check") + str(i),
            label="Label" * 110 if i == 0 else "Label",
            question="Explain the conditions. " * 750 if i == 0 else "Done?",
        )
        for i in range(257)
    )
    raw = Rubric(checks=checks).model_dump(mode="json")
    task = TaskSnapshot(
        TaskIdentity(
            slug="large",
            task_id="large",
            revision="a" * 64,
            package_sha256="b" * 64,
            simulator="sim",
        ),
        (("tests/task.json", json.dumps({"rubric": raw}).encode(), 0o600),),
    )
    digest, policy = packaged_rubric(task)
    assert digest == sha256_json(raw)
    assert policy.checks[0].question == checks[0].question
    assert policy.checks[0].label == checks[0].label
    record = RecordedRollout(
        rollout_id="large-trial", task_id="large", task_revision="a" * 64, final_answer="Done."
    )
    saved = RecordedVerdicts(
        rubric_sha256=policy.revision,
        rollout_sha256=record.digest,
        grader_revision="sim",
        checks={check.check_id: Finding(met=True) for check in checks},
    )
    result = judge_rollout(policy, record.model_copy(update={"verdicts": saved}))
    assert result.reward == 1 and len(result.verdicts.checks) == len(checks)
