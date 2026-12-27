"""Test family eligibility and incident modes on real prepared requests."""

from pathlib import Path

import pytest

from exp.build.analyze.artifacts import load_analyzed_corpus
from exp.build.analyze.service import execute_analyze, plan_analyze
from exp.build.analyze.tests.support import (
    KEY_ENV,
    FixtureGateway,
    fixed_input,
    prepared_project,
    tool,
)
from exp.build.prepare.service_test import conversation, execute, source_file
from exp.common.core.artifacts import JsonObject


def test_default_support_requires_six_independent_groups(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Count leakage groups, retaining all members of a qualifying family."""
    rows: list[JsonObject] = []
    for i in range(6):
        row = conversation(str(i))
        messages = row["messages"]
        assert isinstance(messages, list)
        messages[0] = {"role": "user", "content": f"Find order {i}"}
        row["tools"] = [tool()]
        rows.append(row)
    rows.append({**rows[0], "id": "duplicate"})
    store, ref = execute(tmp_path / "root", source_file(tmp_path, rows))
    inputs = fixed_input().model_copy(update={"min_family_size": 6, "min_observations": 1})
    monkeypatch.setenv(KEY_ENV, "fixture")
    gateway = FixtureGateway()
    saved = execute_analyze(store, ref, inputs, plan_analyze(store, ref, inputs), transport=gateway)
    output = load_analyzed_corpus(store, saved)
    (family,) = output.result.families
    assert family.groups == 6 and len(family.members) == 7
    assert family.statistics and family.statistics.failed == 14
    assert gateway.history == ["embed"]
    assert not output.report.incidents
    minimum = inputs.model_copy(update={"min_family_size": 7})
    saved = execute_analyze(
        store, ref, minimum, plan_analyze(store, ref, minimum), transport=gateway
    )
    excluded = load_analyzed_corpus(store, saved)
    assert excluded.report.exclusions == {"too_few_groups": 7}
    assert excluded.report.assessments == {"local": 7}
    assert excluded.report.signals["failed_tool"] == 14
    assert gateway.history == ["embed"]


def test_local_checks_cover_clean_and_unanswered_requests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Observed evidence and family acceptance are independent switches."""
    store, ref = prepared_project(tmp_path)
    inputs = fixed_input().model_copy(update={"min_observations": 1})
    gateway = FixtureGateway()
    monkeypatch.setenv(KEY_ENV, "fixture")
    saved = execute_analyze(store, ref, inputs, plan_analyze(store, ref, inputs), transport=gateway)
    report = load_analyzed_corpus(store, saved).report
    assert report.exclusions == {"too_few_observations": 2}
    assert report.assessments == {"local": 2} and not report.incidents
    assert gateway.history == ["embed", "embed"]
    disabled = inputs.model_copy(update={"errors": "off"})
    saved = execute_analyze(
        store, ref, disabled, plan_analyze(store, ref, disabled), transport=gateway
    )
    report = load_analyzed_corpus(store, saved).report
    assert report.assessments == {"disabled": 2} and not report.signals and not report.calls


def test_observed_actions_need_no_embedding_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep attempted actions as evidence without inferring an available tool."""
    store, ref = execute(tmp_path / "root", source_file(tmp_path, [conversation()]))
    monkeypatch.delenv(KEY_ENV, raising=False)
    inputs = fixed_input()
    preview = plan_analyze(store, ref, inputs)
    assert not preview.estimates and not preview.tools and preview.eligible == 1
    output = load_analyzed_corpus(store, execute_analyze(store, ref, inputs, preview))
    assert output.report.assigned == 1 and not output.report.exclusions
    (family,) = output.result.families
    assert family.observations == 2 and not family.description.tools
    assert output.result.requests[0].trajectory == (None, None)
    assert output.report.signals["failed_tool"] == 2 and not output.report.calls
    assert not output.report.incidents and not output.report.spent_usd
