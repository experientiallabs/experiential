"""A saved report must agree with every request, score and clustering."""

from pathlib import Path

import pytest

from exp.build.analyze.artifacts import load_analyzed_corpus
from exp.build.analyze.service import execute_analyze, plan_analyze
from exp.build.analyze.tests.support import (
    KEY_ENV,
    FixtureGateway,
    analyzed_project,
    fixed_input,
    prepared_project,
)
from exp.build.analyze.verify import verify_analysis
from exp.build.analyze.views import evidence_views
from exp.build.prepare.service import load_prepared_evidence


def test_report_and_view_substitution_detected(tmp_path: Path) -> None:
    """Verify the actual rendered views before returning evidence for later stages."""
    store, ref = analyzed_project(tmp_path)
    output = load_analyzed_corpus(store, ref)
    views = evidence_views(load_prepared_evidence(store, output.binding.upstream))
    altered = output.report.model_copy(update={"assigned": 17})
    with pytest.raises(ValueError, match="report differs"):
        verify_analysis(output.model_copy(update={"report": altered}), views)
    broken = tuple(
        v.model_copy(update={"state": {"other": "changed"}}) if v.level == "request" else v
        for v in views
    )
    with pytest.raises(ValueError, match="changed evidence"):
        verify_analysis(output, broken)


def test_pilot_rows_must_match_the_original_sample(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An extended bank must retain all pilot scores, including excluded candidates."""
    monkeypatch.setenv(KEY_ENV, "fixture")
    store, upstream = prepared_project(tmp_path)
    fixed = fixed_input()
    options = fixed.model_copy(
        update={"tagging": fixed.tagging.model_copy(update={"mode": "extend"})}
    )
    ref = execute_analyze(
        store, upstream, options, plan_analyze(store, upstream, options), transport=FixtureGateway()
    )
    output = load_analyzed_corpus(store, ref)
    views = evidence_views(load_prepared_evidence(store, upstream))
    environment = output.result.environment
    assert environment.samples and environment.pilot_scores
    for changed, message in (
        (environment.model_copy(update={"samples": None}), "Discovery sample"),
        (environment.model_copy(update={"pilot_scores": environment.pilot_scores[1:]}), "Missing"),
    ):
        result = output.result.model_copy(update={"environment": changed})
        with pytest.raises(ValueError, match=message):
            verify_analysis(output.model_copy(update={"result": result}), views)
