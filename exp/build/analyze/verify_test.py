"""A saved report must agree with every request, inventory and clustering."""

from pathlib import Path

import pytest

from exp.build.analyze.artifacts import load_analyzed_corpus
from exp.build.analyze.inventory import Corpus
from exp.build.analyze.tests.support import analyzed_project
from exp.build.analyze.verify import verify_analysis
from exp.build.prepare.service import load_prepared_evidence


def test_report_and_profile_substitution_detected(tmp_path: Path) -> None:
    """Verify the actual rendered views before returning evidence for later stages."""
    store, ref = analyzed_project(tmp_path)
    output = load_analyzed_corpus(store, ref)
    views = Corpus(load_prepared_evidence(store, output.binding.upstream))
    altered = output.report.model_copy(update={"assigned": 17})
    with pytest.raises(ValueError, match="report differs"):
        verify_analysis(output.model_copy(update={"report": altered}), views)
    for role in ("errors.extract", "errors.embed"):
        pins = {**output.binding.models, role: output.binding.models["tools.embed"]}
        binding = output.binding.model_copy(update={"models": pins})
        with pytest.raises(ValueError, match="model pins"):
            verify_analysis(output.model_copy(update={"binding": binding}), views)
    result = output.result
    a, b = result.requests
    for broken in (
        result.model_copy(update={"requests": (a, a)}),
        result.model_copy(update={"requests": (a, b.model_copy(update={"capabilities": ()}))}),
        result.model_copy(update={"families": ()}),
        result.model_copy(update={"embeddings": {}}),
    ):
        with pytest.raises(ValueError, match="differs|Missing embedding"):
            verify_analysis(output.model_copy(update={"result": broken}), views)
