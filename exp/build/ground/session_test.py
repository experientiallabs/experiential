"""Protect the lifetime and exact project boundaries of the Ground invocation cache."""

from pathlib import Path

import pytest

from exp.build.analyze.contracts import Analysis
from exp.build.analyze.tests.support import analyzed_project
from exp.build.base.contracts import BuildStage
from exp.build.ground import session
from exp.build.ground.contracts import GroundInput
from exp.build.ground.service import load_grounding, plan_ground
from exp.build.service import execute_build
from exp.common.core.artifacts import ArtifactInput
from exp.common.project import ProjectStore


def test_reuse_within_build_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Repeated planning, locked execution and receipt verification load Analyze once."""
    store, ref = analyzed_project(tmp_path)
    original = session.load_analysis
    reads = []

    def load(project: ProjectStore, reference: ArtifactInput) -> Analysis:
        """Count actual snapshot materializations."""
        reads.append(reference)
        return original(project, reference)

    def receipt(stage: BuildStage, reference: ArtifactInput) -> None:
        """Read from an independently constructed handle for the same project."""
        assert stage == BuildStage.GROUND
        assert load_grounding(store, reference).report.usable == 1

    monkeypatch.setattr(session, "load_analysis", load)
    for count in (1, 2):
        execute_build(
            store.paths.project_id,
            root=store.paths.root,
            stage=BuildStage.GROUND,
            input_checkpoint=ref,
            ground_input=GroundInput(compiler_model=None),
            after_stage=receipt,
        )
        assert reads == [ref] * count


def test_analysis_and_candidate_identity_do_not_cross_selections(tmp_path: Path) -> None:
    """A changed pin, project or simulator setting must not use the previous plan."""
    store, ref = analyzed_project(tmp_path)
    with session.grounding_session():
        first = session.analysis_for(store, ref)
        a = plan_ground(store, ref, GroundInput(compiler_model=None))
        b = plan_ground(store, ref, GroundInput(compiler_model=None, seed=42))
        assert a.output_id != b.output_id
        assert first is session.analysis_for(store, ref)
        with pytest.raises(ValueError, match="digest"):
            session.analysis_for(store, ref.model_copy(update={"sha256": "0" * 64}))
        other = ProjectStore(tmp_path / "unrelated", store.paths.project_id)
        with pytest.raises((ValueError, RuntimeError), match="missing"):
            session.analysis_for(other, ref)
    assert first is not session.analysis_for(store, ref)
