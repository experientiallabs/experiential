"""Check that local world data and digest-bound coverage are independently verifiable."""

from pathlib import Path

import pytest

from exp.build.analyze.artifacts import load_analysis
from exp.build.analyze.tests.support import analyzed_project
from exp.build.base.contracts import BuildStage
from exp.build.base.publication import load_result
from exp.build.ground.contracts import EnvironmentSet, GroundInput
from exp.build.ground.reader import GroundingSnapshot, set_reference
from exp.build.ground.service import execute_ground, plan_ground


def test_reader_rejects_recomputed_digest_on_an_altered_simulator(tmp_path: Path) -> None:
    """A stale or edited prompt cannot be detached from the original analysis evidence."""
    store, ref = analyzed_project(tmp_path)
    settings = GroundInput(compiler_model=None)
    checkpoint = execute_ground(store, ref, settings, plan_ground(store, ref, settings))
    output = load_result(store, checkpoint, BuildStage.GROUND, EnvironmentSet)
    (family,) = output.outcomes
    world = family.environment
    assert world
    changed = world.simulator.model_copy(update={"system_prompt": "Other simulator"})
    tampered = world.model_copy(update={"simulator": changed})
    outcomes = (family.model_copy(update={"environment": tampered}),)
    modified = output.model_copy(
        update={"outcomes": outcomes, "set_ref": set_reference(ref, output.binding, outcomes)}
    )
    with pytest.raises(ValueError, match="differs from recorded evidence"):
        GroundingSnapshot(checkpoint, modified, load_analysis(store, ref))
