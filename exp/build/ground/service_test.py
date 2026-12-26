"""Verify the public grounding boundary from a completed, portable analysis."""

from pathlib import Path

import pytest

from exp.build.analyze.tests.support import KEY_ENV, analyzed_project
from exp.build.ground.contracts import GroundInput
from exp.build.ground.service import execute_ground, load_grounding, plan_ground


def test_analysis_ground_checkpoint_without_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Use exact approved members and retain every score after moving the source away."""
    store, upstream = analyzed_project(tmp_path)
    (tmp_path / "orders.json").unlink()
    monkeypatch.delenv(KEY_ENV, raising=False)
    settings = GroundInput()
    before = store.artifacts.list_ids()
    plan = plan_ground(store, upstream, settings)
    assert store.artifacts.list_ids() == before
    assert plan.estimated_cost_usd == plan.ceiling_usd == 0
    assert (plan.families, plan.requests) == (1, 2)
    checkpoint = execute_ground(store, upstream, settings, plan)
    g = load_grounding(store, checkpoint)
    (ref,) = g.usable_environments
    world = g.environment(ref)
    assert world.simulator.temperature == 0 and world.simulator.seed == 0
    assert "Refund my order." in world.simulator.system_prompt
    assert world.ref == ref
    assert g.review(ref.family_ref).status == "skipped"
    evidence = g.sampling_evidence(ref)
    assert len(evidence.requests) == 2
    assert all(m.profile.assessment == "local" for m in evidence.requests)
    assert g.report.usable == 1 and g.report.spent_usd == 0
    reused = plan_ground(store, upstream, settings)
    assert reused.checkpoint == checkpoint
    assert execute_ground(store, upstream, settings, reused) == checkpoint
    with pytest.raises(ValueError, match="environment"):
        g.environment(ref.model_copy(update={"revision": "0" * 64}))
    with pytest.raises(ValueError, match="digest"):
        load_grounding(store, checkpoint.model_copy(update={"sha256": "0" * 64}))
    with pytest.raises(ValueError, match="approved"):
        plan_ground(store, upstream, GroundInput(family_ids=("outside",)))
