"""Explicit refusal behavior of unavailable build stages."""

from pathlib import Path

import pytest

from exp.build.base.contracts import BuildStage
from exp.build.base.errors import StageUnavailableError
from exp.build.base.interfaces import Stage
from exp.build.unavailable import UnavailableStage
from exp.common.project import ProjectStore


def test_unavailable_stage_never_publishes_a_checkpoint(tmp_path: Path) -> None:
    """A caller bypassing the scheduler cannot execute a placeholder."""
    handler: Stage = UnavailableStage(BuildStage.GROUND, "Ground environments")
    store = ProjectStore(tmp_path, "support")
    plan = handler.plan(store, predecessor_scheduled=True)
    assert plan.input_pending
    assert plan.blockers == ("ground: not implemented",)
    assert plan.estimated_cost_usd is None
    with pytest.raises(StageUnavailableError, match="ground is not implemented"):
        handler.execute(store, plan)
    assert not list(tmp_path.iterdir())
