"""Request-local stage selection and registered preview serialization."""

from pathlib import Path

import pytest

from exp.build.analyze.service import AnalyzeStage
from exp.build.base.contracts import BuildStage
from exp.build.export.service import ExportStage
from exp.build.ground.service import GroundStage
from exp.build.prepare.contracts import PrepareInput, PreparePlan
from exp.build.prepare.service import PrepareStage
from exp.build.registry import BuildPlan, select_stages
from exp.build.sample.service import SampleStage
from exp.build.service import plan_build


def test_registry_binds_each_request_independently(tmp_path: Path) -> None:
    """Binding a local source must never change a later build's inputs."""
    inputs = PrepareInput(path=tmp_path / "source.json", source="chat-json")
    first, *rest = select_stages(None, prepare_input=inputs)
    assert isinstance(first, PrepareStage)
    assert first.prepare_input == inputs
    assert tuple(item.name for item in rest) == tuple(BuildStage)[1:]
    assert isinstance(rest[0], AnalyzeStage)
    assert isinstance(rest[1], GroundStage)
    assert isinstance(rest[2], SampleStage)
    assert isinstance(rest[3], ExportStage)
    (second,) = select_stages(BuildStage.PREPARE, prepare_input=None)
    assert isinstance(second, PrepareStage) and second.prepare_input is None
    with pytest.raises(ValueError, match="preparation inputs are accepted only by prepare or run"):
        select_stages(BuildStage.ANALYZE, prepare_input=inputs)


def test_stage_previews_round_trip_with_their_concrete_details(tmp_path: Path) -> None:
    """Preserve the parsed report and output identity alongside pending stage metadata."""
    path = tmp_path / "source.json"
    path.write_text(
        '{"messages":[{"role":"user","content":"hello"},{"role":"assistant","content":"hi"}]}'
    )
    root = tmp_path / "project"
    preview = plan_build(
        "support", root=root, prepare_input=PrepareInput(path=path, source="chat-json")
    )
    restored = BuildPlan.model_validate_json(preview.model_dump_json())
    assert restored == preview
    first = restored.stages[0]
    assert isinstance(first, PreparePlan)
    assert first.preview.report.accepted_traces == 1
    assert first.planned_output_id == first.preview.output_id
    assert not root.exists()
