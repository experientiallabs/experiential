"""Verify the public grounding boundary from a completed, portable analysis."""

from pathlib import Path
from unittest.mock import Mock

import pytest

from exp.build.analyze.artifacts import load_analysis
from exp.build.analyze.contracts import Analysis
from exp.build.analyze.tests.support import KEY_ENV, analyzed_project, settings
from exp.build.base.contracts import DEFAULT_CHAT_MODEL
from exp.build.ground.contracts import GroundInput, GroundPlan
from exp.build.ground.service import GroundStage, _plan, execute_ground, load_grounding, plan_ground


def test_analysis_ground_checkpoint_without_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Use exact approved members and retain every score after moving the source away."""
    store, upstream = analyzed_project(tmp_path)
    (tmp_path / "orders.json").unlink()
    monkeypatch.delenv(KEY_ENV, raising=False)
    settings = GroundInput(compiler_model=None)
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
    assert "Refund my order." not in world.simulator.system_prompt
    assert "Provide the number." not in world.model_dump_json()
    assert world.coverage.unobserved == 2
    assert g.report.coverage[ref.family_id] == world.coverage
    assert world.ref == ref
    assert g.review(ref.family_ref).status == "skipped"
    evidence = g.sampling_evidence(ref)
    assert len(evidence.requests) == 2
    assert all(
        m.profile.assessment == "local" and m.environment_vector == (1, 1)
        for m in evidence.requests
    )
    assert g.report.usable == 1 and g.report.spent_usd == 0
    reused = plan_ground(store, upstream, settings)
    assert reused.checkpoint == checkpoint
    assert execute_ground(store, upstream, settings, reused) == checkpoint
    with pytest.raises(ValueError, match="environment"):
        g.environment(ref.model_copy(update={"revision": "0" * 64}))
    with pytest.raises(ValueError, match="digest"):
        load_grounding(store, checkpoint.model_copy(update={"sha256": "0" * 64}))
    with pytest.raises(ValueError, match="approved"):
        plan_ground(store, upstream, GroundInput(compiler_model=None, family_ids=("outside",)))


def test_impossible_blocking_review_prevents_paid_compilation(tmp_path: Path) -> None:
    """Surface uncovered operations before consent, dispatch or index creation."""
    store, upstream = analyzed_project(tmp_path)
    options = GroundInput(
        compiler_model=DEFAULT_CHAT_MODEL,
        review_mode="blocking",
        gateway=settings(),
    )
    plan = GroundStage(options).plan(store, input_checkpoint=upstream)
    assert isinstance(plan, GroundPlan)
    assert plan.blockers and "0/2" in plan.blockers[0]
    assert plan.estimated_cost_usd == plan.preview.upper_bound_usd == 0
    assert not any(f.calls for f in plan.preview.selection)
    with pytest.raises(ValueError, match="Blocking review"):
        execute_ground(store, upstream, options, plan.preview)
    assert not list(store.paths.runtime_directory.rglob("transitions.db"))
    advisory = plan_ground(store, upstream, options.model_copy(update={"review_mode": "advisory"}))
    assert not advisory.blockers and advisory.selection[0].compiler_calls == 2


def test_index_switch_does_not_change_world_identity(tmp_path: Path) -> None:
    """Opting into a derived index later must not buy a second compiler run."""
    store, upstream = analyzed_project(tmp_path)
    opts = GroundInput(compiler_model=None, index_transitions=False)
    plan = plan_ground(store, upstream, opts)
    saved = execute_ground(store, upstream, opts, plan)
    reader = load_grounding(store, saved)
    assert reader.transition_index() is None
    assert not list(store.paths.runtime_directory.rglob("transitions.db"))
    enabled = GroundInput(compiler_model=None)
    again = plan_ground(store, upstream, enabled)
    assert again.checkpoint == saved and not again.estimated_cost_usd
    with pytest.raises(ValueError, match="preview changed"):
        execute_ground(store, upstream, opts, again)
    assert execute_ground(store, upstream, enabled, again) == saved
    index = reader.transition_index()
    assert index and index.path.is_file() and index.checkpoint == saved
    assert not list(index.find())
    assert execute_ground(store, upstream, opts, plan_ground(store, upstream, opts)) == saved
    assert reader.transition_index() == index


def test_text_only_selection_needs_no_compiler_or_replay_deployment(tmp_path: Path) -> None:
    """Resolve model pins only for selected families and never promote historical calls."""
    store, ref = analyzed_project(tmp_path)
    reader = load_analysis(store, ref)
    (declared,) = reader.approved_families
    original = reader.family_evidence(declared.family_id)
    member = next(m for m in original.requests if m.ordinal == 1)
    message = member.input.model_copy(update={"tools": None})
    call = member.calls[0].model_copy(update={"input": message})
    member = member.model_copy(
        update={
            "input": message,
            "calls": (call,),
            "profile": member.profile.model_copy(
                update={"definitions": (), "capabilities": (), "family_id": "conversation"}
            ),
            "environment_vector": (0, 0),
        }
    )
    family = declared.model_copy(
        update={
            "family_id": "conversation",
            "members": (member.request_id,),
            "description": declared.description.model_copy(
                update={"aliases": {}, "tools": (), "state": ("Conversation context",)}
            ),
        }
    )
    evidence = original.model_copy(update={"family": family, "requests": (member,)})
    analysis = Mock(spec=Analysis)
    analysis.checkpoint = ref
    analysis.approved_families = (family, declared)
    analysis.state_vocabulary = None
    analysis.family_evidence.return_value = evidence
    selected = GroundInput(family_ids=(family.family_id,), review_mode="advisory")
    work = _plan(store, analysis, selected)
    assert not work.preview.blockers and not work.preview.compiler_model
    assert work.preview.estimated_cost_usd == 0 and work.preview.selection[0].calls == 0
    assert work.jobs == (None,)
    ((candidate, attempts),) = work.items
    assert not attempts and candidate.world and not candidate.world.operations
    assert not candidate.world.coverage.unbound
    assert "initial state" in candidate.world.simulator.system_prompt
    assert candidate.world.initialization.required_inputs == ("initial_state", "goal")
    assert "permissions" in candidate.world.initialization.optional_inputs

    gateway = settings()
    gateway.models["chat"] = gateway.models.pop(DEFAULT_CHAT_MODEL)
    pinned = selected.model_copy(update={"gateway": gateway, "simulator_model": "chat"})
    pinned_work = _plan(store, analysis, pinned)
    assert pinned_work.binding.model_revision == "chat-rev"
    assert pinned_work.preview.output_id != work.preview.output_id
    strict = _plan(store, analysis, selected.model_copy(update={"review_mode": "blocking"}))
    assert strict.preview.blockers and not strict.preview.selection[0].calls
