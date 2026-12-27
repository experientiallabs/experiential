"""Test membership filtering and preservation of scoped observed transitions."""

from pathlib import Path

import pytest

from exp.build.analyze.artifacts import load_analysis
from exp.build.analyze.service import execute_analyze, plan_analyze
from exp.build.analyze.tests.support import (
    KEY_ENV,
    FixtureGateway,
    analyzed_project,
    fixed_input,
    tool,
)
from exp.build.ground.construction import construct_family
from exp.build.ground.contracts import FamilyRef, GroundBinding, GroundInput
from exp.build.ground.service import execute_ground, load_grounding, plan_ground
from exp.build.prepare.service_test import conversation, execute, source_file
from exp.common.core.artifacts import JsonObject


def test_shared_conversation_preserves_independent_recording_histories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Resolve overlapping snapshots separately without borrowing missing turns."""
    first: JsonObject = {"role": "user", "content": "Refund the order."}
    answer: JsonObject = {"role": "assistant", "content": "Which order?"}
    last: JsonObject = {"role": "user", "content": "Order 42."}
    rows: list[JsonObject] = [
        {"id": "early", "conversation_id": "orders", "messages": [first, answer]},
        {"id": "later", "conversation_id": "orders", "messages": [first, answer, last]},
        {
            "id": "other",
            "conversation_id": "orders",
            "messages": [{"role": "user", "content": "Find my receipt."}],
        },
    ]
    for row in rows:
        row["tools"] = [tool()]
    store, prepared = execute(tmp_path / "root", source_file(tmp_path, rows))
    options = fixed_input()
    monkeypatch.setenv(KEY_ENV, "fixture")
    ref = execute_analyze(
        store, prepared, options, plan_analyze(store, prepared, options), transport=FixtureGateway()
    )
    analysis = load_analysis(store, ref)
    (family,) = analysis.approved_families
    evidence = analysis.family_evidence(family.family_id)
    assert len({r.conversation_id for r in evidence.requests}) == 1
    assert len({r.leakage_group_id for r in evidence.requests}) == 1
    binding = GroundBinding(
        families=(FamilyRef(family_id=family.family_id, revision=family.revision),),
        simulator_model="general",
        model_revision=None,
        seed=0,
        review_mode="disabled",
        gateway_sha256=None,
    )
    candidate = construct_family(evidence, binding)
    assert len(candidate.support) == 4
    assert all(m.status == "supported" for m in candidate.support)
    followup = next(r for r in evidence.requests if r.ordinal == 2)
    assert followup.input.messages == (first, answer, last)

    # Even an identical turn in another snapshot cannot establish membership here.
    narrowed = tuple(r for r in evidence.requests if r.ordinal == 2 or r.traces != followup.traces)
    subset = evidence.model_copy(
        update={
            "requests": narrowed,
            "family": family.model_copy(update={"members": tuple(r.request_id for r in narrowed)}),
        }
    )
    outcomes = construct_family(subset, binding).support
    assert {m.request_id for m in outcomes if m.status == "uncertain"} == {followup.request_id}


def test_later_member_cannot_import_out_of_family_turn(tmp_path: Path) -> None:
    """An out-of-scope user turn stays out of an approved follow-up's prompt."""
    store, ref = analyzed_project(tmp_path)
    analysis = load_analysis(store, ref)
    (family,) = analysis.approved_families
    evidence = analysis.family_evidence(family.family_id)
    draft = next(r for r in evidence.requests if r.ordinal == 2)
    narrowed = family.model_copy(update={"members": (draft.request_id,)})
    scoped = evidence.model_copy(update={"requests": (draft,), "family": narrowed})
    binding = GroundBinding(
        families=(FamilyRef(family_id=family.family_id, revision=family.revision),),
        simulator_model="general",
        model_revision=None,
        seed=0,
        review_mode="disabled",
        gateway_sha256=None,
    )
    candidate = construct_family(scoped, binding)
    assert candidate.world is None and not candidate.probes
    assert candidate.support[0].status == "uncertain"
    assert "Refund my order" not in str(candidate)


def test_observed_transitions_become_private_simulator_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tool retries retain independent source actions, redacted arguments and errors."""
    source = source_file(tmp_path, [{**conversation(secret=True), "tools": [tool()]}])
    store, prepared = execute(tmp_path / "root", source)
    options = fixed_input()
    monkeypatch.setenv(KEY_ENV, "fixture")
    analysis = execute_analyze(
        store, prepared, options, plan_analyze(store, prepared, options), transport=FixtureGateway()
    )
    source.path.unlink()
    inputs = GroundInput()
    ref = execute_ground(store, analysis, inputs, plan_ground(store, analysis, inputs))
    reader = load_grounding(store, ref)
    (world_ref,) = reader.usable_environments
    world = reader.environment(world_ref)
    assert "failed lookup" in world.simulator.system_prompt
    assert "sensitive-value" not in world.model_dump_json()
    assert len(world.tools) == 1
    (resource,) = world.grounding_resources
    (member,) = reader.sampling_evidence(world_ref).requests
    ids = [action.action_id for call in member.calls for action in call.actions]
    examples = resource.content["examples"]
    assert isinstance(examples, list)
    assert [ex["unit_id"] for ex in examples if isinstance(ex, dict)] == ids
    world.tools[0].clear()
    resource.content.clear()
    assert reader.environment(world_ref).tools[0]["type"] == "function"
    assert reader.environment(world_ref).grounding_resources[0].content
