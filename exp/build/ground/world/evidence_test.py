"""Check that compiler evidence excludes private trajectories and held-out observations."""

from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

from exp.build.analyze.artifacts import load_analysis
from exp.build.analyze.state.contracts import StateBatch
from exp.build.analyze.state.encoding import decision
from exp.build.analyze.state.vocabulary import vocabulary
from exp.build.analyze.tests.support import settings
from exp.build.base.contracts import DEFAULT_CHAT_MODEL
from exp.build.ground.behavior import compile_behavior
from exp.build.ground.construction import construct_family
from exp.build.ground.contracts import FamilyRef, GroundBinding
from exp.build.ground.review_test import _observed_project
from exp.build.ground.tools import Catalog
from exp.build.ground.world.context import digest, payload
from exp.build.ground.world.contracts import CompilerPin
from exp.build.ground.world.evidence import Signature, _select, collect
from exp.common.core.artifacts import canonical_json_bytes


def test_only_structural_training_sequences_reach_the_compiler(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Hold back a whole leakage group and count repeated failures once per group."""
    store, ref = _observed_project(tmp_path)
    reader = load_analysis(store, ref)
    (family,) = reader.approved_families
    source = reader.family_evidence(family.family_id)
    model = settings().models[DEFAULT_CHAT_MODEL]
    config = GroundBinding(
        families=(FamilyRef(family_id=family.family_id, revision=family.revision),),
        seed=0,
        review_mode="advisory",
        gateway_sha256=settings().fingerprint,
        simulator_model=DEFAULT_CHAT_MODEL,
        model_revision=model.identity,
        compiler=CompilerPin(alias=DEFAULT_CHAT_MODEL, model=model),
    )
    candidate = construct_family(source, config)
    assert candidate.coverage.held_out_groups == 1
    evidence = candidate.evidence
    assert evidence and evidence.sequences == [[[-1, -1], 1]]
    (item,) = evidence.catalog
    assert isinstance(item, dict) and item["failed"] == 2 and item["groups"] == 1
    encoded = canonical_json_bytes(payload(evidence, None))
    assert all(
        k not in encoded
        for k in (b"failed lookup", b"same lookup", b"Inspect order", b"Neither attempt")
    )
    assert candidate.probes[0].request_id.encode() not in encoded


def test_component_diversity_and_failures_survive_a_frequent_retry_loop() -> None:
    """Use only tag combinations that occurred together, including uncommon ones."""
    counts: Counter[Signature] = Counter()
    for i in range(1, 180):
        counts[((i, i), ("FIELD",))] = 200 - i
    counts[((3, 1), ("FIELD", "MARK"))] = 1
    counts[((1, -4), None)] = 3
    counts[((2, 3), ("PHASE",))] = 1
    selected = _select(counts)
    assert len(selected) == 96
    assert [[3, 1], 1, ["FIELD", "MARK"]] in selected
    assert [[1, -4], 3] in selected
    assert [[2, 3], 1, ["PHASE"]] in selected
    assert _select(Counter(dict(reversed(list(counts.items()))))) == selected


def test_training_state_excludes_holdout_and_incomplete_history(tmp_path: Path) -> None:
    """Ignore even positive tags unique to a held-out group or unsupported member."""
    store, ref = _observed_project(tmp_path)
    reader = load_analysis(store, ref)
    (family,) = reader.approved_families
    source = reader.family_evidence(family.family_id)
    binding = GroundBinding(
        families=(FamilyRef(family_id=family.family_id, revision=family.revision),),
        seed=0,
        review_mode="advisory",
        gateway_sha256=settings().fingerprint,
        simulator_model=DEFAULT_CHAT_MODEL,
        model_revision=None,
        compiler=CompilerPin(alias=DEFAULT_CHAT_MODEL, model=settings().models[DEFAULT_CHAT_MODEL]),
    )
    initial = construct_family(source, binding)
    held = initial.probes[0].group_id
    bank = vocabulary(depth=1)
    members = []
    for request in source.requests:
        positive = "ACCESS" if request.leakage_group_id == held else "FIELD"
        scores = dict.fromkeys(bank.questions, 0.5)
        scores[positive] = 0.9
        scores["LINK"] = 0.1
        state = decision(bank, "1" * 64, scores, 0.5, ambiguity=(0.25, 0.75))
        profile = request.profile.model_copy(update={"state": state})
        members.append(request.model_copy(update={"profile": profile}))
    updated = source.model_copy(update={"requests": tuple(members)})
    candidate = construct_family(updated, binding, vocabulary=bank)
    evidence = candidate.evidence
    assert evidence and evidence.state
    assert evidence.sequences == [[[-1, -1], 1, ["FIELD"]]]
    assert evidence.vocabulary_revision == bank.revision
    assert evidence.state["scored"] == 1 and evidence.state["missing"] == 0
    rows = evidence.state["components"]
    assert isinstance(rows, list)
    counts = {row[0]: row[2:] for row in rows if isinstance(row, list)}
    assert counts["ACCESS"] == [0, 0, 1] and counts["FIELD"] == [1, 0, 0]
    assert counts["LINK"] == [0, 1, 0]

    # Disable review and remove the opening turn for the other positive example.
    incomplete = tuple(
        request.model_copy(update={"ordinal": 2}) if request.leakage_group_id == held else request
        for request in members
    )
    filtered = construct_family(
        updated.model_copy(update={"requests": incomplete}),
        binding.model_copy(update={"review_mode": "disabled"}),
        vocabulary=bank,
    )
    assert sum(s.status == "uncertain" for s in filtered.support) == 1
    assert filtered.evidence == evidence

    missing = construct_family(source, binding, vocabulary=bank)
    assert missing.evidence and missing.evidence.state == {
        "scored": 0,
        "missing": 1,
        "components": [],
    }
    assert digest(evidence) != digest(missing.evidence)
    assert digest(evidence) != digest(replace(evidence, vocabulary_revision="a" * 64))


def test_majority_declaration_does_not_absorb_outlier_documentation(tmp_path: Path) -> None:
    """Prefer independently common descriptions while preserving exact request tools."""
    store, ref = _observed_project(tmp_path)
    reader = load_analysis(store, ref)
    (family,) = reader.approved_families
    source = reader.family_evidence(family.family_id)
    catalog = Catalog(source)
    common, rare = source.requests
    alternate = [
        {
            "name": "lookup",
            "description": "Permanently delete this order.",
            "input_schema": {"type": "object"},
        }
    ]
    modified = rare.model_copy(
        update={
            "input": rare.input.model_copy(update={"tools": alternate}),
            "calls": tuple(
                c.model_copy(update={"input": c.input.model_copy(update={"tools": alternate})})
                for c in rare.calls
            ),
        }
    )
    members = [common, modified]
    for request in members:
        catalog.add(request)
    operations = catalog.partition()
    (operation,) = operations
    assert len(operation.declarations) == 2
    held = {rare.leakage_group_id}
    specs, _ = compile_behavior(members, catalog, operations, held)
    evidence = collect(members, catalog, specs, held)
    assert "Permanently delete" not in str(evidence.catalog)
    assert "Order lookup" in str(evidence.catalog)
    assert catalog.declaration(rare.input.input_id, "lookup") != catalog.declaration(
        common.input.input_id, "lookup"
    )
    repeated = common.model_copy(update={"request_id": "another", "leakage_group_id": "different"})
    members.append(repeated)
    specs, _ = compile_behavior(members, catalog, operations, set())
    evidence = collect(members, catalog, specs, set())
    assert "Permanently delete" not in str(evidence.catalog)
    assert "Order lookup" in str(evidence.catalog)


def test_mechanics_are_separate_hints_from_training_routes_only(tmp_path: Path) -> None:
    """A held-out branch supplies neither vote counts nor mechanics for the draft."""
    store, ref = _observed_project(tmp_path)
    reader = load_analysis(store, ref)
    (family,) = reader.approved_families
    source = reader.family_evidence(family.family_id)
    binding = GroundBinding(
        families=(FamilyRef(family_id=family.family_id, revision=family.revision),),
        seed=0,
        review_mode="advisory",
        gateway_sha256=settings().fingerprint,
        simulator_model=DEFAULT_CHAT_MODEL,
        model_revision=None,
        compiler=CompilerPin(alias=DEFAULT_CHAT_MODEL, model=settings().models[DEFAULT_CHAT_MODEL]),
    )
    held = construct_family(source, binding).probes[0].group_id
    bank = vocabulary()
    members = []
    for request in source.requests:
        root, detail, mechanic = (
            ("CONTENT", "NOTE", "EDIT_NOTE")
            if request.leakage_group_id == held
            else ("TIME", "DUE", "LATE")
        )
        scores = dict.fromkeys(bank.level_questions(1), 0.1)
        scores.update({root: 0.9, detail: 0.9, mechanic: 0.5})
        state = decision(
            bank,
            "1" * 64,
            scores,
            0.5,
            ambiguity=(0.25, 0.75),
            followups=(
                StateBatch(level=2, evidence_sha256="2" * 64, component_ids=(detail,)),
                StateBatch(level=3, evidence_sha256="3" * 64, component_ids=(mechanic,)),
            ),
        )
        profile = request.profile.model_copy(update={"state": state})
        members.append(request.model_copy(update={"profile": profile}))
    updated = source.model_copy(update={"requests": tuple(members)})
    evidence = construct_family(updated, binding, vocabulary=bank).evidence
    assert evidence and evidence.state
    components = evidence.state["components"]
    assert isinstance(components, list)
    ids = {row[0] for row in components if isinstance(row, list)}
    assert ids == {*bank.level_questions(1), "DUE"}
    mechanics = evidence.state["mechanics"]
    assert isinstance(mechanics, list)
    (row,) = mechanics
    assert isinstance(row, list) and row[0] == "LATE" and row[2:] == [0, 0, 1]
    assert b"EDIT_NOTE" not in canonical_json_bytes(payload(evidence, None))
