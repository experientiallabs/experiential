"""Enforce confidence and setup boundaries for generated simulator context."""

import pytest
from pydantic import ValidationError

from exp.build.ground.world.contracts import WorldModel
from exp.common.core.artifacts import JsonObject


def proposal() -> JsonObject:
    """Separate persistence, conditional state and visibility without supplying episode values."""
    return {
        "scope": "Customer accounts and independently revocable sessions.",
        "components": [
            {
                "name": "Accounts",
                "kind": "core",
                "text": "Account status persists. Login eligibility depends on current status.",
                "basis": "inferred",
                "ops": [1],
            },
            {
                "name": "Sessions",
                "kind": "conditional",
                "text": "An active session retains a reference to its account.",
                "basis": "assumed",
                "ops": [],
            },
        ],
        "transitions": [
            {
                "text": "A suspended account cannot start a new session.",
                "basis": "inferred",
                "ops": [1],
            }
        ],
        "observations": [
            {
                "text": "An account read reveals status but keeps session history private.",
                "basis": "inferred",
                "ops": [1],
            }
        ],
        "invariants": [
            {
                "text": "Do not assume suspension revokes existing sessions.",
                "basis": "assumed",
                "ops": [],
            }
        ],
        "initialization": [
            {
                "fact": "Prior active sessions",
                "when": "Checking an existing login",
                "depends_on": "Account identity and revocation policy",
                "unknown": "Leave validity unresolved",
            }
        ],
        "limits": ["Session revocation policy may vary."],
    }


@pytest.mark.parametrize(
    "change",
    [
        {"ops": [0]},
        {"ops": []},
        {"ops": [1, 1]},
        {"basis": "certain"},
        {"kind": "optional"},
        {"kind": "conditional"},
        {"name": " sessions "},
    ],
)
def test_invalid_components_are_rejected(change: JsonObject) -> None:
    """Require distinct anchors and names, a core and known confidence labels."""
    data = proposal()
    state = data["components"]
    assert isinstance(state, list) and isinstance(state[0], dict)
    state[0].update(change)
    with pytest.raises(ValidationError):
        WorldModel.model_validate(data)


@pytest.mark.parametrize("key", ["components", "transitions", "observations", "invariants"])
def test_generated_mechanics_cannot_claim_observation(key: str) -> None:
    """Even a correctly cited operation cannot prove an inferred effect."""
    data = proposal()
    claims = data[key]
    assert isinstance(claims, list) and isinstance(claims[0], dict)
    with pytest.raises(ValidationError, match="inferred.*assumed"):
        WorldModel.model_validate({**data, key: [{**claims[0], "basis": "observed", "ops": [1]}]})
    with pytest.raises(ValidationError):
        WorldModel.model_validate({**data, key: []})


@pytest.mark.parametrize("key", ["fact", "when", "depends_on", "unknown"])
def test_placeholder_must_explain_missing_facts_and_dependencies(key: str) -> None:
    """Require enough detail for later task binding, even for conditional components."""
    data = proposal()
    facts = data["initialization"]
    assert isinstance(facts, list) and isinstance(facts[0], dict)
    del facts[0][key]
    with pytest.raises(ValidationError, match=key):
        WorldModel.model_validate(data)


def test_assumptions_cannot_substitute_for_evidence() -> None:
    """Operation IDs can anchor a prior but cannot raise its confidence."""
    data = proposal()
    rules = data["invariants"]
    assert isinstance(rules, list) and isinstance(rules[0], dict)
    rules[0]["ops"] = [1]
    assert WorldModel.model_validate(data).invariants[0].basis == "assumed"
    with pytest.raises(ValidationError, match="Ground"):
        WorldModel.model_validate({**data, "transitions": rules})


def test_compound_transition_can_explain_what_remains_unchanged() -> None:
    """Permit a detailed mode distinction while bounding any single claim."""
    data = proposal()
    transitions = data["transitions"]
    assert isinstance(transitions, list) and isinstance(transitions[0], dict)
    transitions[0]["text"] = "Preserve the prior snapshot until publication. " * 10
    spec = WorldModel.model_validate(data)
    assert 360 < len(spec.transitions[0].text) <= 720
    transitions[0]["text"] = "x" * 721
    with pytest.raises(ValidationError):
        WorldModel.model_validate(data)
