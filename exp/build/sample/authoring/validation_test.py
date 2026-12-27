"""Ensure unoffered evidence, missing placeholders and arbitrary scoring fail closed."""

from dataclasses import replace

import pytest

from exp.build.analyze.tests.support import tool
from exp.build.sample.authoring.context import Packet
from exp.build.sample.authoring.contracts_test import proposal
from exp.build.sample.authoring.evidence import Inventory
from exp.build.sample.authoring.validation import validate
from exp.build.sample.contracts import ActorDefinition
from exp.build.sample.ordering_test import candidate


def test_only_text_answers_can_omit_starting_facts() -> None:
    """A response-only task still needs its slots and checks, and actions still need facts."""
    actor = ActorDefinition(
        request="Describe order 42.",
        messages=({"role": "user", "content": "Describe order 42."},),
        tools=(),
    )
    packet = Packet(candidate(1), actor, Inventory(), {"reads": {}}, 0, None, 0, 0)
    decision = proposal()
    assert decision.task
    task = decision.task.model_copy(update={"bindings": ()})
    answer = decision.model_copy(update={"task": task})
    validate(answer, packet)
    with pytest.raises(ValueError, match="slot"):
        validate(answer, replace(packet, slots=1))
    with pytest.raises(ValueError, match="starting facts"):
        validate(answer, replace(packet, actions=1))
    with pytest.raises(ValueError, match="starting facts"):
        validate(answer, replace(packet, actor=actor.model_copy(update={"tools": (tool(),)})))
    with pytest.raises(ValueError, match="outcome"):
        no_outcome = task.model_copy(update={"checks": task.checks[1:]})
        validate(decision.model_copy(update={"task": no_outcome}), packet)


def test_reject_out_of_scope_and_irreproducible_grades() -> None:
    """A model may only cite offered sources and cannot omit a Ground obligation."""
    packet = Packet(candidate(1), None, Inventory(), {"reads": {}}, 0, None, 0, 0)
    response = proposal()
    assert response.task
    validate(response, packet)
    with pytest.raises(ValueError, match="source IDs"):
        validate(proposal("E8"), packet)
    with pytest.raises(ValueError, match="slot"):
        validate(response, replace(packet, slots=1))
    veto = response.task.checks[-1]
    only = response.task.model_copy(update={"checks": (veto,)})
    with pytest.raises(ValueError, match="outcome"):
        validate(response.model_copy(update={"task": only}), packet)


def test_zero_point_constraints_are_vetoes_and_missing_slots_fail() -> None:
    """Only explicit constraints with source support may carry zero points."""
    packet = Packet(candidate(1), None, Inventory(), {"reads": {}}, 0, None, 0, 0)
    response = proposal()
    assert response.task
    first, second, ban = response.task.checks
    constraint = ban.model_copy(update={"category": "constraint"})
    assert constraint.critical
    altered = response.task.model_copy(update={"checks": (first, second, constraint)})
    validate(response.model_copy(update={"task": altered}), packet)
    bad = altered.model_copy(update={"checks": (first, second.model_copy(update={"weight": 0}))})
    with pytest.raises(ValueError, match="positive"):
        validate(response.model_copy(update={"task": bad}), packet)
