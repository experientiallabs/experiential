"""Test the runtime text boundary and bounded compiler inputs."""

import pytest

from exp.build.analyze.tests.support import fixed_input
from exp.build.base.contracts import DEFAULT_CHAT_MODEL
from exp.build.ground.world.context import digest, fit, instructions, payload, render
from exp.build.ground.world.contracts import WorldModel
from exp.build.ground.world.contracts_test import proposal
from exp.build.ground.world.evidence import Evidence


def test_world_text_and_draft_review_inputs_are_scoped() -> None:
    """Only the revision sees the additional action sequences."""
    model = WorldModel.model_validate(proposal())
    evidence = Evidence([{"id": 1, "groups": 1}], [[[1, -1], 1]])
    first = payload(evidence, None)
    assert set(first) == {"catalog"}
    revision = payload(evidence, model)
    assert revision["sequences"] == evidence.sequences
    assert revision["proposal"] == model.model_dump(mode="json")
    assert model.transitions[0].text in str(revision)
    text = render(model, evidence)
    assert "Sessions (conditional, assumed)" in text and "Session revocation policy" in text
    with pytest.raises(ValueError, match="unknown operation"):
        render(model, Evidence([], []))
    with pytest.raises(ValueError, match="unknown operation"):
        render(model, Evidence([{"id": 2}], []))
    assert "A failed lookup does not establish absence" in text
    assert model.observations[0].text in text
    assert all(field in text for field in model.initialization[0].model_dump().values())
    assert "conditional" in text and "core" in text


@pytest.mark.parametrize("revision", [True, False])
def test_both_passes_omit_conflicting_examples_without_dropping_rare_ones(revision: bool) -> None:
    """The omission policy also applies to repairs and requests added during critique."""
    for repair in (True, False):
        prompt = instructions(revision=revision, repair=repair)
        assert "ignore the entire example" in prompt
        assert "rare but compatible" in prompt
        assert "Do not cite the conflicting operation" in prompt
        assert "special operation" in prompt
        assert "exception" in prompt and "placeholder" in prompt and "limit" in prompt


def test_preflight_fits_both_calls_or_requires_a_larger_compiler() -> None:
    """Do not authorize a plan with incomplete operation coverage."""
    evidence = Evidence([{"id": 1, "arguments": ["field"] * 8000}, {"id": 2}], [])
    config = fixed_input()
    model = config.gateway.models[DEFAULT_CHAT_MODEL].model_copy(update={"context_tokens": 8192})
    compact = fit(evidence, model)
    assert compact.catalog == [{"id": 1}, {"id": 2}]
    with pytest.raises(ValueError, match="context"):
        fit(Evidence([{"id": 1}], [], {"components": ["field"] * 8000}), model)
    with pytest.raises(ValueError, match="context"):
        fit(evidence, model.model_copy(update={"context_tokens": 2048}))


def test_corroborated_draft_can_consider_rare_workflows_at_revision() -> None:
    """Keep original citation numbers and challenge the draft with less supported cases."""
    rare = {"id": 1, "groups": 1}
    common = {"id": 2, "groups": 5}
    unused = {"id": 3, "groups": 0}
    evidence = Evidence([rare, common, unused], [[[1, 2], 1]], {"scored": 6})
    assert payload(evidence, None) == {"catalog": [common], "state": {"scored": 6}}
    assert evidence.for_draft().sequences == []
    assert Evidence([rare, unused], []).for_draft().catalog == [rare]
    assert Evidence([unused], []).for_draft().catalog == [unused]
    model = WorldModel.model_validate(proposal())
    with pytest.raises(ValueError, match="unknown operation"):
        render(model, evidence.for_draft())
    assert model.components[0].text in render(model, evidence)
    revised = payload(evidence, model)
    assert revised["catalog"] == [rare, common, unused]
    assert revised["sequences"] == evidence.sequences
    changed = Evidence([{"id": 1, "groups": 0}, common, unused], evidence.sequences, evidence.state)
    assert payload(changed, None) == payload(evidence, None)
    assert digest(changed) != digest(evidence)
