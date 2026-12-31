"""Test forecasts of distinct tool vectors and optional state scoring."""

from pathlib import Path

import pytest

from exp.build.analyze.service import plan_analyze
from exp.build.analyze.tests.support import fixed_input, prepared_project, state_input


def test_charge_only_declared_roles_and_real_inputs(tmp_path: Path) -> None:
    """Local diagnostics add no model work with or without state features."""
    store, ref = prepared_project(tmp_path)
    for config in (fixed_input(), state_input()):
        local = plan_analyze(store, ref, config)
        disabled = plan_analyze(store, ref, config.model_copy(update={"errors": "off"}))
        assert local.tools == local.eligible == 2
        assert local.estimates == disabled.estimates
        expected = {"tools.embed": 2}
        if config.state_enabled:
            expected["state.decide"] = 2
        assert {e.role: e.calls for e in local.estimates} == expected
        assert local.upper_bound_usd >= local.expected_cost_usd > 0
    assert not store.paths.runtime_directory.exists()


def test_too_small_embedding_window_blocks_before_dispatch(tmp_path: Path) -> None:
    """Fail the whole projection when even one declared tool is too large."""
    store, ref = prepared_project(tmp_path)
    inputs = fixed_input()
    model = inputs.gateway.models[inputs.embedding_model]
    inputs.gateway.models[inputs.embedding_model] = model.model_copy(update={"context_tokens": 3})
    with pytest.raises(ValueError, match="embedding capacity"):
        plan_analyze(store, ref, inputs)
    assert not store.paths.runtime_directory.exists()
