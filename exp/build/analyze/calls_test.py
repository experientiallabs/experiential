"""Exercise embedding receipts and parallel access."""

from pathlib import Path

import pytest

from exp.build.analyze.calls import BoundModels, model_pins, progress
from exp.build.analyze.contracts import AnalysisBinding
from exp.build.analyze.tests.support import KEY_ENV, FixtureGateway, fixed_input, prepared_project
from exp.build.base.parallel import ordered_map
from exp.runtime.models.gateway import GatewaySession


def test_parallel_equal_prompts_share_one_paid_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reserve and retain only one embedding when parallel consumers ask for it."""
    store, ref = prepared_project(tmp_path)
    options = fixed_input()
    pins = model_pins(options)
    assert set(pins) == {"tools.embed"}
    binding = AnalysisBinding(
        upstream=ref,
        producer="test",
        gateway_sha256=options.gateway.fingerprint,
        policy=options.policy,
        models=pins,
    )
    gateway = FixtureGateway()
    monkeypatch.setenv(KEY_ENV, "fixture")
    with GatewaySession(
        options.gateway,
        ledger=tmp_path / "cost.db",
        max_usd=1,
        artifacts=store.artifacts,
        transport=gateway,
    ) as session:
        models = BoundModels(binding, store=store, operation="operation", session=session)
        vectors = list(ordered_map(range(16), lambda _: models.embed("lookup")))
    assert all(v == vectors[0] for v in vectors)
    assert gateway.history == ["embed"]
    assert progress(store, "operation") == ({"tools.embed": 1}, {})
