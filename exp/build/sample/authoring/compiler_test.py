"""Unknown outcomes cannot silently trigger paid retries."""

from pathlib import Path

import pytest

from exp.build.analyze.tests.support import KEY_ENV
from exp.build.sample.authoring.batch_test import project
from exp.build.sample.service import execute_sample, plan_sample
from exp.runtime.models.gateway import GatewayOutcomeUnknown
from exp.runtime.transport.contracts import ProviderTransportError
from exp.runtime.transport.scripted import ScriptedJsonTransport


def test_unresolved_charge_blocks_retry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Preserve the outstanding reservation across a transport failure."""
    store, ref, inputs = project(tmp_path)
    plan = plan_sample(store, ref, inputs)
    monkeypatch.setenv(KEY_ENV, "fixture")
    http = ScriptedJsonTransport([ProviderTransportError("interrupted")])
    with pytest.raises(GatewayOutcomeUnknown):
        execute_sample(store, ref, inputs, plan, transport=http)
    with pytest.raises(ValueError, match="Unsettled|Unresolved"):
        plan_sample(store, ref, inputs)
    assert len(http.requests) == 1
