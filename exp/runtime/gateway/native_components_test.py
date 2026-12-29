"""Unit tests for native gateway component contracts."""

import subprocess
import sys


def test_component_contracts_load_without_gateway_implementations() -> None:
    """Check the standalone gateway contracts in a fresh interpreter."""
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys

import exp.runtime.gateway.native_components

implementations = {
    "exp.runtime.gateway.batch",
    "exp.runtime.gateway.group_commit",
    "exp.runtime.gateway.ledger",
    "exp.runtime.gateway.lifecycle",
    "exp.runtime.gateway.routing",
    "exp.runtime.gateway.sqlite",
    "exp.runtime.gateway.video.sqlite_store",
    "exp.runtime.models.registry",
}
loaded = implementations.intersection(sys.modules)
assert not loaded, sorted(loaded)
""",
        ],
        check=True,
        timeout=30,
    )
