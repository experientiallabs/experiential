"""The control store contract can be implemented without the SQLite adapter."""

import subprocess
import sys


def test_control_store_contract_and_errors_load_without_sqlite_adapter() -> None:
    """Check the import graph in a process where pytest has loaded no gateway modules."""
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys

from exp.runtime.gateway.interfaces import GatewayControlStore
from exp.runtime.gateway.store_errors import GatewayStoreError, InvalidVirtualKeyError

assert issubclass(InvalidVirtualKeyError, GatewayStoreError)
assert "exp.runtime.gateway.sqlite" not in sys.modules
""",
        ],
        check=True,
        timeout=30,
    )
