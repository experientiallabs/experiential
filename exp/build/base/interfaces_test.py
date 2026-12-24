"""The build runner and shared contracts can load independently of the concrete stages."""

import subprocess
import sys


def test_runner_and_contract_imports_are_independent() -> None:
    """Check the real import graph in a process with no stage packages already loaded."""
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys

import exp.build.base.interfaces
import exp.build.pipeline

unexpected = sorted(
    module for module in sys.modules
    if module.startswith("exp.build.")
    and module != "exp.build.pipeline"
    and module != "exp.build.base"
    and not module.startswith("exp.build.base.")
)
assert not unexpected, unexpected
""",
        ],
        check=True,
        timeout=30,
    )
