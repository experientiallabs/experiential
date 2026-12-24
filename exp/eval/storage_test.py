"""Private run directories refuse collisions and damaged evidence."""

from pathlib import Path

import pytest

from exp.eval.storage import publish, verified_bytes, workspace


def test_output_ownership(tmp_path: Path) -> None:
    """Prevent replacing a previous run or publishing over unrelated data."""
    folder = tmp_path / "run"
    with workspace(folder, "one"):
        publish(folder, {"data.json": b"ok"})
    assert verified_bytes(folder, ("data.json",))["data.json"] == b"ok"
    with pytest.raises(ValueError, match="differs"), workspace(folder, "two"):
        pytest.fail("different inputs acquired workspace")
    (folder / "data.json").write_text("changed")
    with pytest.raises(ValueError, match="changed"):
        verified_bytes(folder, ("data.json",))
    with workspace(folder, "one"), pytest.raises(ValueError, match="differs"):
        publish(folder, {"data.json": b"ok"})
