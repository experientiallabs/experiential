"""Read official Harbor reward receipts without executing a model."""

from pathlib import Path

import pytest

from exp.runtime.harbor.runner import _result


@pytest.mark.parametrize(
    ("raw", "status"),
    [
        ('{"reward":0.4}', "scored"),
        ('{"reward":false}', "error"),
        ('{"scored":0}', "unscored"),
        ('{"reward":2}', "error"),
        ("null", "unscored"),
    ],
)
def test_parse_original_reward(tmp_path: Path, raw: str, status: str) -> None:
    """No infra failure or unavailable verifier may be turned into a numeric zero."""
    path = tmp_path / "result.json"
    path.write_text('{"verifier_result":{"rewards":' + raw + "}}")
    result = _result(path)
    assert result.status == status
    if status == "scored":
        assert result.reward == 0.4 and result.passed is False
    else:
        assert result.reward is None
