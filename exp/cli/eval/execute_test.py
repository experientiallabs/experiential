"""Consent and private error messages for evaluation commands."""

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from exp.cli.app import app
from exp.cli.eval import execute
from exp.cli.eval.app_test import _inputs


def test_consent_before_judge_credentials(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A costly remote judge displays the transmission and refuses unattended spending."""

    def refuse() -> None:
        """No credential reading during a rejected invocation."""
        pytest.fail("credential access before consent")

    monkeypatch.setattr(execute, "load_env_file", refuse)
    config = tmp_path / "gateway.json"
    config.write_text(
        json.dumps(
            {
                "models": {
                    "judge": {
                        "identity": "revision",
                        "kind": "chat",
                        "context_tokens": 1000000,
                        "max_output_tokens": 500,
                        "input_usd_per_million": 500,
                        "output_usd_per_million": 1000,
                    }
                }
            }
        )
    )
    args = [
        *_inputs(tmp_path),
        "--judge-model",
        "judge",
        "--gateway",
        str(config),
        "--root",
        str(tmp_path / "private"),
        "--out",
        str(tmp_path / "grade"),
    ]
    (tmp_path / "rubric.json").write_text(
        '{"checks":[{"check_id":"proof","label":"Valid","question":"Valid?"}]}'
    )
    runner = CliRunner()
    preview = runner.invoke(app, [*args, "--dry-run"])
    assert preview.exit_code == 0, preview.output
    assert "rubric" in preview.output and "Judge calls" in preview.output
    result = runner.invoke(app, args)
    assert result.exit_code != 0 and "--yes" in result.output, result.output
    assert not (tmp_path / "grade").exists()


def test_private_record_failure_does_not_echo_input(tmp_path: Path) -> None:
    """Invalid private data stays out of errors."""
    args = _inputs(tmp_path)
    (tmp_path / "input.json").write_text('{"rollout_id":"r","messages":[{"role":"private-value"}]}')
    result = CliRunner().invoke(app, [*args, "--dry-run"])
    assert result.exit_code == 2 and "private-value" not in result.output
