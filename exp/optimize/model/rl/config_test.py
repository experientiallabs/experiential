# Copyright (c) 2026 Experiential Labs. All rights reserved.
"""Configuration identity and admission invariants."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from exp.optimize.model.rl.config import Algorithm, RunConfig


@pytest.fixture
def config(tmp_path: Path) -> RunConfig:
    """Return a local synthetic run that has no launch authorization."""
    return RunConfig(
        model_revision="a" * 40,
        model_path=tmp_path / "model",
        dataset_path=tmp_path / "data.jsonl",
        dataset_sha256="b" * 64,
        output_dir=tmp_path / "output",
        optimizer_steps=2,
        warmup_steps=0,
        batch_size=2,
    )


def test_config_identity_covers_teacher_and_training(config: RunConfig) -> None:
    """Changing the method or training budget must invalidate approval and resume."""
    assert RunConfig.model_validate_json(config.model_dump_json()).digest == config.digest
    assert config.model_copy(update={"batch_size": 4}).digest != config.digest
    changed = config.model_copy(update={"algorithm": Algorithm(teacher_update_rate=0.01)})
    assert changed.digest != config.digest
    assert config.model_copy(update={"enable_thinking": False}).digest != config.digest


@pytest.mark.parametrize(
    "values", [{"alpha": -0.1}, {"temperature": 0}, {"top_k": 0}, {"alpha": float("nan")}]
)
def test_invalid_algorithm_fails(values: dict[str, float]) -> None:
    """Reject invalid or non-finite loss settings before a run starts."""
    with pytest.raises(ValidationError):
        Algorithm.model_validate(values)
