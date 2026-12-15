"""Validate complete trace groups and the policy gradient inputs Miles consumes."""

import hashlib
from pathlib import Path

import pytest
from pydantic import ValidationError

from exp.optimize.model.rl.config import CONFIG_ENV, RunConfig, load_config
from exp.optimize.model.rl.dapo import Attempt, TraceDataset, TraceGroup

REVISION = "a" * 40


def test_lengths_observations_and_shaped_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify token masks, overlength penalties and group-normalized advantages."""
    config_path = tmp_path / "run.json"
    good = Attempt(tokens=[6, 20, 9], loss_mask=[1, 0, 1], logprobs=[-0.3, 0, -0.2], reward=1.0)
    bad = good.model_copy(update={"truncated": True})
    group = TraceGroup(
        example_id="task", model_revision=REVISION, prompt_ids=[4], attempts=[good, bad]
    )
    flat = group.model_copy(update={"example_id": "flat", "attempts": [good, good]})
    data = tmp_path / "attempts.jsonl"
    data.write_text(group.model_dump_json() + "\n" + flat.model_dump_json() + "\n")
    config = RunConfig(
        recipe="dapo",
        model_revision=REVISION,
        model_path=tmp_path,
        dataset_path=data,
        dataset_sha256=hashlib.sha256(data.read_bytes()).hexdigest(),
        output_dir=tmp_path,
        batch_size=2,
        group_size=2,
        max_output_tokens=4,
    )
    config_path.write_text(config.model_dump_json())
    monkeypatch.setenv(CONFIG_ENV, str(config_path))
    load_config.cache_clear()
    try:
        source = TraceDataset(None)
        assert len(source.dataset) == 1
        assert source.dataset[0][1] == pytest.approx([1, -1], abs=3e-6)
        source.save(tmp_path / "saved")
        source.load(tmp_path / "saved")
        (tmp_path / "saved/dataset.sha256").write_text("different")
        with pytest.raises(ValueError, match="changed"):
            source.load(tmp_path / "saved")
        data.write_text(data.read_text() + "\n")
        with pytest.raises(ValueError, match="SHA256"):
            TraceDataset(None)
    finally:
        load_config.cache_clear()


def test_refuses_to_train_misaligned_probabilities() -> None:
    """Reject groups with missing or invalid behavior evidence."""
    with pytest.raises(ValidationError, match="same length"):
        Attempt(tokens=[2], loss_mask=[1], logprobs=[], reward=0)
    with pytest.raises(ValidationError, match="zero placeholder"):
        Attempt(tokens=[2, 3], loss_mask=[1, 0], logprobs=[-0.2, -0.4], reward=0)
