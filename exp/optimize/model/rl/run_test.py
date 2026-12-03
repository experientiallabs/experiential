"""Native recipe selection, distinct probability conventions, and complete restart state."""

from pathlib import Path

from exp.optimize.model.rl.config import RunConfig
from exp.optimize.model.rl.run import find_resume_step, native_arguments


def config(tmp_path: Path) -> RunConfig:
    """Build a minimal immutable recipe using a temporary persistent volume."""
    return RunConfig(
        model_path=tmp_path,
        model_revision="a" * 40,
        dataset_path=tmp_path / "data",
        dataset_sha256="b" * 64,
        output_dir=tmp_path,
    )


def test_training_flags(tmp_path: Path) -> None:
    """Check the native topology, optimizer and recipe hook arguments."""
    sdpo = config(tmp_path)
    args = native_arguments(sdpo)
    assert "--custom-loss-function-path" in args and "--use-rollout-logprobs" in args
    assert args[args.index("--rollout-temperature") + 1] == "0.7"
    dapo = native_arguments(sdpo.model_copy(update={"recipe": "dapo"}))
    assert "--custom-loss-function-path" not in dapo and "--use-tis" in dapo
    assert dapo[dapo.index("--rollout-temperature") + 1] == "1.0"
    assert dapo[dapo.index("--rollout-batch-size") + 1] == "16"


def test_partial_checkpoint_is_never_restored(tmp_path: Path) -> None:
    """Resume only when the native, rollout and teacher saves agree."""
    cfg = config(tmp_path)
    root = tmp_path / "checkpoints"
    for step in [4, 9]:
        actor = root / f"iter_{step:07d}"
        (actor / "adapter").mkdir(parents=True)
        for name in ["adapter_megatron_rank0.pt", "training_state_rank0.pt"]:
            (actor / "adapter" / name).touch()
        data = root / "rollout" / str(step) / "data_source"
        data.mkdir(parents=True)
        (data / "dataset.sha256").write_text(cfg.digest)
    (root / "iter_0000004" / "sdpo.pt").touch()
    assert find_resume_step(cfg) == 4
    arguments = native_arguments(cfg, 4)
    assert arguments[arguments.index("--start-rollout-id") + 1] == "5"
