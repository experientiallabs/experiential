"""Native recipe selection, distinct probability conventions, and complete restart state."""

import json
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
        physical = actor / ".adapter.0123456789abcdef"
        shards = physical / "adapter_state"
        shards.mkdir(parents=True)
        (actor / "adapter").symlink_to(physical.name)
        (physical / "adapter_parametrization.json").write_text("{}")
        (physical / "training_state.json").write_text(
            json.dumps(
                {
                    "iteration": step,
                    "first_rollout": 0,
                    "opt_param_scheduler": {"num_steps": step + 1},
                }
            )
        )
        (shards / ".metadata").write_bytes(b"metadata")
        (shards / "__0_0.distcp").write_bytes(b"state")
        data = root / "rollout" / str(step) / "data_source"
        data.mkdir(parents=True)
        (data / "dataset.sha256").write_text(cfg.digest)
        executor = data.parent / "executor"
        executor.mkdir()
        (executor / "state.pt").write_bytes(b"executor")
    (root / "iter_0000004" / "sdpo.pt").touch()
    assert find_resume_step(cfg) == 4
    arguments = native_arguments(cfg, 4)
    assert arguments[arguments.index("--start-rollout-id") + 1] == "5"
    (root / "iter_0000009" / "sdpo.pt").touch()
    assert find_resume_step(cfg) == 9
    executor_state = root / "rollout/9/executor/state.pt"
    executor_state.unlink()
    assert find_resume_step(cfg) == 4
    executor_state.write_bytes(b"executor")
    (root / "iter_0000009" / "adapter" / "adapter_state" / "__0_0.distcp").unlink()
    assert find_resume_step(cfg) == 4
    adapter = root / "iter_0000004" / "adapter"
    (adapter / "training_state.json").unlink()
    for obsolete in ("adapter_megatron_rank0.pt", "training_state_rank0.pt"):
        (adapter / obsolete).write_bytes(b"old-format")
    assert find_resume_step(cfg) is None


def test_non_aligned_training_budget_includes_both_views(tmp_path: Path) -> None:
    """Each full-length input must still fit after adding the response and native padding."""
    for student_limit, teacher_limit in [(200, 256), (256, 200)]:
        cfg = config(tmp_path).model_copy(
            update={
                "max_student_input_tokens": student_limit,
                "max_teacher_input_tokens": teacher_limit,
                "max_output_tokens": 1,
            }
        )
        args = native_arguments(cfg)
        assert args[args.index("--seq-length") + 1] == "384"
        assert args[args.index("--max-tokens-per-gpu") + 1] == "384"
        assert args[args.index("--data-pad-size-multiplier") + 1] == "128"
