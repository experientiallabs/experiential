# Copyright (c) 2026 Experiential Labs. All rights reserved.
"""Run a versioned Miles recipe from a trace dataset and an explicit configuration."""

import argparse
import json
import os
import runpy
import shlex
import sys
from pathlib import Path

from exp.optimize.model.rl.config import CONFIG_ENV, RunConfig

# Use Miles's canonical groups in both presets, including Qwen3.5 hybrid attention.
TARGET_MODULES = ["attn", "mlp"]
# SGLang reserves request bookkeeping tokens from the configured context limit.
SGLANG_CONTEXT_HEADROOM = 7


def native_arguments(config: RunConfig, resume_step: int | None = None) -> list[str]:
    """Translate the recipe to Miles flags without changing its training loop.

    The initial supported topology is one Megatron trainer and one SGLang
    rollout GPU. Each fresh random batch produces exactly one optimizer step.
    """
    hook = "exp.optimize.model.rl."
    options: dict[str, str | int | float] = {
        "hf-checkpoint": str(config.model_path),
        "megatron-to-hf-mode": "bridge",
        "actor-num-nodes": 1,
        "actor-num-gpus-per-node": 1,
        "rollout-num-gpus": 1,
        "rollout-num-gpus-per-engine": 1,
        "tensor-model-parallel-size": 1,
        "pipeline-model-parallel-size": 1,
        "context-parallel-size": 1,
        "micro-batch-size": 1,
        "qkv-format": "bshd",
        "seq-length": config.max_teacher_input_tokens + config.max_output_tokens,
        "lora-rank": config.lora_rank,
        "lora-alpha": config.lora_alpha,
        "lora-dropout": 0,
        "prompt-data": str(config.dataset_path),
        "num-rollout": config.optimizer_steps,
        "rollout-batch-size": config.batch_size,
        "over-sampling-batch-size": config.batch_size,
        "n-samples-per-prompt": 1,
        "global-batch-size": config.batch_size,
        "rollout-temperature": config.algorithm.temperature,
        "rollout-top-p": 1,
        "rollout-top-k": -1,
        "rollout-max-prompt-len": config.max_student_input_tokens,
        "rollout-max-response-len": config.max_output_tokens,
        "rollout-seed": config.seed,
        "seed": config.seed,
        "update-weights-interval": 1,
        "optimizer": "adam",
        "lr": config.learning_rate,
        "min-lr": config.min_learning_rate,
        "lr-decay-style": "constant",
        "lr-warmup-iters": config.warmup_steps,
        "lr-decay-iters": config.optimizer_steps,
        "weight-decay": config.weight_decay,
        "adam-beta1": config.beta1,
        "adam-beta2": config.beta2,
        "adam-eps": config.adam_epsilon,
        "clip-grad": config.gradient_clip,
        "attention-dropout": 0,
        "hidden-dropout": 0,
        "recompute-granularity": "full",
        "recompute-method": "uniform",
        "recompute-num-layers": 1,
        "max-tokens-per-gpu": config.max_teacher_input_tokens + config.max_output_tokens,
        "sglang-context-length": (
            config.max_student_input_tokens + config.max_output_tokens + SGLANG_CONTEXT_HEADROOM
        ),
        "sglang-dtype": "bfloat16",
        "sglang-max-lora-rank": config.lora_rank,
        "sglang-mem-fraction-static": 0.8,
        "sglang-max-running-requests": 32,
        "sglang-lora-backend": "triton",
        "sglang-decode-log-interval": 1000,
        "save": str(config.output_dir / "checkpoints"),
        "save-interval": config.checkpoint_interval,
    }
    if resume_step is not None:
        options.update(
            {
                "load": str(config.output_dir / "checkpoints"),
                "start-rollout-id": resume_step + 1,
                "lora-adapter-path": str(
                    config.output_dir / "checkpoints" / f"iter_{resume_step:07d}" / "adapter"
                ),
            }
        )
    if config.recipe == "dapo":
        options.update(
            {
                "rollout-function-path": "exp.optimize.model.rl.dapo.generate",
                "data-source-path": "exp.optimize.model.rl.dapo.DapoSource",
                "loss-type": "policy_loss",
                "advantage-estimator": "grpo",
                "rollout-batch-size": config.batch_size // config.group_size,
                "over-sampling-batch-size": config.batch_size // config.group_size,
                "n-samples-per-prompt": config.group_size,
                "custom-reward-post-process-path": hook + "dapo.rewards",
                "custom-megatron-before-train-step-hook-path": hook + "dapo.before_step",
                "rollout-temperature": 1.0,
                "eps-clip": 0.2,
                "eps-clip-high": 0.28,
                "tis-clip": 2.0,
                "tis-clip-low": 0.0,
            }
        )
    else:
        options.update(
            {
                "data-source-path": hook + "data.FeedbackDataSource",
                "rollout-function-path": hook + "rollout.generate_rollout",
                "custom-convert-samples-to-train-data-path": hook + "rollout.convert_samples",
                "custom-megatron-before-train-step-hook-path": hook + "runtime.before_train_step",
                "custom-megatron-post-save-hook-path": hook + "runtime.post_save",
                "custom-rm-path": hook + "rollout.reward_func",
                "loss-type": "custom_loss",
                "custom-loss-function-path": hook + "loss.loss_function",
            }
        )
    if config.recipe == "claas":
        assert config.live is not None
        for key in ("prompt-data", "rollout-function-path", "custom-rm-path"):
            del options[key]
        options.update(
            {
                "data-source-path": hook + "live.buffer.LiveDataSource",
                "custom-async-data-buffer-path": hook + "live.buffer.LiveBuffer",
                "async-unused-samples-handler": "drop",
                "use-session-server": "v1",
                "session-server-workers": 1,
                "tito-model": "default",
                "sglang-served-model-name": config.live.model_alias,
                "sglang-tool-call-parser": "qwen3_coder",
                "sglang-reasoning-parser": "qwen3",
                # The final drain stays available for inference after the last update.
                "num-rollout": config.optimizer_steps + 1,
            }
        )
    result = [part for key, value in options.items() for part in (f"--{key}", str(value))]
    result += ["--target-modules", ",".join(TARGET_MODULES)]
    result += [
        "--bf16",
        "--no-gradient-accumulation-fusion",
        "--lora-base-cpu-backup",
        "--use-checkpoint-opt-param-scheduler",
    ]
    if config.recipe == "claas":
        result.append("--fully-async")
    if config.recipe == "dapo":
        result.append("--use-tis")
    else:
        result.extend(["--disable-compute-advantages-and-returns", "--use-rollout-logprobs"])
    if config.recipe == "dapo" or config.algorithm.reduction == "token_mean":
        result.append("--calculate-per-token-loss")
    return result


def find_resume_step(config: RunConfig) -> int | None:
    """Select a checkpoint with native, teacher, and rollout state all present.

    A spot interruption between native adapter save and teacher save leaves an
    incomplete latest step. The selected adapter directory restores its own
    optimizer/scheduler state; --load retains the rollout checkpoint root.
    """
    root = config.output_dir / "checkpoints"
    for directory in sorted(root.glob("iter_[0-9]*"), reverse=True):
        step = int(directory.name.removeprefix("iter_"))
        cursor_file = root / "rollout" / str(step) / "data_source" / "dataset.sha256"
        if not cursor_file.is_file() or (
            config.recipe != "dapo" and not (directory / "sdpo.pt").is_file()
        ):
            continue
        if (
            config.recipe == "claas"
            and not (cursor_file.parent.parent / "generate_rollout" / "state.pt").is_file()
        ):
            continue
        if not all(
            (directory / "adapter" / name).is_file()
            for name in (
                "adapter_megatron_rank0.pt",
                "training_state_rank0.pt",
            )
        ):
            continue
        if cursor_file.read_text() != config.digest:
            raise ValueError("Checkpoint configuration differs from this run")
        return step
    return None


def check_model_snapshot(config: RunConfig) -> None:
    """Require the pinned HF cache snapshot, not an unversioned model directory."""
    path = config.model_path
    expected_repo = "models--" + config.model_id.replace("/", "--")
    if (
        path.name != config.model_revision
        or path.parent.name != "snapshots"
        or path.parent.parent.name != expected_repo
    ):
        raise ValueError(
            "model_path must be the pinned huggingface_hub.snapshot_download cache path"
        )
    if not (path / "config.json").is_file() or not (path / "tokenizer_config.json").is_file():
        raise ValueError("The pinned model snapshot is missing its config or tokenizer")
    if not list(path.glob("*.safetensors")):
        raise ValueError("The pinned model snapshot has no safetensors weights")


def main() -> None:
    """Describe the native configuration or start it when the caller selects --launch."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--miles-root", type=Path, default=Path("/root/miles"))
    parser.add_argument("--launch", action="store_true")
    parser.add_argument(
        "--expect-config-sha256", help="Optional digest of the normalized configuration"
    )
    recovery = parser.add_mutually_exclusive_group()
    recovery.add_argument("--resume", action="store_true")
    recovery.add_argument(
        "--resume-if-exists", action="store_true", help="Start or recover a continual service"
    )
    parser.add_argument(
        "--download-model", action="store_true", help="Fetch the pinned HF snapshot if needed"
    )
    cli = parser.parse_args()
    config = RunConfig.model_validate_json(cli.config.read_text())
    if cli.resume_if_exists and config.recipe != "claas":
        raise ValueError("Automatic recovery requires a continual recipe")
    recover = cli.resume or cli.resume_if_exists
    step = find_resume_step(config) if recover else None
    arguments = native_arguments(config, step)
    if not cli.launch:
        sys.stdout.write(
            json.dumps(
                {
                    "config_sha256": config.digest,
                    "resume_step": step,
                    "native_arguments": arguments,
                },
                indent=2,
            )
            + "\n"
        )
        return
    import fcntl

    config.output_dir.mkdir(parents=True, exist_ok=True)
    with (config.output_dir / ".trainer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        step = find_resume_step(config) if recover else None
        launch(cli, config, step)


def launch(cli: argparse.Namespace, config: RunConfig, step: int | None) -> None:
    """Start the pinned two-GPU trainer under exclusive ownership of its output volume."""
    arguments = native_arguments(config, step)
    if cli.expect_config_sha256 is not None and cli.expect_config_sha256 != config.digest:
        raise ValueError("Run configuration differs from the expected SHA256")
    if cli.resume and step is None:
        raise ValueError("No complete checkpoint exists to resume")
    if not (cli.resume or cli.resume_if_exists) and (config.output_dir / "checkpoints").exists():
        raise ValueError("Existing checkpoints require explicit --resume or a new output directory")
    os.environ[CONFIG_ENV] = str(cli.config.resolve())
    if config.recipe == "sdpo":
        from exp.optimize.model.rl.data import read_rows

        read_rows(config)
    elif config.recipe == "dapo":
        from exp.optimize.model.rl.dapo import DapoSource

        DapoSource(None)
    if cli.download_model:
        from huggingface_hub import snapshot_download

        snapshot = snapshot_download(
            config.model_id,
            revision=config.model_revision,
            cache_dir=config.model_path.parent.parent.parent,
        )
        if Path(snapshot).resolve() != config.model_path.resolve():
            raise ValueError("model_path must match the pinned Hugging Face cache snapshot")
    check_model_snapshot(config)
    for key in ("TMPDIR", "RAY_TMPDIR", "HF_HOME"):
        if path := os.environ.get(key):
            Path(path).mkdir(parents=True, exist_ok=True)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    frozen_config = config.output_dir / "approved-config.json"
    if (
        frozen_config.exists()
        and RunConfig.model_validate_json(frozen_config.read_text()) != config
    ):
        raise ValueError("Output directory belongs to a different approved configuration")
    temporary = frozen_config.with_suffix(".tmp")
    temporary.write_text(config.model_dump_json(indent=2))
    temporary.replace(frozen_config)
    os.environ[CONFIG_ENV] = str(frozen_config.resolve())
    os.environ["WANDB_MODE"] = "disabled"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["RAY_USAGE_STATS_ENABLED"] = "0"
    sys.path.insert(0, str(cli.miles_root))
    import ray  # ty: ignore[unresolved-import] -- supplied by the Miles image
    from miles.utils.external_utils.model_args_utils import (  # ty: ignore[unresolved-import] -- supplied by the Miles image
        load_model_args,
    )

    model_arguments = shlex.split(load_model_args(config.model_type))
    sys.argv = [str(cli.miles_root / "train_async.py"), *model_arguments, *arguments]
    if ray.is_initialized():
        raise ValueError("Launch SDPO in its own two-GPU job, outside an existing Ray session")
    inherited = {
        key: os.environ[key]
        for key in (
            CONFIG_ENV,
            "WANDB_MODE",
            "HF_HUB_DISABLE_TELEMETRY",
            "RAY_USAGE_STATS_ENABLED",
        )
    }
    if "EXP_CLAAS_KEYS_FILE" in os.environ:
        inherited["EXP_CLAAS_KEYS_FILE"] = os.environ["EXP_CLAAS_KEYS_FILE"]
    ray.init(num_gpus=2, include_dashboard=False, runtime_env={"env_vars": inherited})
    try:
        runpy.run_path(str(cli.miles_root / "train_async.py"), run_name="__main__")
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
