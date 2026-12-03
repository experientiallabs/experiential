"""Execute an explicitly launched recipe inside its dedicated two-GPU Miles environment."""

import argparse
import os
import runpy
import shlex
import sys
from pathlib import Path

import ray  # ty: ignore[unresolved-import] -- supplied by the Miles image
from huggingface_hub import snapshot_download
from miles.utils.external_utils.model_args_utils import (  # ty: ignore[unresolved-import] -- supplied by the Miles image
    load_model_args,
)

from exp.common.core.locks import CoordinationLock
from exp.optimize.model.rl.config import CONFIG_ENV, RunConfig
from exp.optimize.model.rl.dapo import TraceDataset
from exp.optimize.model.rl.data import read_rows
from exp.optimize.model.rl.run import check_model_snapshot, find_resume_step, native_arguments


def start(cli: argparse.Namespace, config: RunConfig) -> None:
    """Own the persistent volume exclusively while preparing and running the native trainer."""
    recover = cli.resume or cli.resume_if_exists
    config.output_dir.mkdir(parents=True, exist_ok=True)
    with CoordinationLock(config.output_dir / ".trainer.lock", timeout=0):
        step = find_resume_step(config) if recover else None
        launch(cli, config, step)


def launch(cli: argparse.Namespace, config: RunConfig, step: int | None) -> None:
    """Launch from the exact model, dataset and optimizer state approved for this run."""
    arguments = native_arguments(config, step)
    if cli.expect_config_sha256 is not None and cli.expect_config_sha256 != config.digest:
        raise ValueError("Run configuration differs from the expected SHA256")
    if cli.resume and step is None:
        raise ValueError("No complete checkpoint exists to resume")
    if not (cli.resume or cli.resume_if_exists) and (config.output_dir / "checkpoints").exists():
        raise ValueError("Existing checkpoints require explicit --resume or a new output directory")
    os.environ[CONFIG_ENV] = str(cli.config.resolve())
    if config.recipe == "sdpo":
        read_rows(config)
    elif config.recipe == "dapo":
        TraceDataset(None)
    if cli.download_model:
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
