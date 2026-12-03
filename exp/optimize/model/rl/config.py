# Copyright (c) 2026 Experiential Labs. All rights reserved.
"""Immutable, hash-addressed configuration shared by every process in a run."""

import hashlib
import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

MILES_COMMIT = "8e419cc739fb09b5f21085aeacc7f6fd951084e1"
CONFIG_ENV = "EXP_RL_CONFIG"


class Algorithm(BaseModel):
    """The SDPO mathematical contract, independent of the dataset or launcher."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    teacher_update_rate: float = Field(default=0.01, ge=0, le=1)
    alpha: float = Field(default=0.5, ge=0, le=1)
    temperature: float = Field(default=0.7, gt=0)
    top_k: int | None = Field(default=None, ge=1)
    add_tail: bool = True
    is_clip: float | None = Field(default=None, gt=0)
    reduction: Literal["sequence_mean", "token_mean"] = "token_mean"
    max_teacher_cache_bytes: int = Field(default=64 * 1024**3, gt=0)
    projection_chunk_size: int = Field(default=128, ge=1, le=512)


class RunConfig(BaseModel):
    """One reviewable native Miles run, with explicit model and dataset identity."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    schema_version: Literal[1] = 1
    recipe: Literal["sdpo", "dapo"] = "sdpo"
    group_size: int = Field(default=4, ge=2)
    overlong_buffer_fraction: float = Field(default=0.25, gt=0, le=1)
    overlong_penalty: float = Field(default=1.0, ge=0)
    algorithm: Algorithm = Algorithm(top_k=100, is_clip=2.0)
    model_id: str = "Qwen/Qwen3.5-9B"
    model_revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    model_type: Literal["qwen3.5-9B"] = "qwen3.5-9B"
    model_path: Path
    dataset_path: Path
    dataset_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    output_dir: Path
    optimizer_steps: int = Field(default=50, ge=1)
    batch_size: int = Field(default=64, ge=1)
    lora_rank: int = Field(default=128, ge=1, le=256)
    lora_alpha: int = Field(default=256, ge=1)
    enable_thinking: bool = True
    learning_rate: float = Field(default=5e-6, gt=0)
    min_learning_rate: float = Field(default=5e-6, ge=0)
    warmup_steps: int = Field(default=5, ge=0)
    weight_decay: float = Field(default=0.01, ge=0)
    beta1: float = Field(default=0.9, ge=0, lt=1)
    beta2: float = Field(default=0.95, ge=0, lt=1)
    adam_epsilon: float = Field(default=1e-8, gt=0)
    gradient_clip: float = Field(default=1.0, gt=0)
    max_student_input_tokens: int = Field(default=8192, ge=1)
    max_teacher_input_tokens: int = Field(default=12288, ge=1)
    max_output_tokens: int = Field(default=2048, ge=1)
    checkpoint_interval: int = Field(default=5, ge=1)
    seed: int = Field(default=20261115, ge=0)

    @model_validator(mode="after")
    def validate_schedule(self) -> "RunConfig":
        """Refuse a warmup or learning-rate schedule with no valid training interval."""
        if self.recipe == "dapo" and self.batch_size % self.group_size:
            raise ValueError("DAPO batch_size must be a multiple of group_size")
        if self.warmup_steps >= self.optimizer_steps:
            raise ValueError("warmup_steps must be smaller than optimizer_steps")
        if self.min_learning_rate != self.learning_rate:
            raise ValueError(
                "Constant scheduling requires min_learning_rate equal to learning_rate"
            )
        return self

    @property
    def digest(self) -> str:
        """Hash the complete normalized specification for approval and resume."""
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()


@lru_cache(maxsize=1)
def load_config() -> RunConfig:
    """Read the immutable per-run specification once in each Miles process."""
    return RunConfig.model_validate_json(Path(os.environ[CONFIG_ENV]).read_text())
