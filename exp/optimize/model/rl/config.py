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
TOKEN_ALIGNMENT = 128


class Algorithm(BaseModel):
    """The SDPO mathematical contract, independent of the dataset or launcher.

    Attributes:
        teacher_update_rate: Fraction of the post-step adapter mixed into the EMA teacher, from
            zero (fixed) to one (copy), default 0.01.
        alpha: Divergence weight, default 0.5. Zero selects forward KL, one selects reverse KL,
            and interior values select generalized Jensen-Shannon divergence.
        temperature: Positive sampling and distillation temperature, default 0.7.
        top_k: Number of student-selected vocabulary entries to compare, or None for the full
            vocabulary.
        add_tail: Include residual probability mass in top-k comparisons, enabled by default.
        is_clip: Optional positive upper bound on the detached behavior importance ratio.
        reduction: Weight every response token equally by default, or weight each sequence equally.
        max_teacher_cache_bytes: Positive bound on cached teacher hidden states, default 64 GiB.
        projection_chunk_size: Vocabulary projection processes 1 to 512 response positions at
            once, default 128.
    """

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


class LiveSettings(BaseModel):
    """Limits for the persistent replay buffer and the local learning endpoint.

    Attributes:
        model_alias: Model name advertised to agent clients.
        port: Authenticated loopback port inside the training pod.
        capacity: Maximum number of retained request captures and eligible observations.
        max_reuse: Maximum times a feedback observation can contribute to training.
        max_age_steps: Maximum difference between the serving and behavior policy steps.
        retention_seconds: Maximum time to keep an unselected capture available for feedback.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")
    model_alias: str = Field(default="claas", pattern=r"^[A-Za-z0-9._-]{1,128}$")
    port: int = Field(default=8100, ge=1024, le=65535)
    capacity: int = Field(default=512, ge=1, le=100000)
    max_reuse: int = Field(default=4, ge=1, le=100)
    max_age_steps: int = Field(default=5, ge=0, le=1000)
    retention_seconds: int = Field(default=86400, ge=1, le=2592000)


class RunConfig(BaseModel):
    """One reviewable native Miles run, with explicit model and dataset identity.

    Attributes:
        schema_version: Wire schema version, currently 1.
        recipe: Training recipe selector. The default is SDPO.
        group_size: DAPO attempts required per shared prompt, at least two, default four.
        overlong_buffer_fraction: Fraction of output budget where DAPO's length penalty ramps up,
            default 0.25.
        overlong_penalty: Nonnegative maximum DAPO length penalty, default one.
        algorithm: SDPO objective, with top-k 100 and importance clipping at two by default.
        model_id: Hugging Face model repository, default Qwen/Qwen3.5-9B.
        model_revision: Immutable 40-character snapshot commit shared by serving and training.
        model_type: Miles architecture preset, currently qwen3.5-9B.
        model_path: Local Hugging Face cache snapshot directory for that exact revision.
        dataset_path: Path to the trace JSONL for a batch recipe.
        dataset_sha256: SHA-256 of the exact batch dataset bytes.
        live: Bounds and endpoint settings required for the continual recipe.
        output_dir: Durable per-run workspace for frozen configuration and checkpoints.
        optimizer_steps: Number of successful optimizer updates requested, at least one, default 50.
        batch_size: Samples per optimizer step, default 64. Must divide evenly into DAPO groups.
        lora_rank: Adapter rank from 1 to 256, default 128.
        lora_alpha: Positive LoRA scaling numerator, default 256.
        enable_thinking: Enable the native chat template's thinking mode, true by default.
        learning_rate: Positive Adam learning rate, default 5e-6.
        min_learning_rate: Minimum learning rate, equal to learning_rate for constant scheduling.
        warmup_steps: Initial warmup updates, default five and strictly below optimizer_steps.
        weight_decay: Nonnegative decoupled weight decay, default 0.01.
        beta1: Adam first-moment decay in [0, 1), default 0.9.
        beta2: Adam second-moment decay in [0, 1), default 0.95.
        adam_epsilon: Positive Adam denominator offset, default 1e-8.
        gradient_clip: Positive gradient norm limit, default one.
        max_student_input_tokens: Maximum deployment-visible prompt length, default 8192 tokens.
        max_teacher_input_tokens: Maximum feedback-conditioned prompt length, default 12288 tokens.
        max_output_tokens: Maximum response length, default 2048 tokens.
        checkpoint_interval: Positive number of training steps between native saves, default five.
        seed: Nonnegative selection and training seed, default 20261115.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    schema_version: Literal[1] = 1
    recipe: Literal["sdpo", "dapo", "claas"] = "sdpo"
    group_size: int = Field(default=4, ge=2)
    overlong_buffer_fraction: float = Field(default=0.25, gt=0, le=1)
    overlong_penalty: float = Field(default=1.0, ge=0)
    algorithm: Algorithm = Algorithm(top_k=100, is_clip=2.0)
    model_id: str = "Qwen/Qwen3.5-9B"
    model_revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    model_type: Literal["qwen3.5-9B"] = "qwen3.5-9B"
    model_path: Path
    dataset_path: Path | None = None
    dataset_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    live: LiveSettings | None = None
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
        if self.recipe == "claas":
            if (
                self.dataset_path is not None
                or self.dataset_sha256 is not None
                or self.live is None
            ):
                raise ValueError("Set live limits for CLaaS and omit the batch dataset")
            if self.live.capacity < self.batch_size or self.checkpoint_interval != 1:
                raise ValueError("CLaaS needs capacity for a full batch and checkpoint_interval=1")
        elif self.live is not None or self.dataset_path is None or self.dataset_sha256 is None:
            raise ValueError(
                "A batch recipe requires a dataset path and SHA256 and no live settings"
            )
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
    def training_sequence_length(self) -> int:
        """Fit the longest allowed student or teacher sequence after native BSHD padding."""
        longest = max(self.max_student_input_tokens, self.max_teacher_input_tokens)
        length = longest + self.max_output_tokens
        return length + (-length % TOKEN_ALIGNMENT)

    @property
    def digest(self) -> str:
        """Hash the complete normalized specification for approval and resume."""
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()


@lru_cache(maxsize=1)
def load_config() -> RunConfig:
    """Read the immutable per-run specification once in each Miles process."""
    return RunConfig.model_validate_json(Path(os.environ[CONFIG_ENV]).read_text())
