"""DAPO on grouped, rewarded traces with their original behavior probabilities."""

import math
import statistics
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, model_validator

from exp.optimize.model.rl.config import RunConfig, load_config
from exp.optimize.model.rl.data import RandomCursor, dataset_lines

Token = Annotated[int, Field(strict=True, ge=0)]


class Attempt(BaseModel):
    """One completion, including any interleaved tool observations.

    Attributes:
        tokens: Exact continuation tokens following the group's shared prompt.
        logprobs: Behavior log probability per position, zero for observations.
        loss_mask: One at sampled positions, zero for observations.
        reward: Outcome reported by the task verifier.
        truncated: Whether the episode exhausted its output budget.
    """

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    tokens: list[Token] = Field(min_length=1)
    logprobs: list[Annotated[float, Field(le=0)]]
    loss_mask: list[Literal[0, 1]]
    reward: float
    truncated: bool = False

    @model_validator(mode="after")
    def check_alignment(self) -> "Attempt":
        """Require an observed probability for each trainable position."""
        if len(self.tokens) != len(self.logprobs) or len(self.tokens) != len(self.loss_mask):
            raise ValueError("tokens, logprobs and loss_mask must have the same length")
        if not any(self.loss_mask):
            raise ValueError("An attempt needs at least one sampled token")
        if any(p != 0 for p, mask in zip(self.logprobs, self.loss_mask, strict=True) if not mask):
            raise ValueError("Use a zero placeholder logprob for tool and observation tokens")
        return self

    def shaped_reward(self, config: RunConfig) -> float:
        """Penalize truncated attempts and linearly shape the end of the output budget."""
        if self.truncated:
            return self.reward - config.overlong_penalty
        budget = config.max_output_tokens
        buffer = budget * config.overlong_buffer_fraction
        return self.reward - config.overlong_penalty * max(
            0.0, (sum(self.loss_mask) - (budget - buffer)) / buffer
        )


class TraceGroup(BaseModel):
    """Independent attempts at the same task from one tokenizer snapshot.

    Attributes:
        example_id: Unique group identity in the input dataset.
        model_revision: Immutable model/tokenizer snapshot used for capture.
        prompt_ids: Exact prompt token IDs shared by all attempts.
        attempts: Complete attempts including their verifier outcomes.
    """

    model_config = ConfigDict(extra="forbid", strict=True)
    example_id: str = Field(min_length=1)
    model_revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    prompt_ids: list[Token] = Field(min_length=1)
    attempts: list[Attempt] = Field(min_length=2)

    def advantages(self, config: RunConfig) -> list[float]:
        """Return population-standardized advantages, or an empty list for a flat group."""
        if self.model_revision != config.model_revision or len(self.attempts) != config.group_size:
            raise ValueError("Trace tokenizer revision or number of attempts differs from the run")
        if len(self.prompt_ids) > config.max_student_input_tokens or any(
            len(attempt.tokens) > config.max_output_tokens for attempt in self.attempts
        ):
            raise ValueError("Trace exceeds the configured prompt or continuation token budget")
        rewards = [attempt.shaped_reward(config) for attempt in self.attempts]
        if len(set(rewards)) == 1:
            return []
        mean, std = statistics.fmean(rewards), statistics.pstdev(rewards)
        result = [(reward - mean) / (std + 1e-6) for reward in rewards]
        if not all(map(math.isfinite, result)):
            raise ValueError("The shaped DAPO advantages are non-finite")
        return result


class DapoSource:
    """Select only informative groups from verified trace bytes, deterministically by update."""

    def __init__(self, args: object) -> None:
        """Validate all groups before selecting any batch."""
        del args
        self.config = load_config()
        groups = [TraceGroup.model_validate_json(line) for line in dataset_lines(self.config)]
        if len({g.example_id for g in groups}) != len(groups):
            raise ValueError("DAPO example IDs must be unique")
        self.dataset = [(g, a) for g in groups if (a := g.advantages(self.config))]
        if len(self.dataset) < self.config.batch_size // self.config.group_size:
            raise ValueError("Need at least one complete batch of informative DAPO groups")

    def batch(self, update: int) -> list[list[object]]:
        """Construct new Miles samples, preserving observed tokens, masks and probabilities."""
        from miles.utils.types import Sample  # ty: ignore[unresolved-import]

        count = self.config.batch_size // self.config.group_size
        cursor = RandomCursor(len(self.dataset), self.config.seed, update * count)
        batch = []
        for position, selected in enumerate(cursor.take(count), start=update * count):
            group, advantages = self.dataset[selected]
            samples = []
            for offset, (attempt, advantage) in enumerate(
                zip(group.attempts, advantages, strict=True)
            ):
                samples.append(
                    Sample(
                        index=position * self.config.group_size + offset,
                        group_index=position,
                        prompt=group.example_id,
                        tokens=[*group.prompt_ids, *attempt.tokens],
                        response_length=len(attempt.tokens),
                        rollout_log_probs=list(attempt.logprobs),
                        loss_mask=list(attempt.loss_mask),
                        reward=attempt.shaped_reward(self.config),
                        metadata={"dapo_advantage": advantage},
                        status=Sample.Status.TRUNCATED
                        if attempt.truncated
                        else Sample.Status.COMPLETED,
                    )
                )
            batch.append(samples)
        return batch

    def save(self, directory: Path) -> None:
        """Checkpoint the data and settings that define the schedule for each update."""
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "dataset.sha256").write_text(self.config.digest)

    def load(self, directory: Path) -> None:
        """Require the same schedule when resuming a native optimizer checkpoint."""
        if (directory / "dataset.sha256").read_text() != self.config.digest:
            raise ValueError("Dataset or settings changed since the checkpoint")

    def get_buffer_length(self) -> int:
        """Return the number of pending generation requests."""
        return 0


class ScoredSample(Protocol):
    """Fields consumed by the Miles reward postprocessor."""

    reward: float
    metadata: dict[str, float]


def rewards(args: object, samples: list[ScoredSample]) -> tuple[list[float], list[float]]:
    """Supply frozen group advantages while preserving the shaped verifier scores in metrics."""
    del args
    return [s.reward for s in samples], [s.metadata["dapo_advantage"] for s in samples]


def generate(
    args: object, rollout_id: int, data_source: DapoSource, evaluation: bool = False
) -> object:
    """Return a complete training batch to the native Miles rollout executor."""
    from miles.rollout.base_types import RolloutFnTrainOutput  # ty: ignore[unresolved-import]

    del args
    if evaluation:
        raise ValueError("Use a separate held-out dataset for evaluation")
    return RolloutFnTrainOutput(samples=data_source.batch(rollout_id))


def before_step(
    args: object,
    rollout_id: int,
    step_id: int,
    model: Sequence[object],
    optimizer: object,
    opt_param_scheduler: object,
) -> None:
    """Configure Bridge's gradient normalization before the native token-mean PPO step."""
    from megatron.core.utils import get_model_config  # ty: ignore[unresolved-import]

    from exp.optimize.model.rl.runtime import configure_loss_reduction

    del args, rollout_id, optimizer, opt_param_scheduler
    if step_id != 0 or len(model) != 1:
        raise ValueError("DAPO requires one update per full batch on a single trainer")
    configure_loss_reduction(get_model_config(model[0]), token_mean=True)
