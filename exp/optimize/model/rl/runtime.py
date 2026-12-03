# Copyright (c) 2026 Experiential Labs. All rights reserved.
"""Teacher passes inside the native Miles Megatron worker, restricted to TP=CP=PP=DP=1."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import torch
from pydantic import BaseModel, ConfigDict

from exp.optimize.model.rl.config import RunConfig, load_config
from exp.optimize.model.rl.projection import ProjectionConfig
from exp.optimize.model.rl.teacher import TeacherState, trainable_parameters


class BackendArgs(Protocol):
    """The native Megatron fields used by this two-GPU recipe."""

    vocab_size: int
    hidden_size: int
    calculate_per_token_loss: bool
    micro_batch_size: int
    seq_length: int
    save: str
    async_save: bool


class FunctionReference(Protocol):
    """Miles stores custom hooks as a typed path plus optional configuration."""

    path: str


class RuntimeArgs(Protocol):
    """The fixed Miles constraints required for correct SDPO execution."""

    backend: BackendArgs
    train_backend: str
    qkv_format: str
    data_pad_size_multiplier: int
    compute_advantages_and_returns: bool
    use_opd: bool
    true_on_policy_mode: bool
    use_dynamic_global_batch_size: bool
    loss_type: str
    custom_loss_function_path: FunctionReference
    global_batch_size: int
    rollout_temperature: float
    lora_rank: int


class TeacherMetadata(BaseModel):
    """Exact token identities transferred from the rollout into the learner.

    Attributes:
        teacher_prompt_ids: Privileged input IDs without the continuation.
        response_ids: Exact sampled continuation shared by the student and teacher.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    teacher_prompt_ids: list[int]
    response_ids: list[int]


def teacher_inputs(
    tokens: Sequence[torch.Tensor],
    response_lengths: Sequence[int],
    metadata: Sequence[TeacherMetadata],
    config: RunConfig,
) -> list[torch.Tensor]:
    """Build privileged prompts plus exact response IDs without re-tokenizing responses."""
    result = []
    for sequence, length, item in zip(tokens, response_lengths, metadata, strict=True):
        if length <= 0 or length >= sequence.numel():
            raise ValueError("Every SDPO sample needs a nonempty prompt and response")
        if sequence.numel() - length > config.max_student_input_tokens:
            raise ValueError("Student prompt exceeds the configured input budget")
        if not item.teacher_prompt_ids or min(item.teacher_prompt_ids) < 0:
            raise ValueError("Teacher prompt must contain nonnegative token IDs")
        if len(item.teacher_prompt_ids) > config.max_teacher_input_tokens:
            raise ValueError("Teacher prompt exceeds the configured input budget")
        if length > config.max_output_tokens:
            raise ValueError("Sampled response exceeds the configured output budget")
        response = sequence[-length:]
        if response.tolist() != item.response_ids:
            raise ValueError("Response token identity changed between rollout and training")
        prefix = torch.tensor(item.teacher_prompt_ids, device=sequence.device, dtype=sequence.dtype)
        result.append(torch.cat((prefix, response)))
    return result


def _validate_runtime(args: RuntimeArgs, config: RunConfig) -> None:
    """Refuse paths whose packing, parallelism, or objective would change the experiment."""
    from miles.backends.training_utils.parallel import (  # ty: ignore[unresolved-import]
        get_parallel_state,
    )

    state = get_parallel_state()
    if any(group.size != 1 for group in (state.tp, state.cp, state.pp, state.effective_dp)):
        raise ValueError("This SDPO image requires one training GPU (TP=CP=PP=DP=1)")
    if args.train_backend != "megatron" or args.backend.micro_batch_size != 1:
        raise ValueError("SDPO requires Megatron with micro_batch_size=1")
    if args.qkv_format != "bshd":
        raise ValueError("SDPO hidden-state projection requires unpacked bshd microbatches")
    if args.backend.seq_length < config.max_teacher_input_tokens + config.max_output_tokens:
        raise ValueError(
            "Native sequence length is below the approved teacher plus response budget"
        )
    if args.compute_advantages_and_returns or args.use_opd or args.true_on_policy_mode:
        raise ValueError(
            "Disable native OPD, RL advantages, and true_on_policy_mode for direct JSD"
        )
    if args.use_dynamic_global_batch_size or args.backend.async_save:
        raise ValueError("SDPO requires a fixed batch and synchronous complete checkpoints")
    if (
        args.loss_type != "custom_loss"
        or args.custom_loss_function_path.path != "exp.optimize.model.rl.loss.loss_function"
    ):
        raise ValueError("SDPO requires its differentiable custom loss")
    if (
        args.global_batch_size != config.batch_size
        or args.rollout_temperature != config.algorithm.temperature
    ):
        raise ValueError(
            "Miles batch size or sampling temperature differs from the approved config"
        )
    if args.backend.calculate_per_token_loss != (config.algorithm.reduction == "token_mean"):
        raise ValueError("Native loss reduction differs from the approved SDPO objective")
    if args.lora_rank != config.lora_rank:
        raise ValueError("Miles LoRA rank differs from the approved config")


def _parameters(models: Sequence[torch.nn.Module]) -> dict[str, torch.nn.Parameter]:
    """Use Miles's adapter ownership rules instead of assuming HF-style tensor names."""
    from miles.backends.megatron_utils.lora.utils import (  # ty: ignore[unresolved-import]
        adapter_named_parameters,
    )

    parameters = trainable_parameters(models)
    owned = {id(value) for group in adapter_named_parameters(models) for value in group.values()}
    if any(id(value) not in owned for value in parameters.values()):
        raise ValueError("SDPO requires LoRA-only trainable parameters and a frozen base")
    return parameters


class Scheduler(Protocol):
    """Native Megatron scheduler counts samples only after successful updates."""

    num_steps: int


class ModelConfig(Protocol):
    """Live MCore loss-normalization configuration for the dense text-only model."""

    calculate_per_token_loss: bool
    num_moe_experts: int | None
    mtp_num_layers: int | None


def configure_loss_reduction(model_config: ModelConfig, *, token_mean: bool) -> None:
    """Propagate the CLI reduction into Bridge's live MCore config before scheduling."""
    if model_config.num_moe_experts or model_config.mtp_num_layers:
        raise ValueError("SDPO live normalization requires a dense model without auxiliary heads")
    model_config.calculate_per_token_loss = token_mean


@dataclass
class Runtime:
    """Process-local model references and teacher state owned by public hooks.

    Attributes:
        model: Unwrapped native training module.
        parameters: Trainable student LoRA tensors indexed by native names.
        teacher: EMA adapter snapshots and completed-update identity.
        scheduler: Native optimizer scheduler used to verify successful updates.
        config: Immutable run specification.
        project: Frozen output-head projection installed by the hook or None before setup.
        teacher_parameters: Temporary EMA parameter overrides, absent outside teacher evaluation.
        config_vocab_size: Unpadded model vocabulary size supplied at initialization.
        padding_multiple: Native token padding alignment, default 128.
    """

    model: torch.nn.Module
    parameters: dict[str, torch.nn.Parameter]
    teacher: TeacherState
    scheduler: Scheduler
    config: RunConfig
    project: Callable[[torch.Tensor], torch.Tensor] | None = None
    teacher_parameters: dict[str, torch.Tensor] | None = None

    def synchronize(self, completed_rollout_id: int) -> None:
        """Apply EMA once, requiring proof of the expected successful optimizer step."""
        expected = (completed_rollout_id + 1) * self.config.batch_size
        if self.scheduler.num_steps != expected:
            raise ValueError("Native scheduler does not confirm the required successful updates")
        if self.teacher.completed_rollout_id == completed_rollout_id:
            return
        self.teacher.update(self.parameters, completed_rollout_id)
        self.teacher_parameters = None

    def forward_pre_hook(
        self,
        module: torch.nn.Module,
        positional: tuple[object, ...],
        keywords: dict[str, object],
    ) -> tuple[tuple[object, ...], dict[str, object]]:
        """Select MCore's native output callback through PyTorch's public hook API."""
        del module
        if keywords.get("output_processor") is not None:
            raise ValueError("Another output processor conflicts with the SDPO hook")
        return positional, {**keywords, "output_processor": self.output_processor}

    def preserve_hidden_dtype(
        self,
        module: torch.nn.Module,
        positional: tuple[object, ...],
        keywords: dict[str, object],
    ) -> tuple[tuple[object, ...], dict[str, object]]:
        """Ask the native precision wrapper to retain BF16 normalized hidden states."""
        del module
        return positional, {**keywords, "fp32_output": False}

    def output_processor(
        self,
        *,
        hidden_states: torch.Tensor,
        output_layer: torch.nn.Module,
        output_weight: torch.Tensor | None,
        runtime_gather_output: bool | None,
        scale_logits: Callable[[torch.Tensor], torch.Tensor],
        config: ProjectionConfig,
        **unused: object,
    ) -> torch.Tensor:
        """Capture the frozen head and return normalized states without vocabulary logits."""
        from exp.optimize.model.rl.projection import hidden_output, make_projector

        del unused
        self.project = make_projector(
            output_layer,
            output_weight,
            runtime_gather_output,
            scale_logits,
            config,
            self.config_vocab_size,
        )
        return hidden_output(
            hidden_states=hidden_states,
            output_layer=output_layer,
            output_weight=output_weight,
            config=config,
        )

    config_vocab_size: int = 0
    padding_multiple: int = 128

    def score_teacher(self, tokens: torch.Tensor, response_length: int) -> torch.Tensor:
        """Run the EMA adapter over the privileged prompt and exact student response."""
        from exp.optimize.model.rl.projection import response_bounds

        if self.teacher_parameters is None:
            self.teacher_parameters = {
                name.removeprefix("0."): value
                for name, value in self.teacher.functional_parameters(self.parameters).items()
            }
        # Match native BSHD alignment without treating right padding as response tokens.
        padded = torch.nn.functional.pad(tokens, (0, -tokens.numel() % self.padding_multiple))
        with torch.no_grad():
            hidden = torch.func.functional_call(
                self.model,
                self.teacher_parameters,
                (),
                {
                    "input_ids": padded[None, :],
                    "position_ids": None,
                    "attention_mask": None,
                    "packed_seq_params": None,
                },
                strict=False,
            )
        start, end = response_bounds(tokens.numel(), response_length)
        states = hidden[0, start:end].detach().to(device="cpu", copy=True)
        if states.numel() * states.element_size() > self.config.algorithm.max_teacher_cache_bytes:
            raise ValueError("Teacher hidden-state cache exceeds the approved memory budget")
        return states


_RUNTIME: Runtime | None = None


def current_runtime() -> Runtime:
    """Require initialization by the supported native before-train-step hook."""
    if _RUNTIME is None:
        raise RuntimeError("Miles did not invoke the SDPO before-train-step hook")
    return _RUNTIME


def before_train_step(
    args: RuntimeArgs,
    rollout_id: int,
    step_id: int,
    model: Sequence[torch.nn.Module],
    optimizer: object,
    opt_param_scheduler: Scheduler,
) -> None:
    """Restore/init the teacher and synchronize it before each fresh batch's update."""
    from megatron.core.utils import (  # ty: ignore[unresolved-import]
        get_model_config,
        unwrap_model,
    )

    del optimizer
    config = load_config()
    _validate_runtime(args, config)
    # The pinned Bridge LoRA provider omits this CLI field. At DP=CP=1 its
    # initialization-time gradient scaling is one in either mode; set the live
    # configuration before MCore chooses schedule/finalization normalization.
    configure_loss_reduction(
        get_model_config(model[0]), token_mean=args.backend.calculate_per_token_loss
    )
    if step_id != 0:
        raise ValueError("SDPO requires one optimizer update per fresh global batch")
    global _RUNTIME
    if _RUNTIME is None:
        modules = unwrap_model(model)
        if len(modules) != 1:
            raise ValueError("SDPO requires one unwrapped training model")
        parameters = _parameters(modules)
        teacher = TeacherState(parameters, config.algorithm.teacher_update_rate, config.digest)
        if rollout_id > 0:
            teacher.restore(
                config.output_dir / "checkpoints" / f"iter_{rollout_id - 1:07d}", rollout_id - 1
            )
        _RUNTIME = Runtime(
            modules[0],
            parameters,
            teacher,
            opt_param_scheduler,
            config,
            config_vocab_size=args.backend.vocab_size,
            padding_multiple=args.data_pad_size_multiplier,
        )
        modules[0].register_forward_pre_hook(_RUNTIME.forward_pre_hook, with_kwargs=True)
        model[0].register_forward_pre_hook(_RUNTIME.preserve_hidden_dtype, with_kwargs=True)
    runtime = current_runtime()
    runtime.synchronize(rollout_id - 1)


def post_save(
    args: RuntimeArgs, rollout_id: int, checkpoint_dir: str, hf_checkpoint_dir: str | None
) -> None:
    """Complete native checkpoints with the EMA and committed sampler identity."""
    del args, hf_checkpoint_dir
    runtime = current_runtime()
    runtime.synchronize(rollout_id)
    directory = Path(checkpoint_dir)
    expected = runtime.config.output_dir / "checkpoints" / f"iter_{rollout_id:07d}"
    if directory != expected:
        raise ValueError("Native checkpoint directory differs from the approved run")
    runtime.teacher.save(directory, rollout_id)
