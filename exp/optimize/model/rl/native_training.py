"""Megatron training hooks with fail-fast imports from the published Miles image."""

from collections.abc import Sequence

import torch
from megatron.core.utils import (  # ty: ignore[unresolved-import]
    get_model_config,
    unwrap_model,
)
from miles.backends.megatron_utils.lora.utils import (  # ty: ignore[unresolved-import]
    adapter_named_parameters,
)
from miles.backends.training_utils.parallel import (  # ty: ignore[unresolved-import]
    get_parallel_state,
)

from exp.optimize.model.rl import runtime as state
from exp.optimize.model.rl.config import TOKEN_ALIGNMENT, RunConfig, load_config
from exp.optimize.model.rl.runtime import (
    Runtime,
    RuntimeArgs,
    Scheduler,
    configure_loss_reduction,
    current_runtime,
)
from exp.optimize.model.rl.teacher import TeacherState, trainable_parameters


def _validate_runtime(args: RuntimeArgs, config: RunConfig) -> None:
    """Refuse paths whose packing, parallelism, or objective would change the experiment."""

    state = get_parallel_state()
    if any(group.size != 1 for group in (state.tp, state.cp, state.pp, state.effective_dp)):
        raise ValueError("This SDPO image requires one training GPU (TP=CP=PP=DP=1)")
    if args.train_backend != "megatron" or args.backend.micro_batch_size != 1:
        raise ValueError("SDPO requires Megatron with micro_batch_size=1")
    if args.qkv_format != "bshd":
        raise ValueError("SDPO hidden-state projection requires unpacked bshd microbatches")
    if (
        args.data_pad_size_multiplier != TOKEN_ALIGNMENT
        or args.backend.seq_length < config.training_sequence_length
    ):
        raise ValueError("Native sequence length or alignment cannot hold the padded token budget")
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

    parameters = trainable_parameters(models)
    owned = {id(value) for group in adapter_named_parameters(models) for value in group.values()}
    if any(id(value) not in owned for value in parameters.values()):
        raise ValueError("SDPO requires LoRA-only trainable parameters and a frozen base")
    return parameters


def before_train_step(
    args: RuntimeArgs,
    rollout_id: int,
    step_id: int,
    model: Sequence[torch.nn.Module],
    optimizer: object,
    opt_param_scheduler: Scheduler,
) -> None:
    """Restore/init the teacher and synchronize it before each fresh batch's update."""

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
    if state.active_runtime is None:
        modules = unwrap_model(model)
        if len(modules) != 1:
            raise ValueError("SDPO requires one unwrapped training model")
        parameters = _parameters(modules)
        teacher = TeacherState(parameters, config.algorithm.teacher_update_rate, config.digest)
        if rollout_id > 0:
            teacher.restore(
                config.output_dir / "checkpoints" / f"iter_{rollout_id - 1:07d}", rollout_id - 1
            )
        state.active_runtime = Runtime(
            modules[0],
            parameters,
            teacher,
            opt_param_scheduler,
            config,
            config_vocab_size=args.backend.vocab_size,
            padding_multiple=args.data_pad_size_multiplier,
        )
        modules[0].register_forward_pre_hook(
            state.active_runtime.forward_pre_hook, with_kwargs=True
        )
        model[0].register_forward_pre_hook(
            state.active_runtime.preserve_hidden_dtype, with_kwargs=True
        )
    runtime = current_runtime()
    runtime.synchronize(rollout_id - 1)


def before_step(
    args: object,
    rollout_id: int,
    step_id: int,
    model: Sequence[object],
    optimizer: object,
    opt_param_scheduler: object,
) -> None:
    """Configure Bridge's gradient normalization before the native token-mean PPO step."""

    del args, rollout_id, optimizer, opt_param_scheduler
    if step_id != 0 or len(model) != 1:
        raise ValueError("DAPO requires one update per full batch on a single trainer")
    configure_loss_reduction(get_model_config(model[0]), token_mean=True)
