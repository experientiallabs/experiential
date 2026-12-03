# Copyright (c) 2026 Experiential Labs. All rights reserved.
"""Privileged context never changes the sampled response or leaks into student input."""

from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from exp.optimize.model.rl.config import RunConfig
from exp.optimize.model.rl.runtime import TeacherMetadata, teacher_inputs


class NativeShapeModel(torch.nn.Module):
    """CPU model exposing MCore's public output-processor callback and a real adapter."""

    def __init__(self) -> None:
        """Keep embedding/head frozen and train only the adapter."""
        super().__init__()
        self.embedding = torch.nn.Embedding(13, 7, dtype=torch.bfloat16)
        self.embedding.weight.requires_grad_(False)
        self.adapter = torch.nn.Linear(7, 7, bias=False, dtype=torch.bfloat16)

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: None = None,
        attention_mask: None = None,
        packed_seq_params: None = None,
        output_processor: Callable[..., torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Use causal context and checkpoint recomputation before the frozen head."""
        from torch.utils.checkpoint import checkpoint

        del position_ids, attention_mask, packed_seq_params
        if output_processor is None:
            raise ValueError("The public forward pre-hook must select output processing")
        hidden = checkpoint(self.adapter, self.embedding(input_ids).cumsum(1), use_reentrant=False)
        return output_processor(
            hidden_states=hidden.transpose(0, 1),
            output_layer=NativeShapeHead(),
            output_weight=self.embedding.weight,
            runtime_gather_output=None,
            scale_logits=lambda value: value,
            config=SimpleNamespace(mtp_num_layers=0, use_mup=False),
        )


class NativeShapeHead(torch.nn.Module):
    """Frozen vocabulary projection with MCore's tied-weight argument."""

    def forward(
        self, hidden: torch.Tensor, *, weight: torch.Tensor, runtime_gather_output: None
    ) -> tuple[torch.Tensor, None]:
        """Return vocabulary logits and the unused separate bias."""
        del runtime_gather_output
        return hidden @ weight.T, None


def _config(tmp_path: Path) -> RunConfig:
    """Construct a small token-budget contract for boundary tests."""
    return RunConfig(
        model_revision="a" * 40,
        model_path=tmp_path / "model",
        dataset_path=tmp_path / "data",
        dataset_sha256="b" * 64,
        output_dir=tmp_path / "output",
        max_teacher_input_tokens=4,
    )


def test_teacher_response_identity(tmp_path: Path) -> None:
    """Only the prompt changes, including when decode/re-encode would produce other IDs."""
    original = torch.tensor([10, 11, 921, 922, 923])
    metadata = TeacherMetadata(teacher_prompt_ids=[12, 13, 14], response_ids=[921, 922, 923])
    teacher = teacher_inputs([original], [3], [metadata], _config(tmp_path))[0]
    assert teacher.tolist() == [12, 13, 14, 921, 922, 923]
    assert original.tolist() == [10, 11, 921, 922, 923]


def test_wrong_tokens_and_overlong_context_fail(tmp_path: Path) -> None:
    """Neither misalignment nor a long teacher prompt is repaired by silent truncation."""
    sequence = torch.tensor([10, 11, 20])
    with pytest.raises(ValueError, match="identity"):
        teacher_inputs(
            [sequence],
            [1],
            [TeacherMetadata(teacher_prompt_ids=[1], response_ids=[99])],
            _config(tmp_path),
        )

    with pytest.raises(ValueError, match="input budget"):
        teacher_inputs(
            [sequence],
            [1],
            [TeacherMetadata(teacher_prompt_ids=[1] * 5, response_ids=[20])],
            _config(tmp_path),
        )


def test_hook_loss_teacher_and_student_gradients(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The public hook path matches direct JSD, including causal alignment and masking."""
    from exp.optimize.model.rl.config import Algorithm
    from exp.optimize.model.rl.loss import loss_function, token_divergence
    from exp.optimize.model.rl.runtime import Runtime
    from exp.optimize.model.rl.teacher import TeacherState, trainable_parameters

    torch.manual_seed(8)
    model = NativeShapeModel()
    parameters = trainable_parameters([model])
    config = _config(tmp_path).model_copy(
        update={"algorithm": Algorithm(top_k=3, is_clip=2, projection_chunk_size=1)}
    )
    teacher = TeacherState(parameters, 0.01, config.digest)
    with torch.no_grad():
        model.adapter.weight.add_(0.03)
    scheduler = SimpleNamespace(num_steps=0)
    runtime = Runtime(model, parameters, teacher, scheduler, config, config_vocab_size=13)
    model.register_forward_pre_hook(runtime.forward_pre_hook, with_kwargs=True)
    monkeypatch.setattr("exp.optimize.model.rl.runtime._RUNTIME", runtime)
    tokens = torch.tensor([[1, 2, 3, 4, 5]])
    output = model(input_ids=tokens)
    old = torch.tensor([-2.0, -3.0, -2.5])
    mask = torch.tensor([1, 0, 1])

    def reduce(values: torch.Tensor) -> torch.Tensor:
        """Exercise the native response-mask contract with a masked middle token."""
        return (values * mask).sum() / mask.sum()

    batch = {
        "unconcat_tokens": [tokens[0]],
        "response_lengths": [3],
        "target_tokens": [[7, 8, 9]],
        "rollout_log_probs": [old],
    }
    actual, metrics = loss_function(
        SimpleNamespace(true_on_policy_mode=False), batch, output, reduce
    )
    assert runtime.project is not None
    teacher_hidden = runtime.score_teacher(torch.tensor([7, 8, 9, 3, 4, 5]), 3)
    expected = reduce(
        token_divergence(
            runtime.project(output[0, 1:4]),
            (runtime.project(teacher_hidden).float() / config.algorithm.temperature).log_softmax(
                -1
            ),
            config.algorithm,
            response_ids=tokens[0, -3:],
            old_log_probs=old,
        )
    )
    torch.testing.assert_close(actual, expected)
    expected_gradient = torch.autograd.grad(expected, model.adapter.weight, retain_graph=True)[0]
    actual.backward()
    torch.testing.assert_close(model.adapter.weight.grad, expected_gradient)
    assert model.adapter.weight.grad is not None
    assert model.adapter.weight.grad.abs().sum() > 0
    assert model.embedding.weight.grad is None
    assert all(not value.requires_grad and torch.isfinite(value) for value in metrics.values())
    assert {
        "sdpo/entropy",
        "sdpo/teacher_student_log_ratio",
        "sdpo/importance_clip_fraction",
    } <= metrics.keys()


def test_ema_cadence_skipped_updates_checkpoint_and_resume(tmp_path: Path) -> None:
    """EMA advances exactly once per proven optimizer update, including across save/resume."""
    from exp.optimize.model.rl.runtime import Runtime
    from exp.optimize.model.rl.teacher import TeacherState, trainable_parameters

    model = NativeShapeModel()
    parameters = trainable_parameters([model])
    config = _config(tmp_path)
    state = TeacherState(parameters, 0.01, config.digest)
    scheduler = SimpleNamespace(num_steps=0)
    runtime = Runtime(model, parameters, state, scheduler, config)
    runtime.synchronize(-1)
    before = state.weights["0.adapter.weight"].clone()
    with torch.no_grad():
        model.adapter.weight.add_(1)
    with pytest.raises(ValueError, match="successful updates"):
        runtime.synchronize(0)
    scheduler.num_steps = config.batch_size
    runtime.synchronize(0)
    once = state.weights["0.adapter.weight"].clone()
    torch.testing.assert_close(once, before.lerp(model.adapter.weight.detach().float(), 0.01))
    runtime.synchronize(0)
    assert torch.equal(state.weights["0.adapter.weight"], once)
    state.save(tmp_path, 0)
    restored = TeacherState(parameters, 0.01, config.digest)
    restored.restore(tmp_path, 0)
    resumed = Runtime(model, parameters, restored, scheduler, config)
    resumed.synchronize(0)
    assert torch.equal(restored.weights["0.adapter.weight"], once)
    scheduler.num_steps += config.batch_size
    resumed.synchronize(1)
    assert restored.completed_rollout_id == 1
