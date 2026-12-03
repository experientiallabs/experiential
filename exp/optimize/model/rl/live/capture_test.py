"""Require contiguous engine-stamped token identity before live requests enter replay."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import JsonValue

from exp.optimize.model.rl.config import LiveSettings, RunConfig
from exp.optimize.model.rl.live.capture import experience
from exp.optimize.model.rl.run import native_arguments


def test_span_coverage_and_resume_offset(tmp_path: Path) -> None:
    """Map an engine version into the recovered optimizer timeline and reject mixed decodes."""
    cfg = RunConfig(
        recipe="claas",
        live=LiveSettings(),
        model_revision="b" * 40,
        model_path=tmp_path,
        output_dir=tmp_path,
        batch_size=1,
        checkpoint_interval=1,
    )

    def span(version: str, start: int, end: int) -> SimpleNamespace:
        """Build the absolute half-open range produced by the native session codec."""
        return SimpleNamespace(version=version, abs_start=start, abs_end=end)

    call = SimpleNamespace(spans=[span("2", 2, 4)], prefill_spans=[])
    sample = SimpleNamespace(
        tokens=[17, 700, 41, 2],
        response_length=2,
        rollout_log_probs=[-0.23, -1.7],
        loss_mask=[1, 1],
        response="raw",
        weight_versions=[call],
    )
    messages: list[dict[str, JsonValue]] = [{"role": "user", "content": "Actual original text"}]
    stored = experience(sample, messages, [], 4, cfg)
    assert (stored.engine_version, stored.policy_step, stored.prompt_ids, stored.response_ids) == (
        2,
        6,
        [17, 700],
        [41, 2],
    )
    for spans in ([span("1", 2, 3), span("2", 3, 4)], [span("2", 3, 4)], [], [span("2", 2, 3)]):
        call.spans = spans
        with pytest.raises(ValueError):
            experience(sample, messages, [], 4, cfg)
    call.spans = [span("2", 2, 4)]
    call.prefill_spans = [span("1", 0, 2)]
    with pytest.raises(ValueError, match="cached prompt"):
        experience(sample, messages, [], 4, cfg)


def test_native_async_args_exclude_synthetic_jobs(tmp_path: Path) -> None:
    """Use native async rollout only and wait after publishing the last successful update."""
    cfg = RunConfig(
        recipe="claas",
        live=LiveSettings(),
        model_revision="b" * 40,
        model_path=tmp_path,
        output_dir=tmp_path,
        batch_size=1,
        checkpoint_interval=1,
    )
    flags = native_arguments(cfg)
    assert "--fully-async" in flags
    assert "--prompt-data" not in flags and "--rollout-function-path" not in flags
    assert flags[flags.index("--num-rollout") + 1] == str(cfg.optimizer_steps + 1)
    assert flags[flags.index("--custom-async-data-buffer-path") + 1].endswith(".MilesBuffer")
