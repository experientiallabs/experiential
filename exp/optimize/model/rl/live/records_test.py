"""Reject experiences whose probabilities or masks cannot identify sampled tokens."""

import pytest
from pydantic import ValidationError

from exp.optimize.model.rl.live.records import Experience


def test_preserve_complete_token_identity() -> None:
    """Require probabilities for every captured token."""
    data = dict(
        messages=[{"role": "user", "content": "ping"}],
        response="pong",
        prompt_ids=[1],
        response_ids=[700, 3],
        logprobs=[-0.9],
        loss_mask=[1, 1],
        policy_step=1,
        engine_version=2,
    )
    with pytest.raises(ValidationError, match="align"):
        Experience.model_validate(data)
    capture = Experience.model_validate({**data, "logprobs": [-0.9, -0.1]})
    assert capture.response_ids == [700, 3] and capture.engine_version == 2
