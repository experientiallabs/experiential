"""Portable dependency contracts for the optional SFT renderer stack."""

from __future__ import annotations

import sys
from typing import cast

import pytest


def test_hugging_face_renderer_retains_target_weights_without_native_tml(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Render a local HF tokenizer without importing Unix-only optimization packages."""
    from tinker_cookbook.renderers import TrainOnWhat, get_renderer
    from tinker_cookbook.supervised.data import conversation_to_datum
    from tinker_cookbook.tokenizer_utils import Tokenizer as CookbookTokenizer
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    from transformers import PreTrainedTokenizerFast

    monkeypatch.setitem(sys.modules, "tml_renderers", None)
    vocabulary = {
        "[UNK]": 0,
        "System:": 1,
        "User:": 2,
        "Assistant:": 3,
        "Task:": 4,
        "question": 5,
        "answer": 6,
    }
    backend = Tokenizer(WordLevel(vocabulary, unk_token="[UNK]"))
    backend.pre_tokenizer = WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")
    renderer = get_renderer("role_colon", cast("CookbookTokenizer", tokenizer))

    datum = conversation_to_datum(
        [
            {"role": "system", "content": "Task: question"},
            {"role": "user", "content": "question"},
            {"role": "assistant", "content": "answer"},
        ],
        renderer,
        max_length=None,
        train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE,
        reduction="none",
    )

    # The final User: overlap completes the renderer's stop sequence and is supervised.
    assert datum.model_input.to_ints() == [1, 4, 5, 2, 5, 3, 6]
    assert datum.loss_fn_inputs["target_tokens"].data == [4, 5, 2, 5, 3, 6, 2]
    assert datum.loss_fn_inputs["weights"].data == [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0]
