"""Portable dependency contracts for the optional SFT renderer stack."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import cast
from unittest.mock import Mock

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


def test_custom_generation_refusal_precedes_remote_code_download(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Declining remote code must prevent the module download as well as execution."""
    from transformers.generation import utils

    presence_check = Mock(return_value=True)
    download = Mock(side_effect=AssertionError("downloaded code before consent"))
    execute = Mock(side_effect=AssertionError("executed code without consent"))
    monkeypatch.setattr(utils, "has_file", presence_check)
    monkeypatch.setattr(utils, "get_cached_module_file", download)
    monkeypatch.setattr(utils, "get_class_in_module", execute)

    with pytest.raises(ValueError, match="trust_remote_code"):
        utils.GenerationMixin().load_custom_generate(
            "untrusted-generation-fixture/model", trust_remote_code=False
        )

    presence_check.assert_called_once()
    download.assert_not_called()
    execute.assert_not_called()


def test_chat_template_names_cannot_escape_the_save_directory(tmp_path: Path) -> None:
    """An untrusted template name cannot write a file outside the tokenizer directory."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast

    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]")),
        unk_token="[UNK]",
        chat_template={"../../outside": "untrusted template"},
    )
    with pytest.raises(ValueError, match="Invalid chat template name"):
        tokenizer.save_pretrained(tmp_path / "tokenizer")
    assert not (tmp_path / "outside.jinja").exists()
