"""Tests for display-safe descriptions of artifact failures."""

from __future__ import annotations

from typing import Annotated, Any, Literal

import pytest
from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator
from pydantic_core import PydanticCustomError

from exp.common.models.artifact_error_display import (
    ValueFreeError,
    describe_values,
    display_safe_error,
    fingerprint,
)

_FAKE_SECRET = "sk-live-FAKE0123456789abcdefSECRET"


class _SecretEchoingModel(BaseModel):
    """A stand-in for a catalog model whose validators format their input into messages."""

    items: dict[str, int] = {}
    tagged: _Tagged | None = None

    @field_validator("items")
    @classmethod
    def _echo_in_value_error(cls, value: dict[str, int]) -> dict[str, int]:
        if any(count < 0 for count in value.values()):
            raise ValueError(f"negative count under {sorted(value)!r}")
        return value

    @model_validator(mode="after")
    def _echo_in_custom_errors(self) -> _SecretEchoingModel:
        if any(count == 1 for count in self.items.values()):
            raise PydanticCustomError(
                "secret_echo", "custom error quoting {value}", {"value": self.items}
            )
        if any(count == 2 for count in self.items.values()):
            assert not self.items, f"assertion quoting {self.items!r}"
        return self


class _TagA(BaseModel):
    kind: Literal["a"]


class _TagB(BaseModel):
    kind: Literal["b"]


_Tagged = Annotated[_TagA | _TagB, Field(discriminator="kind")]
_SecretEchoingModel.model_rebuild()


@pytest.mark.parametrize(
    ("payload", "kind"),
    [
        ({"items": {_FAKE_SECRET: -1}}, "value_error"),
        ({"items": {_FAKE_SECRET: 1}}, "secret_echo"),
        ({"items": {_FAKE_SECRET: 2}}, "assertion_error"),
        ({"tagged": {"kind": _FAKE_SECRET}}, "union_tag_invalid"),
        ({"items": {_FAKE_SECRET: "not a number"}}, "int_parsing"),
    ],
)
def test_validator_messages_never_echo_their_input(payload: dict[str, Any], kind: str) -> None:
    """A custom validator's message, a built-in message quoting the input, and an
    artifact-authored mapping key in the location are all kept out of the detail;
    the location, the type and a fixed description stay."""
    with pytest.raises(ValidationError) as raised:
        _SecretEchoingModel.model_validate(payload)
    assert _FAKE_SECRET in str(raised.value)  # the raw pydantic text would leak it
    detail = display_safe_error(raised.value, (_SecretEchoingModel,))
    assert _FAKE_SECRET not in detail
    assert "FAKE0123" not in detail
    assert f"[{kind}]" in detail
    if kind == "int_parsing":
        # A built-in message that names only schema facts is kept as is.
        assert "unable to parse string as an integer" in detail
        assert fingerprint(_FAKE_SECRET) in detail
        assert detail.startswith("1 validation error(s) for _SecretEchoingModel: items.")


def test_errors_from_outside_pydantic_are_named_by_type_alone() -> None:
    detail = display_safe_error(KeyError(_FAKE_SECRET), (_SecretEchoingModel,))
    assert detail == "KeyError while building the catalog"


def test_errors_this_package_authored_value_free_pass_through() -> None:
    detail = display_safe_error(ValueFreeError("a fixed fact"), (_SecretEchoingModel,))
    assert detail == "a fixed fact"


def test_describe_values_fingerprints_untrusted_and_bounds_the_list() -> None:
    values = [f"{_FAKE_SECRET}-{index}" for index in range(10)]
    described = describe_values([*values, "known"], trusted={"known"})
    assert _FAKE_SECRET not in described
    assert described.count("<sha256:") == 3
    assert described.endswith("and 8 more")
    assert describe_values(["known"], trusted={"known"}) == "'known'"
    assert fingerprint("x" * 5_000).endswith(", 5000 chars>")
