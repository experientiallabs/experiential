"""Decoded JSON objects skip their walk only inside a switched-on decode scope."""

from __future__ import annotations

import pytest
from pydantic import BaseModel, ValidationError

from exp.common.core import decoded_json
from exp.common.core.artifacts import JsonObject
from exp.common.core.decoded_json import DecodedJsonObject, decoded_json_scope, trust_decoded_json


class _Holder(BaseModel):
    """Exercise decoded JSON validation on a required field.

    Attributes:
        schema_: Object to validate under the active decode policy.
    """

    schema_: DecodedJsonObject


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("", False), ("0", False), ("off", False), ("1", True), (" TRUE ", True), ("on", True)],
)
def test_switch_is_off_unless_explicitly_on(raw: str, expected: bool) -> None:
    """Only an explicit on value enables the fast path; absent means off."""
    assert trust_decoded_json({decoded_json.TRUST_DECODED_JSON_ENV: raw}) is expected
    assert trust_decoded_json({}) is False


def test_outside_a_scope_the_field_validates_like_a_plain_json_object() -> None:
    """A non-JSON value is refused when no decode scope vouches for the input."""
    with pytest.raises(ValidationError):
        _Holder.model_validate({"schema_": {"bad": {1, 2}}})
    with decoded_json_scope(False), pytest.raises(ValidationError):
        _Holder.model_validate({"schema_": {"bad": {1, 2}}})


def test_inside_an_enabled_scope_a_dict_is_admitted_as_is_and_the_scope_resets() -> None:
    """The scope admits the decoded dict unchanged and leaves no state behind."""
    value: JsonObject = {"type": "object", "x": [1, 2.5, None]}
    with decoded_json_scope(True):
        assert _Holder(schema_=value).schema_ is value
        with pytest.raises(ValidationError):
            _Holder.model_validate({"schema_": ["not", "an", "object"]})
    with pytest.raises(ValidationError):
        _Holder.model_validate({"schema_": {"bad": {1, 2}}})
