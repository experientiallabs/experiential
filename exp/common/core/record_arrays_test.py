"""Check array framing, separator safety and complete consumption."""

import json

import pytest

from exp.common.core.record_arrays import ArrayFormatError, RecordArrays, encode_arrays


def test_record_arrays_preserve_empty_and_nested_data() -> None:
    """Handle literal Unicode, escaped newlines, arrays of objects and empty collections."""
    data = encode_arrays({"empty": [], "a": [{"s": "a\n\u2028b"}, [True, None]], "b": []})
    arrays = RecordArrays(data)
    for key, value in json.loads(data).items():
        assert [json.loads(row) for row in arrays.read(key)] == value
    assert arrays.finished


@pytest.mark.parametrize("suffix", [b"", b"]\n", b"]\n}{}", b"],\n}"])
def test_partial_or_trailing_data_is_refused(suffix: bytes) -> None:
    """Do not silently ignore missing rows or extra documents."""
    arrays = RecordArrays(b'{\n"a":[\n0\n' + suffix)
    with pytest.raises(ArrayFormatError):
        while not arrays.finished:
            list(arrays.read("a"))
