"""Stream a JSON object of named arrays with one serialized record per physical line."""

from collections.abc import Iterable, Iterator
from io import BytesIO

from pydantic import JsonValue, TypeAdapter

from exp.common.core.artifacts import ContractModel, canonical_json_bytes

_NAME = TypeAdapter(str)


class ArrayFormatError(ValueError):
    """The document does not match the line-delimited array layout."""


def encode_arrays(fields: dict[str, Iterable[ContractModel | JsonValue]]) -> bytes:
    """Write deterministic arrays without building a second object tree or Unicode string."""
    output = BytesIO()
    output.write(b"{\n")
    for pos, (key, values) in enumerate(fields.items()):
        if pos:
            output.write(b",\n")
        output.write(canonical_json_bytes(key) + b":[\n")
        for i, item in enumerate(values):
            if i:
                output.write(b",\n")
            output.write(canonical_json_bytes(item))
        output.write(b"\n]")
    output.write(b"\n}")
    return output.getvalue()


class RecordArrays:
    """Consume named arrays from a private byte snapshot, checking all separators.

    Callers validate each record as a single JSON value. Only physical newlines
    delimit values, so embedded Unicode separators retain their original meaning.
    """

    def __init__(self, payload: bytes) -> None:
        """Start at the root object and reject any other framing."""
        self._stream = BytesIO(payload)
        self._expect(b"{\n")
        self.finished = False

    def _expect(self, value: bytes) -> None:
        """Check one structural line without accepting unparsed data."""
        if self._stream.readline() != value:
            raise ArrayFormatError("Invalid JSON array layout.")

    def name(self) -> str:
        """Read the next array's key and opening delimiter."""
        line = self._stream.readline()
        if self.finished or not line.endswith(b":[\n"):
            raise ArrayFormatError("Expected a named JSON array.")
        try:
            return _NAME.validate_json(line[:-3])
        except ValueError as exc:
            raise ArrayFormatError("Invalid JSON array name.") from exc

    def rows(self) -> Iterator[bytes]:
        """Yield complete record bytes and advance to the next field or document end."""
        line = self._stream.readline()
        if line != b"\n":
            while line.endswith(b",\n"):
                yield line[:-2]
                line = self._stream.readline()
            if not line.endswith(b"\n"):
                raise ArrayFormatError("Expected one JSON record per line.")
            yield line[:-1]
        end = self._stream.readline()
        if end == b"]\n":
            self._expect(b"}")
            self.finished = True
        elif end != b"],\n":
            raise ArrayFormatError("Expected end of JSON array.")

    def read(self, key: str) -> Iterator[bytes]:
        """Require a particular named array and yield its rows."""
        if self.name() != key:
            raise ArrayFormatError("Unexpected array in JSON document.")
        return self.rows()
