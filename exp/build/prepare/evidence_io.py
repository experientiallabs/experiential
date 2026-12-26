"""Store large evidence arrays incrementally with one copy of each ordered tool set."""

from pydantic import JsonValue, TypeAdapter

from exp.build.prepare.evidence_records import (
    EvidenceGroup,
    EvidenceIssue,
    EvidenceTrace,
    HistoryMessage,
    PreparedCall,
    PreparedEvidence,
    PreparedInput,
    PreparedRequest,
)
from exp.common.core.artifacts import JsonObject, sha256_json
from exp.common.core.record_arrays import RecordArrays, encode_arrays

_JSON = TypeAdapter(JsonValue)
_INPUT = TypeAdapter(JsonObject)


def encode_evidence(evidence: PreparedEvidence) -> bytes:
    """Write a single JSON document with one record per line for bounded decoding.

    Tool indices follow first use, with a null index for undeclared tools. The
    identity of an input was already computed from the complete original request.
    """
    indices: dict[str, int] = {}
    known: dict[int, int] = {}
    tools: list[JsonValue] = []
    inputs: list[JsonObject] = []
    for item in evidence.inputs:
        ref = None
        if item.tools is not None:
            ref = known.get(id(item.tools))
            if ref is None:
                ref = indices.setdefault(sha256_json(item.tools), len(indices))
                known[id(item.tools)] = ref
                if ref == len(tools):
                    tools.append(item.tools)
        inputs.append({**item.model_dump(mode="json", exclude={"tools"}), "tool_set": ref})

    return encode_arrays(
        {
            "calls": evidence.calls,
            "groups": evidence.groups,
            "histories": evidence.histories,
            "tool_sets": tools,
            "inputs": inputs,
            "issues": evidence.issues,
            "requests": evidence.requests,
            "traces": evidence.traces,
        }
    )


def decode_evidence(payload: bytes) -> PreparedEvidence:
    """Validate one record at a time and resolve all tool references before graph checks."""
    stream = RecordArrays(payload)
    invalid = "invalid prepared evidence, restore a verified checkpoint"
    records = stream.read
    calls = tuple(PreparedCall.model_validate_json(v) for v in records("calls"))
    groups = tuple(EvidenceGroup.model_validate_json(v) for v in records("groups"))
    histories = tuple(HistoryMessage.model_validate_json(v) for v in records("histories"))
    tools = [_JSON.validate_json(v) for v in records("tool_sets")]
    if any(t is None for t in tools) or len({sha256_json(t) for t in tools}) != len(tools):
        raise ValueError(invalid)
    inputs: list[PreparedInput] = []
    used = 0
    for row in records("inputs"):
        fields = _INPUT.validate_json(row)
        if "tools" in fields or "tool_set" not in fields:
            raise ValueError(invalid)
        ref = fields.pop("tool_set")
        item = PreparedInput.model_validate(fields)
        if ref is not None:
            if type(ref) is not int or not 0 <= ref < len(tools) or ref > used:
                raise ValueError(invalid)
            used = max(used, ref + 1)
            item = item.model_copy(update={"tools": tools[ref]})
        inputs.append(item)
    if used != len(tools):
        raise ValueError(invalid)
    result = PreparedEvidence(
        inputs=tuple(inputs),
        histories=histories,
        calls=calls,
        groups=groups,
        issues=tuple(EvidenceIssue.model_validate_json(v) for v in records("issues")),
        requests=tuple(PreparedRequest.model_validate_json(v) for v in records("requests")),
        traces=tuple(EvidenceTrace.model_validate_json(v) for v in records("traces")),
    )
    if not stream.finished:
        raise ValueError(invalid)
    return result
