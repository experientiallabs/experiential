"""Bind exact recorded tool versions to conservative, family-local operations."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass

from pydantic import JsonValue

from exp.build.analyze.contracts import FamilyEvidence, RequestEvidence
from exp.common.core.artifacts import JsonObject, sha256_json, stable_id
from exp.common.traces.ingest.trace_extensions import collect_tools

# Descend only through schema positions. An instance in enum or const and
# a property literally named "description" are part of the contract.
_MAPS = {"properties", "patternProperties", "dependentSchemas", "$defs", "definitions"}
_SINGLE = {
    "additionalProperties",
    "additionalItems",
    "contains",
    "if",
    "then",
    "else",
    "not",
    "propertyNames",
    "unevaluatedProperties",
    "unevaluatedItems",
    "contentSchema",
    "items",
}
_ARRAYS = {"prefixItems", "oneOf", "allOf", "anyOf"}


def validation_shape(schema: JsonValue) -> JsonValue:
    """Ignore documentation while retaining validation, defaults and unknown vocabulary."""
    if not isinstance(schema, dict):
        return schema
    result: JsonObject = {}
    for key, value in schema.items():
        if key in {"description", "title", "$comment", "examples"}:
            continue
        if key in _MAPS and isinstance(value, dict):
            result[key] = {k: validation_shape(v) for k, v in value.items()}
        elif key in _ARRAYS | {"items"} and isinstance(value, list):
            result[key] = [validation_shape(v) for v in value]
        elif key in _SINGLE:
            result[key] = validation_shape(value)
        else:
            result[key] = value
    return result


def _function(name: str, description: str, parameters: JsonObject) -> JsonObject:
    """Project one function into the portable chat tool interface."""
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name):
        raise ValueError("Tool name is incompatible with chat functions. Select another request.")
    return {
        "type": "function",
        "function": {"name": name, "description": description, "parameters": parameters},
    }


def normalize_tools(value: JsonValue) -> tuple[JsonObject, ...]:
    """Return deterministic function definitions from one recorded tools field.

    Args:
        value: Ordered source tools or a missing declaration.

    Returns:
        The normalized public tools, ordered by name.

    Raises:
        ValueError: A definition is malformed, conflicting or unusable by chat.
    """
    declarations = collect_tools([{"tools": value}], keys=("tools",), error_type=ValueError)
    return tuple(_function(t.name, t.description, t.input_schema) for t in declarations)


def declared_tools(request: RequestEvidence) -> dict[str, JsonObject]:
    """Validate schemas across every invocation in a request."""
    values: list[JsonObject] = [{"tools": request.input.tools}]
    values.extend({"tools": call.input.tools} for call in request.calls)
    declarations = collect_tools(values, keys=("tools",), error_type=ValueError)
    return {t.name: _function(t.name, t.description, t.input_schema) for t in declarations}


def observed_tools(request: RequestEvidence) -> dict[str, JsonObject]:
    """Recover observed capabilities without inferring required arguments from one example."""
    return {
        action.name: _function(action.name, "Observed tool call.", {"type": "object"})
        for call in request.calls
        for action in call.actions
    }


@dataclass(frozen=True, slots=True)
class Operation:
    """Identity and declarations of a single behavior.

    Attributes:
        key: Content identity of this partition within the family.
        capability: Original cluster used to propose aliases.
        names: Original public names, in stable order.
        declarations: Exact normalized function digests bound to this operation.
    """

    key: str
    capability: str
    names: tuple[str, ...]
    declarations: tuple[str, ...]


class Catalog:
    """Index declarations once per distinct inventory and resolve actions at their call cutoff."""

    def __init__(self, evidence: FamilyEvidence) -> None:
        """Start with the alias hints approved by the analysis reader."""
        self._capability = {
            name: cid
            for cid, names in evidence.family.description.aliases.items()
            for name in names
        }
        self._tools: dict[str, JsonObject] = {}
        self._name: dict[str, str] = {}
        self._sets: dict[str, dict[str, str]] = {}
        self._inputs: dict[str, dict[str, str]] = {}
        self._operations: dict[str, Operation] = {}

    def add(self, request: RequestEvidence) -> None:
        """Register only declarations, never granting privileges from observed attempts."""
        last: JsonValue = None
        bindings: dict[str, str] = {}
        pending: dict[str, dict[str, str]] = {}
        for item in (request.input, *(c.input for c in request.calls)):
            if last is not item.tools:
                last = item.tools
                digest = sha256_json(last)
                if digest not in self._sets:
                    entries = {}
                    for tool in normalize_tools(last):
                        fn = tool["function"]
                        assert isinstance(fn, dict) and isinstance(fn["name"], str)
                        name = fn["name"]
                        if name not in self._capability:
                            raise ValueError(
                                "Unknown declaration. Check the approved family inventory."
                            )
                        key = sha256_json(tool)
                        self._tools.setdefault(key, tool)
                        self._name[key] = name
                        entries[name] = key
                    self._sets[digest] = entries
                bindings = self._sets[digest]
            pending[item.input_id] = bindings
        self._inputs.update(pending)

    def partition(self) -> tuple[Operation, ...]:
        """Split incompatible schemas and names that were simultaneously available.

        An embedding cluster proposes candidates. Independently callable tools
        must preserve their own semantics even if they have identical schemas.
        """
        by_shape: dict[tuple[str, str], list[str]] = defaultdict(list)
        used = {key for bindings in self._inputs.values() for key in bindings.values()}
        for key in sorted(used):
            fn = self._tools[key]["function"]
            assert isinstance(fn, dict)
            cid = self._capability[self._name[key]]
            by_shape[cid, sha256_json(validation_shape(fn["parameters"]))].append(key)
        conflicts: set[str] = set()
        for bindings in self._sets.values():
            seen: dict[str, str] = {}
            for name in bindings:
                other = seen.setdefault(self._capability[name], name)
                if other != name:
                    conflicts.update((name, other))
        operations = []
        for (cid, shape), keys in sorted(by_shape.items()):
            variants: dict[str, list[str]] = defaultdict(list)
            for key in keys:
                name = self._name[key]
                variants[name if name in conflicts else ""].append(key)
            for discriminator, ids in sorted(variants.items()):
                op = Operation(
                    stable_id("operation", [cid, shape, discriminator]),
                    cid,
                    tuple(sorted({self._name[k] for k in ids})),
                    tuple(ids),
                )
                operations.append(op)
                self._operations.update(dict.fromkeys(ids, op))
        return tuple(operations)

    def lookup(self, input_id: str, name: str) -> Operation | None:
        """Resolve only a name visible to that invocation."""
        key = self._inputs[input_id].get(name)
        return self._operations[key] if key else None

    def declarations_for(self, member: RequestEvidence) -> set[str]:
        """List exact declarations offered in this request once, regardless of retries."""
        keys = set(self._inputs[member.input.input_id].values())
        for call in member.calls:
            keys.update(self._inputs[call.input.input_id].values())
        return keys

    def definition(self, digest: str) -> JsonObject:
        """Return a catalog entry by its exact normalized declaration digest."""
        return self._tools[digest]

    def declaration(self, input_id: str, name: str) -> JsonObject:
        """Return the exact public function definition for a known name."""
        return self._tools[self._inputs[input_id][name]]

    def defaults(self) -> tuple[JsonObject, ...]:
        """Offer unambiguous schemas for authored tasks, preserving recorded variants separately."""
        choices: dict[str, dict[str, str]] = defaultdict(dict)
        for key, op in sorted(self._operations.items()):
            choices[self._name[key]].setdefault(op.key, key)
        return tuple(
            self._tools[next(iter(ids.values()))]
            for _, ids in sorted(choices.items())
            if len(ids) == 1
        )
