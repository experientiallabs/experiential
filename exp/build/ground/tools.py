"""Normalize the public tool definitions available to a family simulator."""

from __future__ import annotations

import re

from pydantic import JsonValue

from exp.build.analyze.contracts import RequestEvidence
from exp.common.core.artifacts import JsonObject
from exp.common.traces.ingest.trace_extensions import collect_tools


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
