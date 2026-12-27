"""Ensure public tool definitions preserve the recorded schema and reject conflicts."""

from unittest.mock import Mock

import pytest

from exp.build.ground.tools import Catalog, normalize_tools, validation_shape


def test_tool_schema_and_conflicts() -> None:
    """Support normalized and chat input, including unused tools."""
    schema = {"type": "object", "properties": {"account": {"type": "string"}}}
    raw = {"name": "search", "description": "Lookup", "input_schema": schema}
    chat = {
        "type": "function",
        "function": {"name": "search", "description": "Lookup", "parameters": schema},
    }
    assert normalize_tools([raw, chat]) == (chat,)
    assert not normalize_tools(None)
    with pytest.raises(ValueError, match="conflicting"):
        normalize_tools([raw, dict(raw, input_schema={})])
    with pytest.raises(ValueError, match="Tool name"):
        normalize_tools([dict(raw, name="unsafe()")])


def test_validation_shape_preserves_instances_and_literal_property_names() -> None:
    """Only annotation keywords at schema positions may differ across aliases."""
    nested = {
        "properties": {
            "rows": {
                "items": {
                    "properties": {"description": {"type": "string", "description": "Spelling A"}}
                }
            }
        },
        "const": {"description": "literal"},
        "enum": [{"description": "literal"}],
    }
    shape = validation_shape(nested)
    assert shape == {
        "properties": {"rows": {"items": {"properties": {"description": {"type": "string"}}}}},
        "const": {"description": "literal"},
        "enum": [{"description": "literal"}],
    }
    assert shape != validation_shape({**nested, "required": ["description"]})
    assert shape != validation_shape({**nested, "const": {"description": "other"}})


def test_rejected_request_does_not_split_otherwise_equivalent_tools() -> None:
    """A rejected call sequence cannot establish simultaneous availability."""
    evidence = Mock()
    evidence.family.description.aliases = {"alias": ("lookup", "fetch")}
    catalog = Catalog(evidence)

    def item(*names: str) -> Mock:
        """Build a single declaration set."""
        return Mock(
            input_id="-".join(names),
            tools=[{"name": n, "input_schema": {"type": "object"}} for n in names],
        )

    for name in ("lookup", "fetch"):
        catalog.add(Mock(input=item(name), calls=()))
    with pytest.raises(ValueError, match="Unknown declaration"):
        catalog.add(Mock(input=item("lookup", "fetch"), calls=[Mock(input=item("outside"))]))
    (op,) = catalog.partition()
    assert set(op.names) == {"lookup", "fetch"}
