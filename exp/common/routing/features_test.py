"""Tests for the shared request-visible routing feature boundary."""

import json

from exp.common.models import ModelMessage, ModelRequest
from exp.common.routing import RouterFeatureExtractor
from exp.common.tasks import ToolSchema


def test_request_features_include_only_the_public_fields() -> None:
    """Freeze the complete input to the request embedder."""
    tool = ToolSchema(
        name="lookup",
        description="Look up the customer record.",
        input_schema={"type": "object", "properties": {"customer_id": {"type": "string"}}},
    )
    extractor = RouterFeatureExtractor()
    request_text = extractor.from_request(
        ModelRequest(
            messages=(ModelMessage(role="user", content="Help the customer."),),
            tools=(tool,),
        ),
        initial_context={"customer_id": "123"},
        allowed_tags={"tenant_tier": "standard"},
    )

    assert json.loads(request_text) == {
        "initial_user_intent": "Help the customer.",
        "initial_context": {"customer_id": "123"},
        "tools": [tool.model_dump(mode="json")],
        "allowed_tags": {"tenant_tier": "standard"},
    }


def test_later_assistant_tool_and_user_history_cannot_change_request_features() -> None:
    """Only the first user intent and pre-response request schema reach the router."""
    extractor = RouterFeatureExtractor()
    initial = ModelRequest(messages=(ModelMessage(role="user", content="Initial intent"),))
    continued = ModelRequest(
        messages=(
            *initial.messages,
            ModelMessage(role="assistant", content="candidate response"),
            ModelMessage(role="tool", content="secret result", tool_call_id="call-1"),
            ModelMessage(role="user", content="outcome-bearing follow-up"),
        )
    )

    assert extractor.from_request(initial) == extractor.from_request(continued)
