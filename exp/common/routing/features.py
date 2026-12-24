"""Versioned request features for the gateway selector."""

from __future__ import annotations

from exp.common.core.artifacts import (
    ArtifactId,
    ContractModel,
    JsonObject,
    Sha256,
    canonical_json_bytes,
    sha256_json,
)
from exp.common.models import ModelRequest
from exp.common.tasks import ToolSchema

ROUTER_FEATURE_EXTRACTOR_ID: ArtifactId = "request-visible-v2"
ROUTER_FEATURE_SCHEMA_SHA256: Sha256 = sha256_json(
    {
        "extractor_id": ROUTER_FEATURE_EXTRACTOR_ID,
        "fields": ["initial_user_intent", "initial_context", "tools", "allowed_tags"],
        "tool_fields": ["name", "description", "input_schema"],
        "ordering": "first-user-message-only-tools-by-name-json-keys-sorted",
    }
)


class RouterFeatureRecord(ContractModel):
    """Canonical request-visible content sent to the configured embedding model.

    Attributes:
        initial_user_intent: User objective available at the start of the interaction.
        initial_context: Context visible before the first action.
        tools: Definitions of tools available to the assistant.
        allowed_tags: Tags eligible for inclusion in the routing features.
    """

    initial_user_intent: str
    initial_context: JsonObject
    tools: tuple[ToolSchema, ...]
    allowed_tags: JsonObject


class RouterFeatureExtractor:
    """Render online requests through the frozen feature schema."""

    @property
    def extractor_id(self) -> ArtifactId:
        """Return the stable feature implementation version."""
        return ROUTER_FEATURE_EXTRACTOR_ID

    @property
    def schema_sha256(self) -> Sha256:
        """Return the exact persisted feature schema digest."""
        return ROUTER_FEATURE_SCHEMA_SHA256

    def from_request(
        self,
        request: ModelRequest,
        *,
        initial_context: JsonObject | None = None,
        allowed_tags: JsonObject | None = None,
    ) -> str:
        """Render request-visible live content through the frozen fit-time schema.

        Args:
            request: Provider-neutral messages and tools visible before routing.
            initial_context: Optional policy-approved initial context visible to the live caller.
            allowed_tags: Optional policy-approved routing tags visible to the live caller.

        Returns:
            Deterministic embedding text with no later action, outcome, or episode metadata.

        Raises:
            ValueError: The request has no initial user message.
        """
        initial_user_intent = next(
            (
                message.content
                for message in request.messages
                if message.role == "user" and message.content is not None
            ),
            None,
        )
        if initial_user_intent is None:
            raise ValueError("router feature extraction requires an initial user message")
        record = RouterFeatureRecord(
            initial_user_intent=initial_user_intent,
            initial_context=initial_context or {},
            tools=_ordered_tools(request.tools),
            allowed_tags=allowed_tags or {},
        )
        return self.render(record)

    def render(self, record: RouterFeatureRecord) -> str:
        """Serialize one validated feature record deterministically.

        Args:
            record: Request-visible feature values under the frozen schema.

        Returns:
            Canonical UTF-8 JSON text for the embedding client.
        """
        return canonical_json_bytes(record).decode("utf-8")


def _ordered_tools(tools: tuple[ToolSchema, ...]) -> tuple[ToolSchema, ...]:
    """Canonicalize semantically unordered tool definitions by name."""
    return tuple(sorted(tools, key=lambda tool: tool.name))


def router_feature_token_upper_bound(text: str) -> int:
    """Return the conservative UTF-8 token ceiling used for one router feature.

    Args:
        text: Exact request-visible router feature.

    Returns:
        A byte-count upper bound with fixed request framing allowance.
    """
    return len(text.encode("utf-8")) + 4
