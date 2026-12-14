"""Stable capability identity for frozen gateway routing candidates."""

from __future__ import annotations

from exp.common.core.artifacts import Sha256, sha256_json
from exp.common.models.model import ModelCapabilities


def router_candidate_capabilities_sha256(capabilities: ModelCapabilities) -> Sha256:
    """Hash the exact non-price candidate execution contract.

    Unknown tool support hashes as its own tri-state value: runtime dispatch treats unknown
    support permissively and an explicit ``False`` as a hard denial, so moving between them is
    a semantic change that must invalidate frozen plans and policies.

    Args:
        capabilities: Explicit current candidate capability declaration.

    Returns:
        Versioned digest pinned by the routing policy.
    """
    return sha256_json(
        {
            "version": "router-candidate-capabilities-v1",
            "supports_completions": capabilities.supports_completions,
            "supports_tools": capabilities.supports_tools,
            "supports_structured_output": capabilities.supports_structured_output,
            "context_window_tokens": capabilities.context_window_tokens,
            "maximum_output_tokens": capabilities.maximum_output_tokens,
        }
    )
