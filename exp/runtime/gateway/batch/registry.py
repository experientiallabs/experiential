"""Compose the default clients for an embedded batch engine."""

from exp.runtime.gateway.batch.anthropic import AnthropicBatchClient
from exp.runtime.gateway.batch.openai import OpenAIBatchClient
from exp.runtime.gateway.batch.openrouter import OpenRouterBatchClient
from exp.runtime.gateway.batch.providers import ProviderBatchClient


def default_batch_clients() -> dict[str, ProviderBatchClient]:
    """Build a fresh client per supported provider without opening connections."""
    return {
        OpenAIBatchClient.provider: OpenAIBatchClient(),
        AnthropicBatchClient.provider: AnthropicBatchClient(),
        OpenRouterBatchClient.provider: OpenRouterBatchClient(),
    }
