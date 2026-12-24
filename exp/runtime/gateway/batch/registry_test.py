"""Exercise default batch clients through the shared provider protocol."""

from __future__ import annotations

from exp.runtime.gateway.batch.providers import ProviderBatchClient
from exp.runtime.gateway.batch.providers_test import _job
from exp.runtime.gateway.batch.registry import default_batch_clients


def test_default_batch_clients_are_independent_per_engine() -> None:
    """Constructing one registry never shares client instances with another."""
    first = default_batch_clients()
    second = default_batch_clients()
    assert set(first) == set(second) == {"openai", "anthropic", "openrouter"}
    for provider, client in first.items():
        assert client.provider == provider
        assert client is not second[provider]


def test_each_provider_shapes_a_chat_line_and_declares_its_capabilities() -> None:
    """All registered clients accept Chat while enforcing their own wire formats."""
    clients: dict[str, ProviderBatchClient] = default_batch_clients()
    assert clients["openai"].surfaces == ("/v1/chat/completions", "/v1/responses")
    for provider, client in clients.items():
        line = _job(provider, surface="/v1/chat/completions").lines[0]
        assert line.surface in client.surfaces
        assert client.supports_cancel == (provider != "openrouter")
        assert client.requires_uniform_model == (provider == "openrouter")
        body = client.line_request(line)
        if provider == "openrouter":
            assert body == line.body
            assert "model" not in body
        else:
            assert body["model"] == line.provider_model
        assert "model" not in line.body
