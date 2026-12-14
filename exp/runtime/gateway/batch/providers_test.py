"""Shared provider job fixtures and batch import checks."""

from __future__ import annotations

import subprocess
import sys
from datetime import UTC, datetime, timedelta

from exp.runtime.gateway.batch.contracts import (
    BatchCounts,
    BatchJob,
    BatchLine,
    BatchSurface,
)


def _job(
    provider: str,
    lines: int = 2,
    provider_batch_id: str | None = "pb_1",
    surface: BatchSurface | None = None,
) -> BatchJob:
    """Build one submitted job fixture for the given provider."""
    created = datetime(2026, 9, 1, tzinfo=UTC)
    if surface is None:
        surface = "/v1/messages" if provider == "anthropic" else "/v1/chat/completions"
    return BatchJob(
        batch_id="batch_t",
        organization_id="org_a",
        identity_id="id_a",
        surface=surface,
        provider=provider,
        credential_reference="secret://fixture",
        provider_batch_id=provider_batch_id,
        input_file_id="file_t",
        counts=BatchCounts(total=lines),
        lines=tuple(
            BatchLine(
                custom_id=f"line-{index}",
                surface=surface,
                model="model-batch",
                provider_model="prov/model:batch",
                body={"messages": [{"role": "user", "content": f"hi {index}"}], "max_tokens": 16},
                estimated_input_tokens=4,
                maximum_output_tokens=16,
            )
            for index in range(lines)
        ),
        created_at=created,
        expires_at=created + timedelta(hours=24),
    )


def test_batch_contracts_and_engine_load_without_provider_implementations() -> None:
    """Catch adapter imports through the package initializer in a fresh process."""
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys

import exp.runtime.gateway.batch.contracts
import exp.runtime.gateway.batch.engine
import exp.runtime.gateway.batch.interfaces
import exp.runtime.gateway.batch.providers

implementations = {
    "exp.runtime.gateway.batch.anthropic",
    "exp.runtime.gateway.batch.line_wire",
    "exp.runtime.gateway.batch.openai",
    "exp.runtime.gateway.batch.openrouter",
    "exp.runtime.gateway.batch.provider_http",
    "exp.runtime.gateway.batch.provider_results",
    "exp.runtime.gateway.batch.registry",
    "exp.runtime.models.providers",
    "httpx",
}
loaded = implementations.intersection(sys.modules)
assert not loaded, sorted(loaded)
""",
        ],
        check=True,
        timeout=30,
    )
