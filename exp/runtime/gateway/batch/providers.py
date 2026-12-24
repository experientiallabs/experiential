"""Shared batch provider protocol, poll snapshot and submission outcome."""

from __future__ import annotations

from typing import Protocol

from pydantic import Field

from exp.common.core.artifacts import ContractModel, JsonObject
from exp.runtime.gateway.batch.contracts import (
    BatchJob,
    BatchLine,
    BatchLineResult,
    BatchStatus,
    BatchSurface,
)


class AmbiguousProviderResponse(Exception):
    """A provider accepted the call but its response could not be parsed.

    The provider-side outcome is unknown, so callers must treat the operation
    as possibly performed and never as a definitive rejection.
    """


class ProviderBatchSnapshot(ContractModel):
    """One poll of a provider batch job: status plus progress counts.

    ``cancelled_lines`` counts the lines the provider cut short on a
    cancellation request; it is included in ``failed``. A provider that ends
    a cancelled batch under its ordinary completed status reports the cut
    here, and the engine, which holds the caller's persisted cancellation
    intent, decides whether the job ends CANCELLED or COMPLETED.

    Attributes:
        status: Current stage in the batch lifecycle.
        completed: Number of lines reported as complete. At least 0. Defaults to 0.
        failed: Number of lines ending in failure. At least 0. Defaults to 0.
        cancelled_lines: Number of lines cancelled before completion. At least 0. Defaults to 0.
        results_ready: Whether the upstream result files can be fetched. Defaults to False.
        failure_message: Diagnostic recorded for an unsuccessful operation.
    """

    status: BatchStatus
    completed: int = Field(default=0, ge=0)
    failed: int = Field(default=0, ge=0)
    cancelled_lines: int = Field(default=0, ge=0)
    results_ready: bool = False
    failure_message: str | None = None


class ProviderBatchClient(Protocol):
    """Run asynchronous jobs for one provider, keyed by ``provider``.

    The catalog may narrow the supported ``surfaces`` per model. The engine
    checks ``requires_uniform_model`` before reserving lines and calls
    ``cancel`` only when ``supports_cancel`` is true. Clients serve multiple
    jobs. Each operation releases its transport resources on success or
    failure and uses its API key only for that operation.

    Raise ``BatchSubmitError`` on a provider rejection and
    ``AmbiguousProviderResponse`` for an unreadable success response.
    Transport failures propagate to the engine. A failed poll can be
    retried, while a submission with an unknown outcome must never be
    repeated.
    """

    provider: str
    supports_cancel: bool
    requires_uniform_model: bool
    surfaces: tuple[BatchSurface, ...]

    def line_request(self, line: BatchLine) -> JsonObject:
        """Shape one line locally before reservation or dispatch.

        Raises:
            BatchSubmitError: The provider cannot represent this line.
        """
        ...

    async def submit(self, *, job: BatchJob, api_key: str) -> str:
        """Submit the entire job once and return the provider batch ID."""
        ...

    async def poll(self, *, job: BatchJob, api_key: str) -> ProviderBatchSnapshot:
        """Read the latest status and line counts for a submitted job."""
        ...

    async def results(self, *, job: BatchJob, api_key: str) -> list[BatchLineResult]:
        """Fetch available results by custom ID, including partial terminal jobs.

        Preserve usage for served lines even if response rendering failed.
        The engine can repeat this read while settlement is pending.
        """
        ...

    async def cancel(self, *, job: BatchJob, api_key: str) -> None:
        """Request cancellation, allowing repeated requests until the job ends.

        Raises:
            BatchSubmitError: Cancellation was rejected or is unsupported.
        """
        ...
