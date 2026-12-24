"""Tests for implementation-independent provider HTTP contracts."""

from __future__ import annotations

import subprocess
import sys

import pytest

from exp.runtime.transport.contracts import (
    JsonHttpResponse,
    ProviderTransportError,
    RequestDeadline,
    parse_retry_after,
)


def test_transport_contracts_load_without_provider_or_http_implementations() -> None:
    """Import the contracts and retry helpers before any test fixtures can load clients."""
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys

import exp.runtime.transport.contracts
import exp.runtime.transport.requests
import exp.runtime.transport.retry

implementations = {
    "exp.runtime.models",
    "exp.runtime.transport.adapter",
    "exp.runtime.transport.factory",
    "exp.runtime.transport.httpx_transport",
    "exp.runtime.transport.scripted",
    "httpx",
    "truststore",
}
loaded = implementations.intersection(sys.modules)
assert not loaded, sorted(loaded)
""",
        ],
        check=True,
        timeout=30,
    )


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, None),
        (" 1 ", 1),
        ("0", 0),
        ("-1", None),
        ("1.5", None),
        ("NaN", None),
        ("inf", None),
        ("garbage", None),
        ("Thu, 01 Jan 1970 00:00:12 GMT", 2),
        ("Thu, 01 Jan 1970 00:00:09 GMT", 0),
    ],
)
def test_retry_after_accepts_only_http_dates_or_nonnegative_integers(
    value: str | None, expected: float | None
) -> None:
    """Server timing survives safe parsing without inventing a wait from malformed metadata."""
    assert parse_retry_after(value, now_unix_seconds=10) == expected


@pytest.mark.parametrize("hint", [-1.0, float("nan"), float("inf"), -float("inf")])
def test_invalid_numeric_hints_cannot_create_unbounded_waits(hint: float) -> None:
    """Injected malformed numeric hints are discarded at both explicit transport seams."""
    response = JsonHttpResponse(429, {}, retry_after_seconds=hint)
    error = ProviderTransportError("busy", status_code=429, retry_after_seconds=hint)
    assert response.retry_after_seconds is None
    assert error.retry_after_seconds is None


@pytest.mark.parametrize("status", [200, 400, 500])
def test_trusted_unbilled_flag_is_restricted_to_admission_429(status: int) -> None:
    """A transport cannot accidentally release ordinary successes or unrelated errors."""
    assert not JsonHttpResponse(status, {}, known_unbilled=True).known_unbilled
    assert not ProviderTransportError(
        "response", status_code=status, known_unbilled=True
    ).known_unbilled


@pytest.mark.parametrize("seconds", [float("inf"), float("nan"), -1, 0])
def test_admission_retry_deadline_must_be_finite_and_positive(seconds: float) -> None:
    """Certified unpaid retries cannot turn an infinite deadline into an unbounded loop."""
    with pytest.raises(ValueError, match="finite and positive"):
        RequestDeadline.after(seconds)
    with pytest.raises(ValueError, match="finite and positive"):
        RequestDeadline(seconds)
