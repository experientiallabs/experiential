"""Single-attempt JSON HTTP contracts and request deadlines."""

from __future__ import annotations

import math
import re
import sys
import time
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC
from email.utils import parsedate_to_datetime
from typing import Protocol, runtime_checkable

from exp.common.core.artifacts import JsonObject


@dataclass(frozen=True)
class JsonHttpResponse:
    """One decoded HTTP response and explicitly trusted transport facts.

    Attributes:
        status_code: HTTP response status.
        body: Decoded provider object.
        retry_after_seconds: Sanitized server minimum wait, or None when absent or invalid.
        known_unbilled: A trusted adapter certifies this 429 was rejected before any billable
            backend dispatch. Generic HTTP transports never infer this from response headers.
        rejected_body_sha256: Trusted meter's digest of discarded output. Such a receipt
            carries usage but cannot satisfy a request for model content.
    """

    status_code: int
    body: JsonObject
    retry_after_seconds: float | None = None
    known_unbilled: bool = False
    rejected_body_sha256: str | None = None

    def __post_init__(self) -> None:
        """Keep safe numeric delay metadata and restrict admission proof to HTTP 429."""
        if self.rejected_body_sha256 is not None and (
            self.status_code != 200 or not re.fullmatch(r"[0-9a-f]{64}", self.rejected_body_sha256)
        ):
            raise ValueError("Invalid rejected response receipt.")
        object.__setattr__(self, "retry_after_seconds", _safe_retry_delay(self.retry_after_seconds))
        object.__setattr__(
            self, "known_unbilled", self.known_unbilled is True and self.status_code == 429
        )


_ERROR_CODE = re.compile(r"[a-z][a-z0-9_]{0,63}")


class ProviderTransportError(RuntimeError):
    """A sanitized transport failure with safe retry metadata.

    Attributes:
        status_code: Optional HTTP status, absent for an unknown transport outcome.
        retry_after_seconds: Sanitized minimum server wait.
        known_unbilled: Trusted proof this attempt was rejected before billable dispatch.
            It says nothing about earlier attempts in the same logical request.
        error_code: The response's OpenAI-style ``error.code`` when it is a short lowercase
            identifier (such as ``invalid_provider_stream``), else None. Never free text.
        request_sha256: Digest of the exact request body that failed, when the raising client
            knows it, so a caller can tell a resend of the identical request from new work.
    """

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retry_after_seconds: float | None = None,
        known_unbilled: bool = False,
        error_code: str | None = None,
        request_sha256: str | None = None,
    ) -> None:
        """Retain only explicit safe metadata, never raw headers or provider error bodies."""
        super().__init__(message)
        self.status_code = status_code
        self.retry_after_seconds = _safe_retry_delay(retry_after_seconds)
        self.known_unbilled = known_unbilled is True and status_code == 429
        self.error_code = (
            error_code
            if isinstance(error_code, str) and _ERROR_CODE.fullmatch(error_code)
            else None
        )
        self.request_sha256 = request_sha256


def public_error_code(body: JsonObject) -> str | None:
    """The sanitized ``error.code`` identifier of an OpenAI-style error body, if any.

    Args:
        body: Decoded non-success response body.

    Returns:
        The code when it is a short lowercase identifier; None otherwise.
    """
    error = body.get("error")
    code = error.get("code") if isinstance(error, dict) else None
    return code if isinstance(code, str) and _ERROR_CODE.fullmatch(code) else None


def _safe_retry_delay(value: float | None) -> float | None:
    """Accept only finite nonnegative numeric transport hints."""
    return value if value is not None and math.isfinite(value) and value >= 0 else None


def parse_retry_after(value: str | None, *, now_unix_seconds: float | None = None) -> float | None:
    """Parse an RFC Retry-After delay or HTTP date without retaining header content.

    Args:
        value: Raw Retry-After field, or None when absent.
        now_unix_seconds: Optional wall-clock reading for deterministic HTTP-date tests.

    Returns:
        A nonnegative minimum wait, or None for malformed input. Valid enormous delay values
        saturate at the largest finite float so policy rejects them instead of retrying early.
    """
    if value is None:
        return None
    stripped = value.strip()
    if stripped and stripped.isascii() and stripped.isdecimal():
        try:
            seconds = float(stripped)
        except ValueError:
            return None
        return min(seconds, sys.float_info.max)
    try:
        date = parsedate_to_datetime(stripped)
        if date.tzinfo is None:
            date = date.replace(tzinfo=UTC)
        now = time.time() if now_unix_seconds is None else now_unix_seconds
        return _safe_retry_delay(max(0.0, date.timestamp() - now))
    except (ValueError, TypeError, OverflowError):
        return None


class ProviderDeadlineExceeded(TimeoutError):
    """One provider operation exhausted its immutable request-wide deadline."""


@dataclass(frozen=True)
class RequestDeadline:
    """One absolute monotonic deadline shared by queueing, attempts, and backoff.

    Attributes:
        expires_at_monotonic: Deadline measured by the monotonic clock.
    """

    expires_at_monotonic: float

    def __post_init__(self) -> None:
        """Reject a nonpositive absolute deadline that cannot bound execution."""
        if not math.isfinite(self.expires_at_monotonic) or self.expires_at_monotonic <= 0:
            raise ValueError("expires_at_monotonic must be finite and positive")

    @classmethod
    def after(
        cls,
        timeout_seconds: float,
        *,
        now_monotonic: float | None = None,
    ) -> RequestDeadline:
        """Create one absolute deadline from a positive remaining budget.

        Args:
            timeout_seconds: Total request-wide budget in seconds.
            now_monotonic: Optional injected monotonic reading for deterministic tests.

        Returns:
            An immutable deadline at the end of the supplied budget.

        Raises:
            ValueError: The budget is not positive.
        """
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be finite and positive")
        now = time.monotonic() if now_monotonic is None else now_monotonic
        return cls(expires_at_monotonic=now + timeout_seconds)

    def remaining_seconds(self, *, now_monotonic: float | None = None) -> float:
        """Return nonnegative time remaining on the absolute deadline.

        Args:
            now_monotonic: Optional injected monotonic reading for deterministic tests.

        Returns:
            Remaining seconds, clamped to zero after expiry.
        """
        now = time.monotonic() if now_monotonic is None else now_monotonic
        return max(0.0, self.expires_at_monotonic - now)

    def attempt_timeout(
        self,
        maximum_seconds: float | None = None,
        *,
        now_monotonic: float | None = None,
    ) -> float:
        """Return the smaller of the attempt bound and remaining request time.

        Args:
            maximum_seconds: Optional provider-derived bound for this one attempt.
            now_monotonic: Optional injected monotonic reading for deterministic tests.

        Returns:
            A positive timeout for the next attempt.

        Raises:
            ValueError: The optional attempt bound is not positive.
            ProviderDeadlineExceeded: No request-wide time remains.
        """
        if maximum_seconds is not None and maximum_seconds <= 0:
            raise ValueError("maximum_seconds must be positive")
        remaining = self.remaining_seconds(now_monotonic=now_monotonic)
        if remaining <= 0:
            raise ProviderDeadlineExceeded("provider request deadline exceeded")
        return remaining if maximum_seconds is None else min(remaining, maximum_seconds)


class JsonHttpTransport(ABC):
    """Send one blocking request per call, returning every decoded status without retries.

    Implementations inherit this class so a caller can distinguish blocking methods from
    async methods with the same names before dispatch. The caller retains ownership of
    injected clients. Transport failures must omit secrets and provider content.
    """

    @abstractmethod
    def get(
        self,
        url: str,
        *,
        headers: Mapping[str, str],
        timeout_seconds: float,
    ) -> JsonHttpResponse:
        """Read one JSON object from a provider metadata endpoint.

        Args:
            url: Absolute provider endpoint URL.
            headers: Request headers, including provider authentication.
            timeout_seconds: Bounded per-attempt wall-clock timeout.

        Returns:
            The HTTP status and decoded object response.

        Raises:
            ProviderTransportError: The request failed or the endpoint returned non-object JSON.
        """

    @abstractmethod
    def post(
        self,
        url: str,
        *,
        headers: Mapping[str, str],
        payload: JsonObject,
        timeout_seconds: float,
    ) -> JsonHttpResponse:
        """Send JSON and decode a JSON object response.

        Args:
            url: Absolute provider endpoint URL.
            headers: Request headers, including provider authentication.
            payload: JSON request object.
            timeout_seconds: Bounded per-attempt wall-clock timeout.

        Returns:
            The HTTP status and decoded object response.

        Raises:
            ProviderTransportError: The request failed or the endpoint returned non-object JSON.
        """


@runtime_checkable
class AsyncJsonHttpTransport(Protocol):
    """Await one request per call, returning every decoded status without retries.

    Raise ProviderTransportError for network or decoding failures without exposing
    credentials or content. Propagate cancellation to the caller. Cancellation need
    not stop blocking I/O already running in a worker. Injected clients stay open.
    """

    async def get(
        self,
        url: str,
        *,
        headers: Mapping[str, str],
        timeout_seconds: float,
    ) -> JsonHttpResponse:
        """Read one bounded JSON object response."""
        ...

    async def post(
        self,
        url: str,
        *,
        headers: Mapping[str, str],
        payload: JsonObject,
        timeout_seconds: float,
    ) -> JsonHttpResponse:
        """Send one bounded JSON request and decode an object response."""
        ...


ProviderTransport = AsyncJsonHttpTransport | JsonHttpTransport
