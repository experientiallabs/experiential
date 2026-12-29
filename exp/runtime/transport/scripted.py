"""Deterministic blocking and async provider transports for request assertions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import NamedTuple

from exp.common.core.artifacts import JsonObject
from exp.runtime.transport.contracts import JsonHttpResponse, JsonHttpTransport


class RecordedRequest(NamedTuple):
    """One request a scripted transport served, kept for wire assertions in tests.

    The payload is the JSON body a POST sent; GET reads record an empty object.
    """

    url: str
    headers: Mapping[str, str]
    payload: JsonObject


class _Script:
    """Record each attempt and consume one ordered response or exception."""

    def __init__(self, responses: Sequence[JsonHttpResponse | Exception] = ()) -> None:
        """Keep an empty script as a guard against any unexpected provider I/O."""
        self._responses = list(responses)
        self.requests: list[RecordedRequest] = []
        self.timeouts: list[float] = []

    def _answer(
        self, url: str, headers: Mapping[str, str], payload: JsonObject, timeout_seconds: float
    ) -> JsonHttpResponse:
        """Record the request before returning the response or raising the scripted error."""
        self.requests.append(RecordedRequest(url, dict(headers), payload))
        self.timeouts.append(timeout_seconds)
        if not self._responses:
            raise AssertionError("test made an unexpected provider request")
        answer = self._responses.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


class ScriptedJsonTransport(_Script, JsonHttpTransport):
    """Serve one scripted answer for each blocking request."""

    def get(
        self,
        url: str,
        *,
        headers: Mapping[str, str],
        timeout_seconds: float,
    ) -> JsonHttpResponse:
        """Record a GET with an empty payload and consume one answer."""
        return self._answer(url, headers, {}, timeout_seconds)

    def post(
        self,
        url: str,
        *,
        headers: Mapping[str, str],
        payload: JsonObject,
        timeout_seconds: float,
    ) -> JsonHttpResponse:
        """Record a POST with its supplied payload and consume one answer."""
        return self._answer(url, headers, payload, timeout_seconds)


class ScriptedAsyncJsonTransport(_Script):
    """Serve one scripted answer for each awaited request."""

    async def get(
        self,
        url: str,
        *,
        headers: Mapping[str, str],
        timeout_seconds: float,
    ) -> JsonHttpResponse:
        """Record a GET with an empty payload and consume one answer."""
        return self._answer(url, headers, {}, timeout_seconds)

    async def post(
        self,
        url: str,
        *,
        headers: Mapping[str, str],
        payload: JsonObject,
        timeout_seconds: float,
    ) -> JsonHttpResponse:
        """Record a POST with its supplied payload and consume one answer."""
        return self._answer(url, headers, payload, timeout_seconds)
