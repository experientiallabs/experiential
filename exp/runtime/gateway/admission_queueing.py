"""Per-request admission queueing the data plane reports on a first attempt.

A host that measures accept-to-first-attempt as its own routing cost (the
hosted platform's ``routing_overhead_ms``) cannot otherwise tell its work from
queueing. The native data plane sends two figures on a request's first
``start_attempt`` payload only: ``permit_wait_ms``, its wait for the
post-admission active-dispatch permit, and ``handoff_ms``, the time from
admit's reply to this call (the permit wait included). Both are ``null`` on
every later attempt and absent from an older data plane.

:data:`ADMISSION_QUEUEING` keeps them, with the moment ``start_attempt`` entered
Python, until the host takes them in its own ledger ``start_attempt``. It is
off by default (a host turns it on at boot), bounded (the oldest untaken
record is dropped), content-free, and never on a failure path: a malformed
payload records nothing and the payload passes through unchanged.
"""

from __future__ import annotations

import json
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass

DEFAULT_CAPACITY = 8192
"""Untaken records kept at most; requests that never reserve fall out oldest first."""


@dataclass(frozen=True)
class AdmissionQueueing:
    """Where a request waited between admit's reply and its first reservation.

    Attributes:
        permit_wait_ms: The post-admission active-dispatch permit wait, or
            ``None`` on a route that took no permit.
        handoff_ms: Admit's reply to the first ``start_attempt`` call, the
            permit wait included.
        entered_monotonic: ``time.monotonic()`` when that call entered Python;
            the host's own reservation stamp minus this is its selection time.
    """

    permit_wait_ms: int | None
    handoff_ms: int | None
    entered_monotonic: float


class AdmissionQueueingMarks:
    """A bounded, thread-safe record of first-attempt queueing, keyed by request id."""

    def __init__(self, capacity: int = DEFAULT_CAPACITY) -> None:
        """Start disabled and empty."""
        self.enabled = False
        self._capacity = capacity
        self._records: OrderedDict[str, AdmissionQueueing] = OrderedDict()
        self._lock = threading.Lock()

    def note(self, argument: str) -> str:
        """Record a first attempt's queueing from its payload; return the payload unchanged."""
        if not self.enabled or '"handoff_ms":' not in argument or '"handoff_ms":null' in argument:
            return argument
        entered = time.monotonic()
        try:
            data = json.loads(argument)
            request_id = data["request_id"]
            handoff = data["handoff_ms"]
            permit = data.get("permit_wait_ms")
        except (ValueError, KeyError, TypeError):
            return argument
        if (
            not isinstance(request_id, str)
            or not _whole(handoff)
            or not (permit is None or _whole(permit))
        ):
            return argument
        record = AdmissionQueueing(
            permit_wait_ms=permit, handoff_ms=handoff, entered_monotonic=entered
        )
        with self._lock:
            self._records[request_id] = record
            while len(self._records) > self._capacity:
                self._records.popitem(last=False)
        return argument

    def take(self, request_id: str) -> AdmissionQueueing | None:
        """Remove and return the request's record, if the data plane sent one."""
        with self._lock:
            return self._records.pop(request_id, None)


def _whole(value: object) -> bool:
    """Whether ``value`` is a non-negative integer (never a bool)."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


ADMISSION_QUEUEING = AdmissionQueueingMarks()
"""The process's record; the hosted ledger enables it and takes from it."""
