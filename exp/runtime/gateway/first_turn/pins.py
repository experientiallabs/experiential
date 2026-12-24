"""Bounded process-local first-turn pins for a single gateway worker."""

from __future__ import annotations

import math
import threading
import time
from collections import OrderedDict
from collections.abc import Callable

from exp.common.core.artifacts import Sha256
from exp.runtime.gateway.first_turn.contracts import RoutingPin


class MemoryRoutingPins:
    """Thread-safe first-writer-wins storage with fixed expiry and oldest-first eviction."""

    def __init__(
        self,
        *,
        capacity: int = 1024,
        ttl_seconds: float = 86_400,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Create an empty store.

        Args:
            capacity: Maximum number of retained choices.
            ttl_seconds: Lifetime from first insertion, at most one day.
            clock: Monotonic clock in seconds.

        Raises:
            ValueError: Capacity or lifetime is outside the supported range.
        """
        if capacity < 1 or not math.isfinite(ttl_seconds) or not 0 < ttl_seconds <= 86_400:
            raise ValueError("Use a positive capacity and a pin lifetime of at most one day.")
        self._capacity = capacity
        self._ttl = ttl_seconds
        self._clock = clock
        self._lock = threading.Lock()
        self._entries: OrderedDict[Sha256, tuple[float, RoutingPin]] = OrderedDict()

    def _live(self, key: Sha256, now: float) -> RoutingPin | None:
        """Check a single entry under the lock, dropping it when expired."""
        entry = self._entries.get(key)
        if entry is None:
            return None
        expires, pin = entry
        if expires > now:
            return pin
        del self._entries[key]
        return None

    def get(self, key: Sha256) -> RoutingPin | None:
        """Return a live pin without renewing its lifetime."""
        with self._lock:
            return self._live(key, self._clock())

    def claim(self, key: Sha256, proposal: RoutingPin) -> tuple[RoutingPin, bool]:
        """Keep the first live choice and report whether this caller inserted it."""
        with self._lock:
            now = self._clock()
            if (winner := self._live(key, now)) is not None:
                return winner, False
            self._entries[key] = (now + self._ttl, proposal)
            if len(self._entries) > self._capacity:
                self._entries.popitem(last=False)
            return proposal, True
