"""Fixed-lifetime routing decisions under repeated reads and competing claims."""

from exp.runtime.gateway.first_turn.contracts import RoutingPin, RoutingPins
from exp.runtime.gateway.first_turn.pins import MemoryRoutingPins


def test_pins_expire_from_first_write_and_evict_oldest() -> None:
    """A read or unsuccessful claim cannot extend a pin's expiry or displace newer entries."""
    now = 0.0
    pins: RoutingPins = MemoryRoutingPins(capacity=2, ttl_seconds=10, clock=lambda: now)
    key = "a" * 64
    fast = RoutingPin(model="fast", score=0.2)
    slow = RoutingPin(model="slow", score=0.8)
    assert pins.claim(key, fast) == (fast, True)
    now = 9
    assert pins.get(key) == fast
    assert pins.claim(key, slow) == (fast, False)
    now = 10
    assert pins.get(key) is None
    assert pins.claim(key, slow) == (slow, True)
    assert pins.claim("b" * 64, fast) == (fast, True)
    assert pins.get(key) == slow
    assert pins.claim("c" * 64, fast) == (fast, True)
    assert pins.get(key) is None
    assert pins.get("b" * 64) == fast
