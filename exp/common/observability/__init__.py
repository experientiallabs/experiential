"""Metadata-only anonymous product telemetry."""

from exp.common.observability.telemetry import (
    capture,
    capture_completion_once,
)

__all__ = [
    "capture",
    "capture_completion_once",
]
