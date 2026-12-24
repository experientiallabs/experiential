"""Discovery, usage, metrics, and lifecycle callbacks for the native bridge.

:class:`NativeObservabilityMixin` carries the content-free read-side
callbacks of :class:`~exp.runtime.gateway.native_bridge.NativeControlPlane`:
granted-model discovery, the usage report, the composed metrics snapshot,
readiness, and per-worker resource release. The mixin owns no state; it reads
the control plane's bound components and accounting registry, so the bridge
module keeps only the request-serving authority path.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from typing import TYPE_CHECKING

from exp.common.core.artifacts import JsonObject
from exp.common.sqlite.connection import close_idle_connections
from exp.runtime.gateway.discovery import (
    public_model_list,
    public_model_object,
    require_granted_authority,
)
from exp.runtime.gateway.lane_share import LaneShareCounter
from exp.runtime.gateway.native_accounting import (
    NativeAttemptAccounting,
    NativeBridgeError,
)
from exp.runtime.gateway.native_accounting import (
    authority_error as _authority_error,
)
from exp.runtime.gateway.native_accounting_recovery import recovery_drained
from exp.runtime.gateway.native_components import LedgerCallbackCleanup, NativeGatewayComponents
from exp.runtime.gateway.native_metrics_text import render_metrics_text
from exp.runtime.gateway.reservation_segment_memo import SEGMENT_MEMO
from exp.runtime.gateway.usage import (
    GatewayUsageReport,
    UsageSnapshotSource,
    read_usage_report,
    usage_html,
)
from exp.runtime.openai_protocol.errors import OpenAIProtocolError

if TYPE_CHECKING:
    from exp_gateway_native import CaptureCollector

    from exp.runtime.gateway.guardrails.enforcement import GuardrailEngine
    from exp.runtime.gateway.native_capture import CaptureController
    from exp.runtime.gateway.video.engine import VideoEngine


class NativeObservabilityMixin:
    """Content-free read-side callbacks shared by the native control plane."""

    _components: NativeGatewayComponents
    _accounting: NativeAttemptAccounting
    _data_plane_metrics: Callable[[], str] | None
    _usage_reporter: Callable[[], JsonObject] | None
    _readiness_probe: Callable[[], bool] | None
    _guardrails: GuardrailEngine | None
    _background_recovery: bool
    _videos: VideoEngine | None
    _request_timeout_seconds: float
    _capture: CaptureController | None

    @property
    def capture_collector(self) -> CaptureCollector | None:
        """Return this instance's collector for its native execution binding."""
        return None if self._capture is None else self._capture.native

    @property
    def request_timeout_seconds(self) -> float:
        """Return the per-request budget shared with the data plane."""
        return self._request_timeout_seconds

    @property
    def reconciled_expired_requests(self) -> int:
        """Return crashed requests reconciled at startup."""
        return self._components.reconciled_expired_requests

    @property
    def reconciled_unknown_attempts(self) -> int:
        """Return crashed attempts reconciled at startup."""
        return self._components.reconciled_unknown_attempts

    def models(self, argument: str) -> str:
        """Return the granted model list body for one authenticated key."""
        data = json.loads(argument)
        try:
            authorities = self._components.store.granted_alias_authorities(raw_key=data["raw_key"])
            body = public_model_list(authorities)
        except Exception as exc:  # noqa: BLE001 - boundary sanitizes every failure.
            raise _authority_error(exc) from exc
        return json.dumps(body, separators=(",", ":"))

    def model_detail(self, argument: str) -> str:
        """Return one granted model object or the shared no-oracle 404."""
        data = json.loads(argument)
        try:
            authorities = self._components.store.granted_alias_authorities(raw_key=data["raw_key"])
            authority = require_granted_authority(authorities, data["model_id"])
            body = public_model_object(authority)
        except Exception as exc:  # noqa: BLE001 - boundary sanitizes every failure.
            raise _authority_error(exc) from exc
        return json.dumps(body, separators=(",", ":"))

    def usage_json(self, argument: str) -> str:
        """Return the content-free usage report body.

        Args:
            argument: JSON object with an optional ``raw_key``. A presented
                key scopes the report to its owning identity; an absent key
                returns the organization-wide report.

        Returns:
            The schema-versioned usage report as one JSON object.

        Raises:
            NativeBridgeError: The key is invalid or native usage reporting is disabled.
        """
        if self._usage_reporter is not None:
            return json.dumps(self._usage_reporter(), separators=(",", ":"))
        report = self._usage_report(argument)
        return json.dumps(report.model_dump(mode="json"), separators=(",", ":"))

    def usage_page(self, argument: str) -> str:
        """Return the content-free usage page rendering.

        Args:
            argument: JSON object with an optional ``raw_key``, scoped exactly
                like :meth:`usage_json`.

        Returns:
            JSON object with one ``html`` field holding the rendered page.

        Raises:
            NativeBridgeError: The key is invalid or native usage reporting is disabled.
        """
        report = self._usage_report(argument)
        return json.dumps({"html": usage_html(report)}, separators=(",", ":"))

    def _usage_report(self, argument: str) -> GatewayUsageReport:
        """Read the usage report for one optionally key-scoped callback.

        Args:
            argument: JSON object with an optional ``raw_key``.

        Returns:
            The organization-wide report, or the report scoped to the
            presented key's identity.

        Raises:
            NativeBridgeError: The key is invalid or native usage reporting is disabled.
        """
        data = json.loads(argument)
        raw_key = data.get("raw_key")
        identity_id: str | None = None
        if raw_key is not None:
            try:
                _, identity_id = self._components.store.authenticated_identity(raw_key=str(raw_key))
            except Exception as exc:  # noqa: BLE001 - boundary sanitizes every failure.
                raise _authority_error(exc) from exc
        ledger = self._components.ledger
        if not isinstance(ledger, UsageSnapshotSource):
            raise NativeBridgeError(
                OpenAIProtocolError(
                    status_code=404,
                    code="not_found",
                    message="Usage reports are not enabled on this gateway.",
                )
            )
        return read_usage_report(
            ledger,
            organization_id=self._components.organization_id,
            identity_id=identity_id,
        )

    def lane_share_counters(self, *, per_rung: bool = False) -> list[LaneShareCounter]:
        """Return strict lane share counts per (rung, organization), or per rung.

        Args:
            per_rung: Return each rung's aggregate (``organization_id=None``)
                instead of the per-organization entries (at most
                ``lane_share.SHARE_COUNTER_ORGANIZATIONS_PER_RUNG`` per rung).

        Returns:
            Monotonic counters for this worker since start; empty while strict
            lane share is off.
        """
        return self._accounting.loads.share_counters(per_rung=per_rung)

    def metrics_snapshot(self) -> JsonObject:
        """Compose the one content-free observability snapshot.

        ``data_plane`` carries the native engine's registry when a provider
        is bound, otherwise ``None``; ``control_plane`` carries this bridge's
        own sweep recoveries, in-flight registry size, reconciliation counts,
        and accounting health. The native ``/metrics.json`` route serves
        exactly this body; ``/metrics`` serves its Prometheus text rendering.
        """
        data_plane: JsonObject | None = None
        if self._data_plane_metrics is not None:
            data_plane = json.loads(self._data_plane_metrics())
        retained_replayed, abandoned_cancelled, inflight = self._accounting.counters()
        lead_rungs_skipped, dead_rungs_skipped = self._accounting.admission_rung_skips()
        rung_sheds, rung_overflows, rung_refusals = self._accounting.rung_admission_counters()
        rate_limit_sheds, fresh_session_spills = self._accounting.rung_rate_counters()
        throttles_surfaced, throttles_failed_over, throttle_backoffs, throttle_backoffs_forced = (
            self._accounting.throttle_cache_counters()
        )
        share_rungs = self._accounting.loads.share_counters(per_rung=True)
        memo_hits, memo_misses = SEGMENT_MEMO.counters()
        control_plane: JsonObject = {
            "sweep_retained_settlements_replayed": retained_replayed,
            "sweep_abandoned_attempts_cancelled": abandoned_cancelled,
            "admission_dead_rungs_skipped": dead_rungs_skipped,
            "admission_lead_rungs_skipped": lead_rungs_skipped,
            "admission_parameter_coercions": self._accounting.admission_parameter_coercions(),
            "rung_admission_sheds": rung_sheds,
            "rung_saturated_overflows": rung_overflows,
            "rung_saturation_refusals": rung_refusals,
            # Strict lane share (lane_share): worker totals render as text; the
            # per-rung split stays JSON-only, like the learned ceilings.
            "rung_share_refusals": sum(counter.share_refusals for counter in share_rungs),
            "rung_share_borrows": sum(counter.share_borrows for counter in share_rungs),
            "rung_share_counters": {
                f"{counter.deployment_id}:{counter.connection[:8]}": {
                    "share_refusals": counter.share_refusals,
                    "share_borrows": counter.share_borrows,
                }
                for counter in share_rungs
            },
            "rung_rate_limit_sheds": rate_limit_sheds,
            "rung_fresh_session_spills": fresh_session_spills,
            # Cache-stakes throttle dispositions on pools authoring a
            # throttle_cache_threshold; the surfaced branch reserves no
            # further attempt row, so this counter is its worker-side trace.
            "throttle_surfaced_cache_preserving": throttles_surfaced,
            "throttle_failover_cold": throttles_failed_over,
            # Post-backoff redials of a throttled rung on pools authoring a
            # throttle_redial schedule; each also lands as an attempt row.
            "throttle_backoff_redials": throttle_backoffs,
            # The subset of those redials the warm rung's own dispatch-policy
            # facts shed and the accounting force-admitted there anyway; the
            # attempt row stays throttle_backoff, so this is its only trace.
            "throttle_backoff_forced_admissions": throttle_backoffs_forced,
            # Reservation segment memo (process-wide; zero while its switch is off).
            "reservation_segment_memo_hits": memo_hits,
            "reservation_segment_memo_misses": memo_misses,
            "sticky_spill_bindings": self._accounting.sticky.size(),
            # Live learned request ceilings keyed by rung (JSON snapshot only;
            # the Prometheus rendering stays worker-global counters so no
            # per-rung label cardinality is exported).
            "rung_learned_ceilings": self._accounting.loads.learned_ceilings(),
            "inflight_attempts": inflight,
            "reconciled_expired_requests": self._components.reconciled_expired_requests,
            "reconciled_unknown_attempts": self._components.reconciled_unknown_attempts,
            "accounting_healthy": self._accounting.accounting_healthy,
            "accounting_fenced_organizations": len(self._accounting.fenced_organizations()),
            "observation_recording_dropped": (
                0 if self._guardrails is None else self._guardrails.observation_recording_dropped
            ),
            "observation_recording_failed": (
                0 if self._guardrails is None else self._guardrails.observation_recording_failed
            ),
        }
        return {"data_plane": data_plane, "control_plane": control_plane}

    def metrics_json(self, argument: str) -> str:
        """Return the content-free metrics snapshot body for the data plane."""
        del argument
        return json.dumps(self.metrics_snapshot(), separators=(",", ":"))

    def metrics_text(self, argument: str) -> str:
        """Return ``{"text": ...}`` holding the snapshot's Prometheus exposition."""
        del argument
        text = render_metrics_text(self.metrics_snapshot())
        return json.dumps({"text": text}, separators=(",", ":"))

    def readiness(self, argument: str) -> str:
        """Return whether this instance's composition accounting can still land writes.

        Only a process-wide failure (the composition's durable writer or store
        cannot commit) fails readiness closed. One organization's retained terminal
        writes fence only that organization's admission, never the worker.
        A host composing several instances owns process readiness separately.
        """
        del argument
        try:
            if not self._components.accounting_healthy:
                return "false"
        except Exception:  # noqa: BLE001 - readiness fails closed at the boundary.
            return "false"
        if self._readiness_probe is not None:
            try:
                return "true" if self._readiness_probe() else "false"
            except Exception:  # noqa: BLE001 - readiness fails closed at the boundary.
                return "false"
        return "true"

    def close(self, timeout_seconds: float = 10.0) -> bool:
        """Stop background recovery after the native data plane has drained."""
        if not 0 <= timeout_seconds <= 300:
            raise ValueError("gateway shutdown timeout must be between zero and 300 seconds")
        deadline = time.monotonic() + timeout_seconds
        videos_closed = self._videos is None or self._videos.close(timeout_seconds)
        accounting_closed = self._accounting.close(max(0.0, deadline - time.monotonic()))
        return videos_closed and accounting_closed

    @property
    def accounting_drained(self) -> bool:
        """Whether this instance owns no accepted work or accounting write still in progress.

        A host must also stop new execution before closing an idle instance. A
        durable acknowledgment can finish this lifetime while its ledger retains
        an unresolved financial hold for a later authoritative usage receipt.
        Durable open video jobs still need this instance's poller. Explicit
        process close may preserve them for restart instead of waiting for renders.
        """
        return recovery_drained(self._accounting) and (self._videos is None or self._videos.idle)

    def recover_accounting(self) -> None:
        """Run one bounded recovery pass when the host explicitly owns its scheduling.

        Calls on one instance must be serialized. Recovery must continue while
        accepted work or failed writes remain, even after its HTTP callers leave.
        """
        if self._background_recovery:
            raise RuntimeError("this control plane already owns a background recovery thread")
        self._accounting.sweep_expired()

    def close_thread_resources(self, argument: str) -> str:
        """Release resources cached by the calling callback worker.

        The data plane pins control-plane callbacks to a fixed pool of worker
        threads. The individual process bridge calls this when a worker exits;
        a host-bound target calls it after each callback, before releasing its
        execution lease. A shared worker cannot retain an idle target's SQLite
        connections after the host retires that target.

        Args:
            argument: Empty JSON object, matching the callback shape.

        Returns:
            JSON object reporting the number of connections closed.
        """
        del argument
        ledger = self._components.ledger
        if isinstance(ledger, LedgerCallbackCleanup):
            ledger.release_callback_resources()
        return json.dumps({"closed_connections": close_idle_connections()}, separators=(",", ":"))
