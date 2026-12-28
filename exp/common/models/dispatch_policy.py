"""Authored per-rung dispatch policy: bounds, rate windows, and affinity.

One nested, fully defaulted model hung off ``GatewayDeploymentMetadata``. It
is additive-defaulted on purpose: an unauthored rung contributes zero identity
bytes under the catalog's exclude-defaults digest, so adding this surface
moves no snapshot digests and needs no schema-version bump; authoring a value
is a real catalog change and produces a new content address.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from exp.common.core.artifacts import ContractModel

FailoverMode = Literal["maximize_availability", "maximize_cache", "maximize_cache_affinity"]
SaturationPolicy = Literal["overflow", "refuse"]
"""How a pool's waterfall orders its rungs and reacts to a failed attempt.

``maximize_availability`` (the default, historical behavior) fails over to the
next rung on any failover-eligible error. ``maximize_cache`` does NOT fail over on
a throttle (429) -- it returns the throttle so the caller retries the warm rung
after backoff, preserving its prompt cache rather than restarting cold on another
provider -- while STILL failing over on operational deadness
(auth/not-found/5xx/transport) and on a stalled lane (a first-byte or
header-phase timeout that never answered), for which there is no warm cache to
preserve. A genuinely retryable timeout (provider 408) redials the warm rung in
both modes. Client errors reject without failover in both modes.

``maximize_cache_affinity`` keeps availability-style failover (a throttle DOES
fail over: the deterministic alternate builds warm cache instead of the caller
waiting out a backoff) but replaces the certified initial rung order with a
per-request weighted rendezvous hash of the request's stable affinity
fingerprint, so every worker independently sends one conversation to the same
rung and, when that rung sheds or dies, to the same alternate. Rung weights
come from each deployment's authored ``GatewayRungDispatchPolicy``.

Widening this literal is deployment-ordered, like every catalog vocabulary
change: a new value may be AUTHORED only after every serving worker runs a
build that parses it, because an older worker rejects the unknown value at
hydration and fails that alias closed (the per-alias fail-safe excludes the
alias; the worker still serves everything else). The hosted platform is the
only author and its release contract pins this order: engine release, then
fleet-wide pin bump, then the catalog opt-in.
"""


class GatewayThrottleRedialPolicy(ContractModel):
    """Authored per-pool backoff-and-redial schedule for provider throttles.

    When a pool authors this policy, a throttle (429 or overload) on a rung
    whose warm cache is worth waiting for is no longer failed over or
    surfaced on its first occurrence: the data plane waits with exponential
    backoff and re-dials the SAME rung, up to ``max_attempts`` redials per
    rung, before the ladder advances to the next certified rung, and a
    throttle surfaces to the caller only once every rung is exhausted. Each
    redial waits ``base_delay_ms * 2**n`` milliseconds (``n`` counting from
    zero, equal-jittered, capped at ``max_delay_ms``), or the provider's own
    ``Retry-After`` when it is longer and still within ``max_delay_ms``. A
    ``Retry-After`` above ``max_delay_ms`` means the rung is out for longer
    than the pool is willing to wait, so the ladder advances instead of
    waiting. A wait never exceeds the rung's first-byte allowance or what
    the request deadline leaves for the redial itself.

    Unauthored (``None`` on the pool) keeps the historical behavior exactly:
    a throttle is failover-only and the pool's ``failover_mode`` and
    ``throttle_cache_threshold`` decide between surfacing and cold failover.
    Additive-defaulted like every dispatch control: an unauthored pool
    contributes zero identity bytes under the exclude-defaults digest.

    Attributes:
        max_attempts: Redials of the throttled rung after its throttled dispatch, per rung. Every
            redial is a durably reserved attempt row disclosed as ``throttle_backoff``; the
            request's hard total attempt cap still bounds the whole ladder, so a deep ladder with
            many redials per rung may not reach its last rung.
        base_delay_ms: Wait before the first redial, in milliseconds; each later redial doubles it.
        max_delay_ms: Ceiling on any single wait, in milliseconds, including a provider
            ``Retry-After``.
    """

    max_attempts: int = Field(ge=1, le=6)
    base_delay_ms: int = Field(ge=1, le=60_000)
    max_delay_ms: int = Field(ge=1, le=120_000)

    @model_validator(mode="after")
    def _require_ordered_delays(self) -> GatewayThrottleRedialPolicy:
        """Reject a ceiling below the first wait, which would make every redial impossible."""
        if self.max_delay_ms < self.base_delay_ms:
            raise ValueError("max_delay_ms must be at least base_delay_ms")
        return self


FleetSaturationPolicy = Literal["spill", "queue", "refuse"]
# The host defaults of the two arrival windows; validation compares effective values.
FLEET_ARRIVAL_FAST_DEFAULT_SECONDS = 30
FLEET_ARRIVAL_SLOW_DEFAULT_SECONDS = 300


class GatewayFleetLanePolicy(ContractModel):
    """Authored fleet-wide limits for one lane: the operator's own hard ceiling.

    These are limits WE impose, never a provider hint, so they hold even when
    the provider accepts everything. The host paces dispatches onto the lane
    (one every ``60 / requests_per_minute`` seconds on average, with
    ``burst_requests`` extra allowed back to back), weighs a token budget the
    same way, and caps the lane's fleet-wide in-flight count, either at a fixed
    ``max_inflight`` or automatically from live estimates of the lane's
    arrival rate and request durations (``inflight_auto``). Hard caps always
    win over estimates. What the host does at a limit is ``saturation``. The
    estimator knobs are host defaults when unset. Every field is optional and
    the whole policy is opt-in: an unauthored rung contributes zero identity
    bytes.

    Attributes:
        requests_per_minute: Fleet-wide dispatches per minute; ``None`` = no
            request pace.
        tokens_per_minute: Fleet-wide input plus output tokens per minute;
            ``None`` = no token pace. A dispatch is counted at its worst-case
            reservation at admission and credited back to its real usage when
            it settles.
        burst_requests: Dispatches allowed back to back above the steady pace
            (host default 2). Needs ``requests_per_minute``.
        max_inflight: Fixed cap on the lane's fleet-wide in-flight dispatches;
            ``None`` = none.
        inflight_auto: Cap in-flight automatically at the ``confidence``
            quantile of the count a lane running at its pace holds (Little's
            law: mean ``rate * avg_duration``, Poisson-distributed). Needs
            ``requests_per_minute``. With ``max_inflight`` too, the lower binds.
        inflight_headroom: Extra fraction on the automatic cap (host default
            0). Needs ``inflight_auto``.
        confidence: Probability the estimate-based checks hold with (host
            default 0.95).
        horizon_seconds: How far ahead the host's in-flight prediction looks
            (host default 5 s).
        arrival_fast_seconds: Window of the fast arrival-rate estimate (host
            default 30 s); shorter than the effective slow window.
        arrival_slow_seconds: Window of the slow arrival-rate estimate (host
            default 300 s).
        throttle_backoff_factor: Optional extra slowdown on a provider
            throttle; ``None`` = off (the default). Each throttle pushes the
            lane's next dispatch later by ``factor`` steady intervals
            (doubling on consecutive throttles). It only ever slows the lane,
            never lets it exceed the authored limits. Needs
            ``requests_per_minute`` (the interval it scales).
        saturation: At a limit: ``spill`` to the next sibling rung (the
            default), ``queue`` (wait up to ``queue_milliseconds`` for the next
            slot, never past the request's deadline, then spill), or ``refuse``
            (answer the caller ``lane_saturated`` without trying siblings).
        queue_milliseconds: Longest a ``queue`` dispatch waits for its slot;
            required by ``queue`` and only by it.
    """

    requests_per_minute: int | None = Field(default=None, ge=1, le=1_000_000)
    tokens_per_minute: int | None = Field(default=None, ge=1, le=10_000_000_000)
    burst_requests: int | None = Field(default=None, ge=0, le=1_000)
    max_inflight: int | None = Field(default=None, ge=1, le=1_000_000)
    inflight_auto: bool = False
    inflight_headroom: float | None = Field(default=None, ge=0, le=10, allow_inf_nan=False)
    confidence: float | None = Field(default=None, ge=0.5, le=0.999, allow_inf_nan=False)
    horizon_seconds: float | None = Field(default=None, gt=0, le=600, allow_inf_nan=False)
    arrival_fast_seconds: int | None = Field(default=None, ge=1, le=3_600)
    arrival_slow_seconds: int | None = Field(default=None, ge=1, le=86_400)
    throttle_backoff_factor: float | None = Field(default=None, gt=0, le=64, allow_inf_nan=False)
    saturation: FleetSaturationPolicy = "spill"
    queue_milliseconds: int | None = Field(default=None, ge=1, le=10_000)

    @model_validator(mode="after")
    def _require_coherent_limits(self) -> GatewayFleetLanePolicy:
        """Reject a policy that limits nothing or names a knob without what it scales."""
        if (
            self.requests_per_minute is None
            and self.tokens_per_minute is None
            and self.max_inflight is None
        ):
            raise ValueError(
                "a fleet policy needs requests_per_minute, tokens_per_minute or max_inflight"
            )
        if self.requests_per_minute is None:
            # Explicit None checks: an authored burst of 0 is still authored.
            authored = {
                "inflight_auto": self.inflight_auto,
                "burst_requests": self.burst_requests is not None,
                "throttle_backoff_factor": self.throttle_backoff_factor is not None,
            }
            for name, present in authored.items():
                if present:
                    raise ValueError(f"{name} needs requests_per_minute (the pace it scales)")
        if self.inflight_headroom is not None and not self.inflight_auto:
            raise ValueError("inflight_headroom needs inflight_auto")
        if (self.saturation == "queue") != (self.queue_milliseconds is not None):
            raise ValueError("queue_milliseconds is required by saturation=queue and only by it")
        fast = self.arrival_fast_seconds or FLEET_ARRIVAL_FAST_DEFAULT_SECONDS
        slow = self.arrival_slow_seconds or FLEET_ARRIVAL_SLOW_DEFAULT_SECONDS
        if fast >= slow:
            raise ValueError(
                "the fast arrival window must be shorter than the slow one "
                f"(effective {fast} s vs {slow} s; defaults 30 s / 300 s)"
            )
        return self


class GatewayRungDispatchPolicy(ContractModel):
    """Authored per-rung dispatch controls: admission bounds, rates, and affinity.

    Every field defaults to inert so an unauthored rung behaves exactly as
    today: unbounded admission, no rate windows, rendezvous weight 1, no
    session stickiness. The bound and rate caps apply on any pool; the
    affinity weight, fresh-session threshold, and sticky binding are read only
    under a pool's ``maximize_cache_affinity`` policy. Weighted fairness is
    always on for every bounded rung, whatever ``fair_share`` says.

    Attributes:
        fair_share: Authored fairness flag, default ``False``; it no longer
            changes admission. Every bounded rung (an authored bound, or the
            worker's default lane bound) limits each organization near the
            bound to its weighted share (``AuthorizationSnapshot.fair_share_weight``),
            work-conserving, with freed capacity reserved for recently active
            under-share organizations. Retained because persisted catalog
            snapshots serialize it and their identity digests read it; removal
            waits for a snapshot cutover. An authored ``True`` still requires
            ``concurrency_bound``.
        priority_overflow_paying: Multiple of this rung's AUTHORED
            ``concurrency_bound`` a paying caller (``priority_admission`` 1) may
            reach when the bound sheds it, in ``[1, 4]``; ``None`` (default)
            keeps ``lane_saturation.PRIORITY_OVERFLOW_FACTORS``. ``1.0`` turns
            the paying overflow off on this rung. Never read under the
            worker's default lane bound, whose factors protect the worker.
        priority_overflow_pro: The same for a Pro caller (``priority_admission``
            2). Paying never overflows past Pro: an authored paying above
            Pro is refused, and at runtime the effective paying multiple is
            clamped to the effective Pro one (an authored Pro of ``1.0`` turns
            both off).
        upstream_priority: Send the caller's admission level to this rung as
            the vLLM request ``priority`` body field (Pro 0, paying 1, free 2;
            lower runs first under ``--scheduling-policy priority``). Author it
            only on a self-hosted vLLM rung: any other provider would receive
            an unknown field. Default ``False`` sends nothing.
        priority_tier_attested: The host attests that this platform-funded,
            priority-carded rung IS the priority tier: a dedicated fast lane on
            a provider that reports no processing tier (a third-party
            serverless or dedicated endpoint the host sells only as ``:fast``).
            An admitted priority attempt the rung serves with no tier evidence
            then settles at the priority card instead of holding the
            reservation unresolved. It sends nothing upstream and applies none
            of the self-hosted levers (``upstream_priority``). Explicit
            evidence still wins (a reported standard tier settles standard).
            Default ``False`` keeps the evidence rule.
        upstream_session_id: Name the conversation on every request this rung
            dispatches, for an upstream that pins a conversation to the server
            holding its prefix cache: the ``x-session-id`` header and, on the
            OpenAI Chat Completions and Responses wires, a ``session_id`` body
            field. The value is the tenant-namespaced conversation id admission
            derives (``prompt_cache_affinity.provider_session_id``), stable
            across the turns of one conversation and never the caller's raw
            key. Author it only on a rung whose upstream accepts the body
            field: a strict upstream may refuse an unknown one. Default
            ``False`` sends neither.
        fleet: Rate, token and in-flight limits for this rung across the WHOLE
            gateway fleet (``GatewayFleetLanePolicy``), unlike the per-worker
            ``requests_per_minute`` / ``tokens_per_minute`` /
            ``concurrency_bound``: the host's fleet lane gate
            (``exp.runtime.gateway.fleet_lanes``, attached through
            ``NativeControlPlane(fleet_lane_gate=)``) enforces it from a store
            every worker shares, at the waterfall's per-attempt reservation.
            Both kinds may be authored; the stricter binds. Video jobs
            (``/v1/videos``) do not pass the waterfall reservation and are not
            gated. Inert on a host that attaches no fleet gate.
        automatic_prompt_caching: Whether the gateway adds Anthropic automatic
            prompt caching on this rung (``exp.runtime.gateway.automatic_prompt_caching``)
            for Chat Completions and Responses requests that carry no cache
            choice of their own, dispatched on the Anthropic Messages or Bedrock
            Converse wire: the payload gets the top-level ``cache_control``
            (``{"type": "ephemeral"}``), or a Converse ``cachePoint`` after the
            last message. ``None`` (default) turns it on only where the origin
            is verified to honor it (Anthropic's own API, Claude 3.5 Haiku and
            later on Bedrock) and leaves it off elsewhere, including Claude on
            Vertex AI and Azure AI Foundry, because a provider 400 does not fail
            over. ``True`` turns it on for a rung on either wire whose origin
            the default does not cover; ``False`` opts the rung out. Either
            way it applies only to a rung whose capabilities declare
            ``reports_cache_creation_input_tokens``, so the attempt reservation
            covers the write rate. Never read on any other wire, and never on
            the Messages surface, whose caller places its own markers.
        concurrency_bound: In-flight dispatch cap for this rung, per gateway worker process. Beyond
            the bound a request spills immediately to the waterfall's next rung instead of queueing
            at the deployment (seconds of spill latency, never a deadline death). ``None`` leaves
            admission unbounded (historical behavior). The count is per worker process: the
            platform authors the per-worker value (fleet capacity divided by serving replicas),
            because enforcement is in-memory arithmetic with no shared state on the request path.
        saturation: What a shed on this rung does when no other rung admits the request.
            ``overflow`` (the default, the historical behavior) force-admits the request past this
            rung's bound and discloses ``saturated_overflow``: an authored policy never
            manufactures a failure. ``refuse`` answers the caller at once with a retryable 429
            (``lane_saturated``, the protocol's throttle Retry-After) instead of dispatching one
            more request onto a lane already at its bound: the choice for a lane whose slow tail
            must never hold more of a worker's admission permits than its bound allows, at the
            price of a manufactured refusal when every rung of the pool is full. The default bound
            a worker applies to rungs that author no ``concurrency_bound``
            (``exp.runtime.gateway.lane_saturation``) refuses too. Either refusal spares a priority
            caller (``AuthorizationSnapshot.priority_admission``), whose shed overflows up to its
            level's ceiling.
        affinity_weight: Rendezvous weight under ``maximize_cache_affinity`` (``None`` means 1.0).
            Heavier rungs attract proportionally more affinity fingerprints; authoring a heavy
            house rung and a moderate cheap-cached-input rung makes the house box the warm home and
            the cheap rung the stable spill target.
        requests_per_minute: Sliding-window dispatch rate cap for this rung, per gateway worker
            process. A reservation past the 60-second window's cap sheds sideways to the next rung
            (``rate_limit``) BEFORE the provider answers 429, so the pre-emptive spill preserves
            the request instead of burning a provider attempt. Like ``concurrency_bound`` the value
            is authored per worker process (fleet rate divided by serving replicas). Usable without
            a ``concurrency_bound``. The worker additionally learns a lower working ceiling from
            observed provider throttles and re-discovers headroom by letting a little more through
            over time, so the authored value is a cap, never a promise the provider honors it.
        tokens_per_minute: Sliding-window token rate cap for this rung, per gateway worker process.
            Counted from each dispatch's worst-case reserved input plus output tokens at
            reservation time (the same conservative bound the platform's token windows count), so a
            concurrent burst binds instead of leaking past the cap. Over-window reservations shed
            sideways as ``rate_limit`` exactly like ``requests_per_minute``. Usable without a
            ``concurrency_bound``.
        cache_priority_alpha: Congestion-dependent boost for cache-heavy organizations under
            fairness. When set on a ``fair_share`` rung, each organization's effective admission
            weight becomes ``weight * (1 + alpha * congestion * cached_fraction)`` where
            ``congestion`` is the rung's in-flight total over its bound and ``cached_fraction`` is
            the worker's EWMA of that organization's settled cached-token fraction on this rung. At
            the contended margin the organization whose traffic reuses warm provider cache is
            admitted ahead of an equal-weight organization running cold, exactly when cache is most
            valuable. ``None`` disables the term. Requires ``fair_share``.
        fresh_session_spill_fraction: Fraction of the bound where sessions with no warm standing
            shed early. Under a pool's ``maximize_cache_affinity`` policy, a request whose affinity
            fingerprint holds no live sticky binding on this rung sheds sideways once in-flight
            dispatches reach ``concurrency_bound * fraction`` (``fresh_session_spill``), reserving
            the top slice of the bound for warm sessions, which shed only at the hard bound.
            ``None`` disables the early threshold. Requires ``concurrency_bound`` AND
            ``sticky_spill_seconds``: warm standing IS a live sticky binding, so without a binding
            lifetime every session would stay fresh forever and the reserved top slice would be
            reachable only through force admission.
        sticky_spill_seconds: How long one conversation stays bound to the rung that served it.
            Under ``maximize_cache_affinity`` each dispatch records a worker-local
            fingerprint-to-deployment binding with this time-to-live, refreshed on every hit; the
            binding is honored ahead of rendezvous order on subsequent requests, so a spilled
            conversation does not bounce back to the higher-ranked rung the moment it stops
            shedding (its warm cache now lives on the spill target). Author roughly the provider's
            prompt-cache lifetime. ``None`` records no binding for dispatches landing on this rung.
        access_programs: OpenAI access-program opt-ins written into the Responses request body.
            OpenAI gates certain behaviors (Daybreak Blue's reduced cybersecurity refusals on its
            mainline models) behind a request field, ``{"access_programs": {"cyber":
            "daybreak_blue"}}``, admitted only for a project approved for the program. The caller
            never sends it: Claude Code speaks the Messages lane, which carries no such field, so
            the host injects it for the one deployment an operator authored with it.
            Deployment-authored, never caller-sent, and built at resolve time into the per-request
            payload (not published in the snapshot), so an unflagged fleet simply never injects it.
            The Responses wire is the only dialect that carries it, so ``build_rung_dispatch``
            injects it only on ``openai_responses``. ``None`` injects nothing.
        max_prompt_tokens: The longest prompt this rung takes, by the prompt's lower-bound
            estimate. A request whose prompt is at least this long skips the rung at admission, the
            same narrowing as an undersized context window but counting the prompt only
            (``max_tokens`` never excludes a rung here). The choice for a dedicated low-batch rung
            (a ``:fast`` replica) that long cold prefills would slow for everyone on it. When every
            rung of the route is capped below the prompt, the capped rungs are kept rather than
            refusing. ``None`` caps nothing.
        fast_reserve_fraction: Share of ``concurrency_bound`` kept for ``:fast`` requests, always
            on. On a self-hosted rung that carries a priority card, every other request is held to
            the regular share, ``(1 - fraction) * bound`` rounded half up (at least one), whether
            or not a ``:fast`` request is on the rung, and never to the full bound; a ``:fast``
            request admits below the bound. ``0.25`` on a bound of 48 holds others to 36, on a
            bound of 4 to 3; a bound too small to split (1, or 2 at 0.25) keeps no reserve. Under
            ``saturation="refuse"`` both limits are hard, even for a priority overflow. Under
            ``"overflow"`` they stay soft: a request past them spills to the next rung first (so
            ``:fast`` has first claim on the kept slots) and admits on the forced pass exactly as
            an overflow bound does today, never a refusal (a forced pass is judged against the full
            bound; a forced ``:fast`` request is uncapped and counts toward a priority caller's
            first-dial ceiling). ``None`` keeps the in-flight split. Requires
            ``concurrency_bound``; per worker, like the bound. Fair share, the fresh-session
            threshold and pacing saturation of other traffic read the regular share, and fair share
            counts each organization's regular reservations only.
    """

    concurrency_bound: int | None = Field(default=None, ge=1)
    saturation: SaturationPolicy = "overflow"
    fair_share: bool = False
    affinity_weight: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    requests_per_minute: int | None = Field(default=None, ge=1)
    fleet: GatewayFleetLanePolicy | None = None
    tokens_per_minute: int | None = Field(default=None, ge=1)
    cache_priority_alpha: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    fresh_session_spill_fraction: float | None = Field(default=None, gt=0, lt=1)
    sticky_spill_seconds: int | None = Field(default=None, ge=1)
    priority_overflow_paying: float | None = Field(default=None, ge=1, le=4, allow_inf_nan=False)
    priority_overflow_pro: float | None = Field(default=None, ge=1, le=4, allow_inf_nan=False)
    upstream_priority: bool = False
    priority_tier_attested: bool = False
    upstream_session_id: bool = False
    access_programs: dict[str, str] | None = None
    automatic_prompt_caching: bool | None = None
    max_prompt_tokens: int | None = Field(default=None, ge=1)
    fast_reserve_fraction: float | None = Field(default=None, gt=0, lt=1, allow_inf_nan=False)

    @model_validator(mode="after")
    def _require_coherent_authoring(self) -> GatewayRungDispatchPolicy:
        """Reject values whose prerequisite lever is not authored.

        Fairness and the fresh-session threshold divide a capacity, so both
        need the bound; the cache-priority term scales fairness weights, so it
        needs fairness. Failing closed here keeps an inert combination from
        being authored and silently doing nothing.
        """
        if self.fair_share and self.concurrency_bound is None:
            raise ValueError("fair_share requires a concurrency_bound to share")
        if (
            self.priority_overflow_paying is not None
            and self.priority_overflow_pro is not None
            and self.priority_overflow_paying > self.priority_overflow_pro
        ):
            raise ValueError("priority_overflow_paying may not exceed priority_overflow_pro")
        if self.fast_reserve_fraction is not None and self.concurrency_bound is None:
            raise ValueError("fast_reserve_fraction requires a concurrency_bound to reserve from")
        if self.cache_priority_alpha is not None and not self.fair_share:
            raise ValueError("cache_priority_alpha requires fair_share to weight")
        if self.fresh_session_spill_fraction is not None:
            if self.concurrency_bound is None:
                raise ValueError("fresh_session_spill_fraction requires a concurrency_bound")
            if self.sticky_spill_seconds is None:
                raise ValueError(
                    "fresh_session_spill_fraction requires sticky_spill_seconds: warm "
                    "standing is a live sticky binding, so without one every session "
                    "stays fresh and the reserved slice is unreachable"
                )
        return self
