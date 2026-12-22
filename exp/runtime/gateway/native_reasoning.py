"""Authenticated Fireworks continuation recovery for native admission."""

from __future__ import annotations

import json
import logging

from exp.common.models.gateway_catalog import ExactModelDeployment
from exp.runtime.gateway.contracts import (
    AuthorizationSnapshot,
    GatewayFailure,
    GatewayFailureClass,
    GatewayRequest,
)
from exp.runtime.gateway.native_accounting import NativeAttemptAccounting, NativeBridgeError
from exp.runtime.gateway.native_components import NativeGatewayComponents
from exp.runtime.gateway.native_execution import resolve_route_profiles, select_route_deployments
from exp.runtime.gateway.reasoning_carrier import (
    ReasoningCarrierAuthority,
    ReasoningCarrierTurnChangedError,
    ReasoningHistoryDigest,
    ReasoningHistoryPrefix,
    parse_reasoning_carrier_tool_calls,
    reasoning_carrier_authority,
    reasoning_history_sha256,
    scheme_for_carrier,
    seal_reasoning_content,
    unseal_reasoning_content,
)
from exp.runtime.gateway.routing import GatewayRoute, ReasoningCarrierIssuerUnavailableError
from exp.runtime.openai_protocol.errors import public_failure_error

_logger = logging.getLogger(__name__)

UNAVAILABLE_ISSUER_CARRIER_DROPPED = (
    "messages.reasoning_content->dropped(issuing_route_unavailable)"
)
"""Disclosure for a carrier whose issuing rung left the caller's route since it was sealed.

The request is served on the current route without that turn's preserved thinking."""

CHANGED_TURN_CARRIER_DROPPED = "messages.reasoning_content->dropped(assistant_turn_changed)"
"""Disclosure for an authentic carrier whose echoed assistant turn no longer matches.

The request is served without that turn's preserved thinking (and without any later
carrier bound to it), exactly as if the caller had not replayed it."""

SUPERSEDED_ISSUER_CARRIER_DROPPED = "messages.reasoning_content->dropped(issuing_route_superseded)"
"""Disclosure for carriers sealed by an older issuing rung than the newest one.

Ordinary failover can serve consecutive turns of one tool loop on two live rungs
that both seal carriers. Only one rung can be pinned, so the newest issuer's
carriers are kept and the older issuer's turns are served without their
preserved thinking, as for an edited turn, instead of refusing the request."""


_ACTIVE_REASONING_KINDS = frozenset({"sealed_reasoning_content", "reasoning_content"})
"""Gateway-sealed reasoning kinds only the issuing rung's credential can replay."""


def has_active_reasoning_content(request: GatewayRequest) -> bool:
    """Return whether post-user history still carries decrypted Fireworks state."""
    last_user = max(
        (index for index, message in enumerate(request.messages) if message.role == "user"),
        default=-1,
    )
    return any(
        index > last_user
        and any(block.kind == "reasoning_content" for block in message.provider_reasoning)
        for index, message in enumerate(request.messages)
    )


def strip_stale_reasoning_history(request: GatewayRequest) -> GatewayRequest:
    """Remove Fireworks state that precedes the latest user boundary.

    A request with no such state is returned as is (the same object), so a
    repeated strip, or a comparison against the unstripped request, costs one
    scan of the history and no copy.
    """
    last_user = max(
        (index for index, message in enumerate(request.messages) if message.role == "user"),
        default=-1,
    )
    messages = list(request.messages)
    changed = False
    for index, message in enumerate(messages):
        if index > last_user:
            break
        if not message.provider_reasoning:
            continue
        retained = tuple(
            block
            for block in message.provider_reasoning
            if block.kind not in _ACTIVE_REASONING_KINDS
        )
        if retained != message.provider_reasoning:
            messages[index] = message.model_copy(update={"provider_reasoning": retained})
            changed = True
    if not changed:
        return request
    return request.model_copy(update={"messages": tuple(messages)})


def strip_active_reasoning_history(request: GatewayRequest) -> GatewayRequest:
    """Remove the post-user-boundary sealed reasoning only the pinned rung could unseal.

    The failover counterpart of :func:`strip_stale_reasoning_history`: where
    that helper drops sealed state BEFORE the latest user boundary on every
    route, this one drops the ACTIVE sealed and unsealed provider reasoning
    after it, for a rung that is not the issuing deployment. Everything else
    stays: the messages, their visible text, the assistant tool calls, the tool
    results, and caller-owned plaintext (``exposed_reasoning_content``) or
    foreign-wire blocks, which the rung's own payload builder disposes of. The
    result is idempotent and leaves a request without active reasoning
    unchanged. The stated loss is the model's thinking continuity across that
    tool call and the issuing provider's prompt cache for the turn.

    Args:
        request: The admitted request with its reasoning history already
            authenticated and unsealed for the pinned rung.

    Returns:
        The request with no post-boundary gateway-sealed reasoning.
    """
    last_user = max(
        (index for index, message in enumerate(request.messages) if message.role == "user"),
        default=-1,
    )
    messages = list(request.messages)
    changed = False
    for index, message in enumerate(messages):
        if index <= last_user:
            continue
        retained = tuple(
            block
            for block in message.provider_reasoning
            if block.kind not in _ACTIVE_REASONING_KINDS
        )
        if retained != message.provider_reasoning:
            messages[index] = message.model_copy(update={"provider_reasoning": retained})
            changed = True
    if not changed:
        return request
    return request.model_copy(update={"messages": tuple(messages)})


def rung_provider_request(
    route: GatewayRoute,
    deployment: ExactModelDeployment,
    provider_request: GatewayRequest,
) -> GatewayRequest:
    """Return the provider request one rung of ``route`` dispatches.

    The issuing rung of a reasoning-pinned route (and every rung of an unpinned
    route) dispatches ``provider_request`` verbatim; a failover fallback that
    ``route.requires_reasoning_strip`` receives it with the pinned provider's
    active sealed reasoning removed, so a sealed block never reaches another
    provider's payload. Both the admission compatibility probe and the frozen
    dispatch build read the rung's request through this one seam.

    Args:
        route: The admitted route owning ``deployment``.
        deployment: The rung whose payload is being built.
        provider_request: The route-level streaming-forced provider request.

    Returns:
        The rung's provider request.
    """
    if route.requires_reasoning_strip(deployment):
        return strip_active_reasoning_history(provider_request)
    return provider_request


def unseal_reasoning_history(
    components: NativeGatewayComponents,
    authorization: AuthorizationSnapshot,
    request: GatewayRequest,
) -> tuple[GatewayRequest, GatewayRoute | None, ReasoningHistoryPrefix]:
    """Authenticate hidden Fireworks history and recover its exact issuing rung.

    Also returns the open history hash the carrier checks built, so sealing
    this request's winning turn resumes it instead of rehashing the whole
    conversation (see :class:`ReasoningHistoryPrefix`).
    """
    return _process_reasoning_history(
        components,
        authorization,
        request,
        reveal=True,
        verify_history=True,
    )


def authenticate_reasoning_history(
    components: NativeGatewayComponents,
    authorization: AuthorizationSnapshot,
    request: GatewayRequest,
) -> tuple[GatewayRequest, GatewayRoute | None]:
    """Authenticate carrier authority and its assistant turn without revealing plaintext.

    Input guardrails may deterministically rewrite user-visible history. This first phase
    proves that every carrier was issued by the selected route and belongs to its exact
    assistant tool turn, while the second phase in :func:`unseal_reasoning_history` binds
    the post-guardrail canonical conversation prefix before exposing provider reasoning.
    """
    request, pinned, _history = _process_reasoning_history(
        components,
        authorization,
        request,
        reveal=False,
        verify_history=False,
    )
    return request, pinned


def _process_reasoning_history(
    components: NativeGatewayComponents,
    authorization: AuthorizationSnapshot,
    request: GatewayRequest,
    *,
    reveal: bool,
    verify_history: bool,
) -> tuple[GatewayRequest, GatewayRoute | None, ReasoningHistoryPrefix]:
    """Validate active Fireworks carriers and optionally recover their plaintext."""
    # Authentication examines only active carriers; keep historical evidence
    # until post-guardrail capture. Execution still strips stale state on reveal.
    if reveal:
        request = strip_stale_reasoning_history(request)
    last_user = max(
        (index for index, message in enumerate(request.messages) if message.role == "user"),
        default=-1,
    )
    routes: dict[str, tuple[GatewayRoute, ReasoningCarrierAuthority]] = {}
    messages = list(request.messages)
    # One running hash of the prefix for every carrier below, not a full
    # re-hash per carrier (O(n^2) over a long tool loop).
    history = ReasoningHistoryDigest(messages)
    pinned: GatewayRoute | None = None
    kept: list[tuple[int, GatewayRoute]] = []
    disclosures: set[str] = set()
    for index, message in enumerate(messages):
        if index <= last_user:
            continue
        sealed = tuple(
            block
            for block in message.provider_reasoning
            if block.kind == "sealed_reasoning_content"
        )
        if not sealed:
            continue
        if (
            len(sealed) != 1
            or len(message.provider_reasoning) != 1
            or message.role != "assistant"
            or not message.tool_calls
        ):
            raise ValueError("reasoning carrier must accompany one assistant tool turn")
        carrier = sealed[0]
        # The provider scheme is fixed by the carrier's own opaque prefix, so
        # authority derivation and decryption use the exact scheme it was sealed
        # under. The scheme's per-rung gate field then requires the resolved route
        # to be that same provider (a Hunyuan carrier on a Fireworks rung reads a
        # None gate → no authority), and the domain-separated key rejects any
        # cross-provider carrier at the AEAD tag even if a gate were mis-set.
        scheme = scheme_for_carrier(carrier.carrier)
        if scheme is None:
            raise ValueError("reasoning carrier prefix names no known provider scheme")
        cached = routes.get(carrier.deployment_hint)
        if cached is None:
            try:
                route = components.routes.resolve_deployment_hint(
                    authorization,
                    carrier.deployment_hint,
                )
            except ReasoningCarrierIssuerUnavailableError as exc:
                # Only the issuing rung's credential can unseal the carrier, and
                # that rung is gone from the route, so the thinking cannot be
                # replayed anywhere; serving without it is what a failover does.
                messages[index] = message.model_copy(update={"provider_reasoning": ()})
                disclosures.add(UNAVAILABLE_ISSUER_CARRIER_DROPPED)
                _log_dropped_carrier(authorization, carrier.deployment_hint, exc)
                continue
            # The carrier authenticates against the issuing rung alone; the
            # route's failover fallbacks (which dispatch without this
            # reasoning) are resolved later, at admission, where a dead one
            # is narrowed past instead of failing the continuation here.
            resolved = resolve_route_profiles(
                components.runtime_catalogs, select_route_deployments(route, (0,))
            )
            if len(resolved) != 1 or route.deployment.deployment_id != carrier.deployment_hint:
                raise ValueError("reasoning carrier route must resolve one exact deployment")
            profile, _client = resolved[0]
            authority = reasoning_carrier_authority(
                authorization=authorization,
                exact_model_id=route.snapshot.stage_for_depth(0).exact_model_id,
                pool_id=route.snapshot.stage_for_depth(0).pool_id,
                deployment=route.deployment,
                profile=profile,
                scheme=scheme,
            )
            if authority is None:
                raise ValueError("reasoning carrier route does not authorize preserved thinking")
            cached = (route, authority)
            routes[carrier.deployment_hint] = cached
        route, authority = cached
        try:
            block, _claims = unseal_reasoning_content(
                carrier,
                authority,
                assistant_content=message.content,
                tool_calls=message.tool_calls,
                history_sha256=(
                    (lambda end=index: history.of_prefix(end))
                    if verify_history and index > 0
                    else None
                ),
                scheme=scheme,
            )
        except ReasoningCarrierTurnChangedError as exc:
            # The caller edited its own turn; refusing would end a session no
            # client-side retry can repair. Dropping the carrier leaves the edited
            # turn unaccompanied, so a later carrier sealed over this one's
            # plaintext fails its prefix binding and is dropped the same way.
            messages[index] = message.model_copy(update={"provider_reasoning": ()})
            disclosures.add(CHANGED_TURN_CARRIER_DROPPED)
            _log_dropped_carrier(authorization, carrier.deployment_hint, exc)
            continue
        if reveal:
            messages[index] = message.model_copy(update={"provider_reasoning": (block,)})
        kept.append((index, route))
        pinned = route
    if pinned is not None:
        for index, issuer in kept:
            if issuer.deployment != pinned.deployment:
                # The newest carrier names the rung this continuation pins to; an
                # older issuer's carrier cannot ride it, so its turn is served
                # without preserved thinking rather than refusing the session.
                messages[index] = messages[index].model_copy(update={"provider_reasoning": ()})
                disclosures.add(SUPERSEDED_ISSUER_CARRIER_DROPPED)
                _log_dropped_carrier(
                    authorization,
                    issuer.deployment.deployment_id,
                    ValueError("superseded by a newer issuing rung"),
                )
    if pinned is None and any(
        index > last_user
        and any(block.kind == "reasoning_content" for block in message.provider_reasoning)
        for index, message in enumerate(messages)
    ):
        raise ValueError("decrypted reasoning history requires a sealed active carrier")
    updates: dict[str, object] = {"messages": tuple(messages)}
    if disclosures:
        updates["ignored_parameters"] = tuple(
            dict.fromkeys((*request.ignored_parameters, *sorted(disclosures)))
        )
    return request.model_copy(update=updates), pinned, history.prefix()


def _log_dropped_carrier(
    authorization: AuthorizationSnapshot, deployment_id: str, reason: Exception
) -> None:
    """Name one dropped carrier for operators; the caller sees only the disclosure."""
    _logger.warning(
        "reasoning carrier dropped",
        extra={
            "operation": "native_reasoning_continuation",
            "reason": str(reason),
            "request_id": authorization.request_id,
            "alias": authorization.alias,
            "deployment_id": deployment_id,
        },
    )


def seal_reasoning_carrier_content(accounting: NativeAttemptAccounting, argument: str) -> str:
    """Seal one winning Fireworks turn before terminal settlement.

    Moved verbatim from the control plane's ``seal_reasoning_content`` bridge
    method; the bridge delegates here with its attempt accounting.
    """
    try:
        data = json.loads(argument)
        if not isinstance(data, dict):
            raise ValueError("reasoning carrier argument must be an object")
        request_id = data.get("request_id")
        route_depth = data.get("route_depth")
        assistant_content = data.get("assistant_content")
        route_sha256 = data.get("route_sha256")
        content = data.get("content")
        if (
            not isinstance(request_id, str)
            or not request_id
            or isinstance(route_depth, bool)
            or not isinstance(route_depth, int)
            or (assistant_content is not None and not isinstance(assistant_content, str))
            or not isinstance(route_sha256, str)
            or not isinstance(content, str)
        ):
            raise ValueError("reasoning carrier argument has invalid field types")
        tool_calls = parse_reasoning_carrier_tool_calls(data.get("tool_calls"))
        entry = accounting.entry(request_id)
        if (
            entry is None
            or entry.active_attempt_id is None
            or entry.attempt_depths.get(entry.active_attempt_id) != route_depth
            or route_depth < 0
            or route_depth >= len(entry.reasoning_carrier_authorities)
        ):
            raise ValueError("reasoning carrier attempt is not active")
        authority = entry.reasoning_carrier_authorities[route_depth]
        if authority is None or authority.reasoning_route_sha256 != route_sha256:
            raise ValueError("reasoning carrier route differs from the active attempt")
        # Carriers exist only on message-bearing surfaces: fail loud, never duck-type.
        if not isinstance(entry.request, GatewayRequest):
            raise ValueError("reasoning carrier is not valid for this request surface")
        carrier = seal_reasoning_content(
            authority,
            issuing_request_id=request_id,
            issuing_route_depth=route_depth,
            issuing_history_sha256=(
                reasoning_history_sha256(entry.request.messages)
                if entry.reasoning_history is None
                else entry.reasoning_history.digest_of(entry.request.messages)
            ),
            assistant_content=assistant_content,
            tool_calls=tool_calls,
            content=content,
            scheme=authority.scheme,
        )
    except Exception as exc:  # noqa: BLE001 - never disclose authority or content.
        raise NativeBridgeError(
            public_failure_error(
                GatewayFailure(
                    failure_class=GatewayFailureClass.MALFORMED_RESPONSE,
                    safe_message="the provider returned malformed reasoning continuation data",
                )
            )
        ) from exc
    return json.dumps({"carrier": carrier}, separators=(",", ":"))
