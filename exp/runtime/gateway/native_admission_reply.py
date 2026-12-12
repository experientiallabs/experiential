"""The admission reply the native data plane parses, each distinct provider payload encoded once.

A route that repeats one wire (the same provider model on several credentials)
holds one shared payload object for all of those rungs (``rung_probe``). The
reply writes that payload on its first rung only; each later rung carrying the
very same object names the earlier rung in :data:`UPSTREAM_PAYLOAD_FROM`
instead, and the data plane points both rungs at one parsed payload. Rungs
whose payloads are different objects keep their own copy, so every rung still
dispatches exactly the payload it was built with.
"""

from __future__ import annotations

import json

from exp.common.core.artifacts import JsonObject
from exp.runtime.gateway.attempt_tokens import PromptTokenMemo, counted_input_tokens
from exp.runtime.gateway.class_throttles import admission_priority_class
from exp.runtime.gateway.contracts import AuthorizationSnapshot, GatewayApiSurface, GatewayRequest
from exp.runtime.gateway.guardrails.native import native_output_mode
from exp.runtime.gateway.guardrails.session import GuardrailSession
from exp.runtime.gateway.native_responses import responses_envelope
from exp.runtime.gateway.request_policy import attempt_policy
from exp.runtime.gateway.routing import GatewayRoute

UPSTREAM_PAYLOAD_FROM = "upstream_payload_from"
"""Route-entry key naming the earlier rung whose ``upstream_payload`` this rung sends."""


def shared_payload_route(wire_route: list[JsonObject]) -> list[JsonObject]:
    """Return the route entries with every repeated payload object written once.

    Args:
        wire_route: The admitted route's wire entries, in dispatch order.

    Returns:
        The same entries, except that an entry whose ``upstream_payload`` is
        the very object an earlier entry carries drops it and names that
        entry's index under :data:`UPSTREAM_PAYLOAD_FROM`. Entries are copied
        before they change; ``wire_route`` is never modified.
    """
    first: dict[int, int] = {}
    entries: list[JsonObject] = []
    for index, entry in enumerate(wire_route):
        payload = entry.get("upstream_payload")
        if isinstance(payload, dict):
            earlier = first.setdefault(id(payload), index)
            if earlier != index:
                entry = {key: value for key, value in entry.items() if key != "upstream_payload"}
                entry[UPSTREAM_PAYLOAD_FROM] = earlier
        entries.append(entry)
    return entries


def admission_reply(
    *,
    authorization: AuthorizationSnapshot,
    route: GatewayRoute,
    request: GatewayRequest,
    public_request: GatewayRequest,
    wire_route: list[JsonObject],
    guardrails: GuardrailSession | None,
    plan: JsonObject | None,
    web_search: JsonObject | None,
    tool_search: JsonObject | None,
    prompt_tokens: PromptTokenMemo,
) -> str:
    """Encode one successful admission for the data plane.

    Args:
        authorization: The accepted request's frozen authority.
        route: The admitted, ordered route.
        request: The admitted request (after guardrails and search planning).
        public_request: The caller-facing request carrying disclosures.
        wire_route: One wire entry per route rung.
        guardrails: The request's guardrail session, if any.
        plan: The deterministic output chain the data plane enforces, if any.
        web_search: The pre-dispatch web search the control plane ran, if any.
        tool_search: The gateway-run tool search for the request, if any.
        prompt_tokens: The in-flight request's tokenizer pass, which the
            Messages start-frame estimate fills and the first reservation reuses.

    Returns:
        The compact JSON reply.
    """
    response: JsonObject = {
        "request_id": authorization.request_id,
        "alias": authorization.alias,
        "alias_revision_id": authorization.alias_revision_id,
        "stream": request.stream,
        "include_usage": request.include_usage,
        "exact_model_id": route.snapshot.exact_model_id,
        "route_reason": route.route_reason,
        "route": shared_payload_route(wire_route),
        "ignored_parameters": list(public_request.ignored_parameters),
        **attempt_policy(request.gateway).model_dump(mode="json"),
        "refusal_failover": authorization.refusal_failover,
        "guardrail_input_pending": guardrails is not None and guardrails.input_pending,
        "guardrail_input_native": guardrails is not None and guardrails.native_input is not None,
        "output_guardrail": native_output_mode(
            guardrails,
            public_request,
            wire_route=wire_route,
        ).value,
        "caller_scope": f"{authorization.organization_id}:{authorization.identity_id}",
    }
    if route.snapshot.throttle_redial is not None:
        # Absent (not null) on failover-only pools: their admission is byte-identical.
        response["throttle_redial"] = route.snapshot.throttle_redial.model_dump(mode="json")
    if plan is not None:
        response["guardrail_output_plan"] = plan
    if web_search is not None:
        response["web_search"] = web_search
    if tool_search is not None:
        response["tool_search"] = tool_search
    if request.surface == GatewayApiSurface.MESSAGES:  # display-only message_start input
        response["input_token_estimate"] = counted_input_tokens(public_request, prompt_tokens)
    response["include_thoughts"] = request.include_thoughts
    if public_request.maximum_output_tokens is not None:
        # The caller's cap: classifies an output-less, usage-less `stop` (capped -> length).
        response["maximum_output_tokens"] = public_request.maximum_output_tokens
    if (permit_class := admission_priority_class(authorization)) is not None:
        response["priority_class"] = permit_class  # the permit queue's order
    if request.surface == GatewayApiSurface.RESPONSES:
        response["surface"] = "responses"
        response["envelope"] = responses_envelope(public_request)
    return json.dumps(response, separators=(",", ":"))
