"""Tests for the control-plane half of per-rung conditional failover."""

from __future__ import annotations

import pytest

from exp.common.models.catalog import GatewayDeploymentCapabilities, GatewayDeploymentMetadata
from exp.common.models.failover_tokens import FailoverToken
from exp.common.models.gateway_catalog import ExactModelDeployment
from exp.common.models.model import BillingSource
from exp.runtime.gateway.contracts import (
    AuthorizationSnapshot,
    DirectTarget,
    GatewayApiSurface,
    GatewayFailure,
    GatewayFailureClass,
    GatewayRefusalReason,
)
from exp.runtime.gateway.execution_snapshot import ExecutionSnapshot
from exp.runtime.gateway.health import DeploymentHealthRegistry, claim_route_from
from exp.runtime.gateway.native_execution import deployment_health_key
from exp.runtime.gateway.native_fallback_rules import (
    FALLBACK_REASON_PREFIX,
    PROVIDER_REFUSAL_FALLBACK_REASON,
    FailoverRulesError,
    coercible_rejections,
    dialable_rejections,
    eligible_depths,
    eligible_ladder,
    failure_token,
    fresh_family_count,
    matched_token,
    require_unrestricted_rung,
    reserve_fresh_families,
    route_fallback_rules,
    route_rung_families,
    rule_fallback_reason,
    rung_family_index,
    untried_depths,
)
from exp.runtime.gateway.native_retry import next_route_candidate
from exp.runtime.gateway.routing import GatewayRoute


def _deployment(name: str, tokens: tuple[FailoverToken, ...] | None = None) -> ExactModelDeployment:
    """Create a deployment with the specified fallback eligibility."""
    return ExactModelDeployment(
        deployment_id=name,
        source_alias=name,
        exact_model_id="exact-one",
        connection=f"connection-{name}",
        provider="openai",
        provider_model="provider-model",
        connection_sha256="b" * 64,
        capabilities_sha256="d" * 64,
        gateway=GatewayDeploymentMetadata(
            capabilities=GatewayDeploymentCapabilities(
                supports_streaming=True, failover_only_on=tokens
            ),
        ),
    )


def _route(*deployments: ExactModelDeployment, fallback_reason: str | None = None) -> GatewayRoute:
    """Build an authorized route from the fixture deployments."""
    authorization = AuthorizationSnapshot(
        request_id="request-one",
        organization_id="organization-one",
        identity_id="identity-one",
        virtual_key_id="key-one",
        alias="public-model",
        alias_revision_id="revision-one",
        target=DirectTarget(pool_id="pool-one"),
        surface=GatewayApiSurface.CHAT_COMPLETIONS,
        catalog_sha256="a" * 64,
        canonical_request_sha256="d" * 64,
        deadline_monotonic=1.0,
    )
    return GatewayRoute(
        snapshot=ExecutionSnapshot(
            authorization=authorization,
            exact_model_id="exact-one",
            pool_id="pool-one",
            deployment_ids=tuple(item.deployment_id for item in deployments),
        ),
        deployment=deployments[0],
        fallback_deployments=deployments[1:],
        route_reason="direct",
        fallback_reason=fallback_reason,
    )


_CYBER = GatewayFailure(
    failure_class=GatewayFailureClass.REFUSAL,
    safe_message="provider refused the request: cybersecurity policy",
    refusal_reason=GatewayRefusalReason.CYBER_POLICY,
)
_UNNAMED_REFUSAL = GatewayFailure(
    failure_class=GatewayFailureClass.REFUSAL, safe_message="provider refused the request"
)
_THROTTLE = GatewayFailure(
    failure_class=GatewayFailureClass.THROTTLED,
    safe_message="provider throttled the request",
    failover_eligible=True,
)
_INVALID = GatewayFailure(
    failure_class=GatewayFailureClass.INVALID_REQUEST, safe_message="bad request"
)


def test_failure_tokens_spell_the_class_or_the_refusal_reason() -> None:
    """Distinguish general failure tokens from refusal-specific tokens."""
    assert failure_token(_THROTTLE) == "throttled"
    assert failure_token(_CYBER) == "refusal:cyber_policy"
    assert failure_token(_UNNAMED_REFUSAL) == "refusal:unspecified"


def test_matched_token_honors_exact_tokens_and_the_bare_refusal() -> None:
    """Match both exact failure tokens and the general refusal token."""
    exact = frozenset({"refusal:cyber_policy"})
    assert matched_token(exact, _CYBER) == "refusal:cyber_policy"
    assert matched_token(exact, _UNNAMED_REFUSAL) is None
    assert matched_token(exact, _THROTTLE) is None
    any_refusal = frozenset({"refusal", "throttled"})
    # The bare token matches any refusal and still names the precise one.
    assert matched_token(any_refusal, _CYBER) == "refusal:cyber_policy"
    assert matched_token(any_refusal, _UNNAMED_REFUSAL) == "refusal:unspecified"
    assert matched_token(any_refusal, _THROTTLE) == "throttled"
    # Unrestricted rungs and first dials never match.
    assert matched_token(None, _CYBER) is None
    assert matched_token(exact, None) is None


def test_route_rules_and_eligible_depths_follow_the_authored_sets() -> None:
    """Derive eligible route depths from the configured fallback rules."""
    route = _route(
        _deployment("house"),
        _deployment("byok", ("refusal:cyber_policy",)),
        _deployment("spill"),
    )
    rules = route_fallback_rules(route)
    assert rules == (None, frozenset({"refusal:cyber_policy"}), None)
    # A first dial (no failure) reaches unrestricted rungs only.
    assert eligible_ladder(route, None) == (0, 2)
    # A cyber refusal reaches the rule rung even when the policy would not
    # advance an unrestricted rung.
    assert eligible_depths(rules, 1, _CYBER, unrestricted=False) == (1,)
    assert eligible_depths(rules, 1, _CYBER, unrestricted=True) == (1, 2)
    # A throttle skips the rule rung.
    assert eligible_depths(rules, 1, _THROTTLE, unrestricted=True) == (2,)
    assert eligible_depths(rules, 1, _THROTTLE, unrestricted=False) == ()
    # With no sets authored the ladder is the historical one.
    plain = route_fallback_rules(_route(_deployment("a"), _deployment("b")))
    assert eligible_depths(plain, 0, _THROTTLE) == (0, 1)
    assert eligible_depths(plain, 1, None) == (1,)


def test_next_route_candidate_claims_a_rule_rung_only_on_a_matching_failure() -> None:
    """Claim a restricted fallback only after a matching failure."""
    route = _route(_deployment("house"), _deployment("byok", ("refusal:cyber_policy",)))
    rules = route_fallback_rules(route)
    keys = tuple(deployment_health_key(route.snapshot.authorization, d) for d in route.deployments)

    def candidate(failure: GatewayFailure, *, refusal_failover: bool = False) -> int | None:
        """Select the next eligible deployment for the supplied failure."""
        return next_route_candidate(
            health=DeploymentHealthRegistry(),
            keys=keys,
            failure=failure,
            current_depth=0,
            attempt_counts=[1, 0],
            total_attempts=1,
            refusal_failover=refusal_failover,
            fallback_rules=rules,
        )

    # The refusal reaches the opted-in rung without the alias revision's opt-in.
    assert candidate(_CYBER) == 1
    assert candidate(_CYBER, refusal_failover=True) == 1
    # Other refusals and other classes never reach it.
    assert candidate(_UNNAMED_REFUSAL, refusal_failover=True) is None
    assert candidate(_THROTTLE) is None
    assert candidate(_INVALID) is None
    # Without rules the historical answer holds: the throttle advances.
    assert (
        next_route_candidate(
            health=DeploymentHealthRegistry(),
            keys=keys,
            failure=_THROTTLE,
            current_depth=0,
            attempt_counts=[1, 0],
            total_attempts=1,
            refusal_failover=False,
        )
        == 1
    )


def test_claim_route_from_stays_inside_the_given_depths() -> None:
    """Keep health claims inside the supplied candidate depths."""
    route = _route(_deployment("a"), _deployment("b"), _deployment("c"))
    keys = tuple(deployment_health_key(route.snapshot.authorization, d) for d in route.deployments)
    health = DeploymentHealthRegistry()
    assert claim_route_from(health, keys, 0, (2,)) == 2
    assert claim_route_from(health, keys, 1, (0, 2)) == 2
    assert claim_route_from(health, keys, 0, ()) is None
    assert claim_route_from(health, keys, 0) == 0


def test_rule_fallback_reason_names_the_token_only_for_a_matched_successor() -> None:
    """Expose a fallback token only when it selected the successor."""
    route = _route(
        _deployment("house"),
        _deployment("byok", ("refusal",)),
        _deployment("spill"),
        fallback_reason="route_default",
    )
    assert (
        rule_fallback_reason(route, 1, 0, _CYBER) == f"{FALLBACK_REASON_PREFIX}refusal:cyber_policy"
    )
    # First dial, same-rung redial, unrestricted successor: the route's own reason.
    assert rule_fallback_reason(route, 0, None, None) == "route_default"
    assert rule_fallback_reason(route, 1, 1, _THROTTLE) == "route_default"
    assert rule_fallback_reason(route, 2, 0, _THROTTLE) == "route_default"
    # A non-depth `current_depth` from the wire is a first dial.
    assert rule_fallback_reason(route, 1, "0", _CYBER) == "route_default"


_PROVIDER_REFUSAL = GatewayFailure(
    failure_class=GatewayFailureClass.REFUSAL,
    safe_message="provider refused the request: content policy",
    refusal_reason=GatewayRefusalReason.CONTENT_POLICY,
    failover_eligible=True,
    provider_content_filter=True,
)


def test_a_provider_refusal_successor_records_provider_refusal() -> None:
    """OpenRelay's "the request was rejected by the model" moved to the next rung says so."""
    route = _route(
        _deployment("openrelay"), _deployment("novita"), _deployment("byok", ("refusal",))
    )
    assert rule_fallback_reason(route, 1, 0, _PROVIDER_REFUSAL) == PROVIDER_REFUSAL_FALLBACK_REASON
    assert PROVIDER_REFUSAL_FALLBACK_REASON == "provider_refusal"
    # The route's own disclosure is kept beside it.
    disclosed = _route(
        _deployment("openrelay"), _deployment("novita"), fallback_reason="lane_latency"
    )
    assert (
        rule_fallback_reason(disclosed, 1, 0, _PROVIDER_REFUSAL) == "lane_latency,provider_refusal"
    )
    # A rule rung's own opt-in names its token instead.
    assert (
        rule_fallback_reason(route, 2, 0, _PROVIDER_REFUSAL)
        == f"{FALLBACK_REASON_PREFIX}refusal:content_policy"
    )
    # The first dial, a same-rung redial, an unmarked refusal and a caller's
    # 400 never record it.
    assert rule_fallback_reason(route, 0, None, None) is None
    assert rule_fallback_reason(route, 0, 0, _PROVIDER_REFUSAL) is None
    assert rule_fallback_reason(route, 1, 0, _UNNAMED_REFUSAL) is None
    assert rule_fallback_reason(route, 1, 0, _INVALID) is None


def test_every_rung_restricted_fails_closed_at_admission() -> None:
    """Refuse admission without an unrestricted first deployment."""
    require_unrestricted_rung(_route(_deployment("house"), _deployment("byok", ("refusal",))))
    with pytest.raises(FailoverRulesError, match="failover_only_on"):
        require_unrestricted_rung(
            _route(_deployment("a", ("refusal",)), _deployment("b", ("throttled",)))
        )


def test_dialable_rejections_name_what_the_first_dial_rungs_lack() -> None:
    """Only a failover-only rung serves: the unrestricted rungs' rejections, in order."""
    route = _route(_deployment("a"), _deployment("byok", ("refusal",)), _deployment("c"))
    assert dialable_rejections(route, (1,), ("a-lacks", "c-lacks")) == ("a-lacks", "c-lacks")
    # An unrestricted rung serves: nothing to refuse.
    assert dialable_rejections(route, (1, 2), ("a-lacks",)) == ()
    # Nothing serves: only the dialable rungs' reasons, never the failover rung's.
    assert dialable_rejections(route, (), ("a-lacks", "byok-lacks", "c-lacks")) == (
        "a-lacks",
        "c-lacks",
    )
    # No unrestricted rung at all is the guard's misconfiguration, not a refusal.
    restricted = _route(_deployment("x", ("refusal",)), _deployment("y", ("throttled",)))
    assert dialable_rejections(restricted, (0,), ("y-lacks",)) == ()


def test_untried_depths_include_skipped_earlier_rungs_and_honor_the_rules() -> None:
    """A failover may land on any undispatched depth, earlier ones first, inside its rules."""
    throttled = GatewayFailure(
        failure_class=GatewayFailureClass.THROTTLED,
        safe_message="throttled",
        failover_eligible=True,
    )
    assert untried_depths((None, None, None), throttled, [0, 1, 0], 1) == (0, 2)
    assert untried_depths((None, None, None), throttled, [1, 1, 0], 0) == (2,)
    assert untried_depths((None, None), throttled, [1, 1], 1) == ()
    # A rule rung that does not name the failure stays out even when untried.
    rules = (frozenset({"refusal:cyber_policy"}), None, None)
    assert untried_depths(rules, throttled, [0, 1, 0], 1) == (2,)
    # A policy that does not advance the class leaves only matching rule rungs.
    assert untried_depths((None, None), throttled, [0, 1], 1, unrestricted=False) == ()


def test_coercible_rejections_are_due_only_without_a_first_dial() -> None:
    """A coercion judges the unrestricted rungs' rejections when no first dial serves."""
    route = _route(_deployment("a"), _deployment("byok", ("refusal",)), _deployment("c"))
    # Only the failover-only rung serves: coerce over what the dialable rungs lack.
    assert coercible_rejections(route, (1,), ("a-lacks", "c-lacks")) == ("a-lacks", "c-lacks")
    # An unrestricted rung serves: no coercion is due.
    assert coercible_rejections(route, (1, 2), ("a-lacks",)) == ()
    # Nothing serves: the dialable rungs' rejections alone.
    assert coercible_rejections(route, (), ("a-lacks", "byok-lacks", "c-lacks")) == (
        "a-lacks",
        "c-lacks",
    )
    # No unrestricted rung at all: every rejection, left to the guard's error.
    restricted = _route(_deployment("x", ("refusal",)), _deployment("y", ("throttled",)))
    assert coercible_rejections(restricted, (), ("x-lacks", "y-lacks")) == ("x-lacks", "y-lacks")


_ANTHROPIC = ("anthropic", "claude-fable", "host_managed", None)
_OPENROUTER = ("openrouter", "~anthropic/claude-fable-latest", "host_managed", None)
_EIGHT_THEN_ONE = (_ANTHROPIC,) * 8 + (_OPENROUTER,)


@pytest.mark.parametrize(
    ("dispatched", "remaining", "expected"),
    [
        # Budget to spare: route order is kept.
        ((1, 0, 0, 0, 0, 0, 0, 0, 0), 7, (1, 2, 3, 4, 5, 6, 7, 8)),
        ((1, 1, 1, 1, 1, 1, 0, 0, 0), 2, (6, 7, 8)),
        # The last attempt: the undialed family comes first, siblings after it.
        ((1, 1, 1, 1, 1, 1, 1, 0, 0), 1, (8, 7)),
        # Nothing fresh left: route order.
        ((1, 1, 1, 1, 1, 1, 1, 0, 1), 1, (7,)),
    ],
)
def test_reserve_fresh_families_reaches_the_next_rung_before_the_budget_ends(
    dispatched: tuple[int, ...], remaining: int, expected: tuple[int, ...]
) -> None:
    """The order changes only when the attempts left could not reach every untried family."""
    untried = tuple(depth for depth, count in enumerate(dispatched) if count == 0)
    assert reserve_fresh_families(untried, _EIGHT_THEN_ONE, dispatched, remaining) == expected


def test_reserve_fresh_families_never_adds_a_depth_the_rules_excluded() -> None:
    """A rung the rules left out (a failover-only key, say) is not brought back."""
    dispatched = (1, 1, 1, 1, 1, 1, 1, 0, 0)
    assert reserve_fresh_families((7,), _EIGHT_THEN_ONE, dispatched, 1) == (7,)


def test_route_rung_families_split_rule_and_customer_credentials_from_house_connections() -> None:
    """Connections of one lane share a family; a rule-only or customer credential does not."""
    house = _deployment("house-1"), _deployment("house-2")
    rule_key = _deployment("trusted-key", ("refusal:cyber_policy",))
    customer = _deployment("customer").model_copy(
        update={"billing_source": BillingSource.CUSTOMER_MANAGED}
    )
    house_managed = tuple(
        item.model_copy(update={"billing_source": BillingSource.HOST_MANAGED}) for item in house
    )
    families = route_rung_families(_route(*house_managed, rule_key, customer))
    assert families[0] == families[1]
    assert len({families[1], families[2], families[3]}) == 3


def test_a_tight_budget_keeps_a_matched_rule_key_ahead_of_a_later_fresh_rung() -> None:
    """A rule-only key after dialed house connections is fresh, so route order keeps it first."""
    house = tuple(
        _deployment(f"house-{index}").model_copy(
            update={"billing_source": BillingSource.HOST_MANAGED}
        )
        for index in range(7)
    )
    rule_key = _deployment("trusted-key", ("refusal:cyber_policy",))
    later = _deployment("later").model_copy(update={"provider": "anthropic"})
    route = _route(*house, rule_key, later)
    families = route_rung_families(route)
    dispatched = (1,) * 7 + (0, 0)
    assert reserve_fresh_families((7, 8), families, dispatched, 1) == (7, 8)


def test_rung_family_index_names_the_first_depth_of_each_family() -> None:
    """The wire carries each family as the route depth of its first deployment."""
    lane = tuple(
        _deployment(f"lane-{index}").model_copy(
            update={"billing_source": BillingSource.HOST_MANAGED}
        )
        for index in range(3)
    )
    nxt = _deployment("next").model_copy(update={"provider": "anthropic"})
    route = _route(*lane, nxt)
    assert [rung_family_index(route, item) for item in (*lane, nxt)] == [0, 0, 0, 3]


def test_a_family_the_budget_denied_is_never_reserved_for() -> None:
    """A depth with no family (its pool refused this request) neither holds nor leads."""
    families = (_ANTHROPIC,) * 8 + (None,)
    dispatched = (1, 1, 1, 1, 1, 1, 1, 0, 0)
    assert fresh_family_count((7, 8), families, dispatched) == 0
    assert reserve_fresh_families((7, 8), families, dispatched, 1) == (7, 8)
