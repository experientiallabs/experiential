"""Canonical router-policy and routing-decision contracts."""

from exp.common.routing.features import (
    ROUTER_FEATURE_EXTRACTOR_ID,
    ROUTER_FEATURE_SCHEMA_SHA256,
    RouterFeatureExtractor,
    RouterFeatureRecord,
    router_feature_token_upper_bound,
)
from exp.common.routing.policy import (
    CacheSwitchGuard,
    KnnGuard,
    KnnRouterPolicy,
    RouterPolicy,
    RoutingDecision,
    SwitchOutcome,
)

__all__ = [
    "ROUTER_FEATURE_EXTRACTOR_ID",
    "ROUTER_FEATURE_SCHEMA_SHA256",
    "CacheSwitchGuard",
    "KnnGuard",
    "KnnRouterPolicy",
    "RouterFeatureExtractor",
    "RouterFeatureRecord",
    "RouterPolicy",
    "RoutingDecision",
    "SwitchOutcome",
    "router_feature_token_upper_bound",
]
