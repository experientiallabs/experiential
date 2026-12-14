"""Tests for the public package API surface."""

from __future__ import annotations

from inspect import signature

import exp
from exp.common.models import (
    BillingSource,
    ConnectionConfig,
    DiscoveredModel,
    ModelCapabilities,
    ModelCatalog,
    ModelRecord,
    ModelRoles,
    ModelSnapshot,
    ResolvedDiscoveredModel,
    resolve_discovered_model,
)
from exp.common.project import ProjectStore
from exp.runtime.models import RuntimeModelCatalog
from exp.runtime.router.application import load_project_router, load_router
from exp.runtime.router.economics import (
    BillingSourceEconomics,
    RoutedCompletionEconomics,
    RoutedProviderComponent,
    RoutedProviderOperation,
    RoutedSpendDisposition,
    RoutedSpendLedger,
)
from exp.runtime.router.runtime import (
    RoutedModelResponse,
    RouterRuntime,
)


def test_public_api_matches_quickstart() -> None:
    """Resolve the gateway, provider and project exports to their implementation owners."""
    assert all(getattr(exp, name) is not None for name in exp.__all__)
    assert exp.RouterRuntime is RouterRuntime
    assert exp.ProjectStore is ProjectStore
    assert exp.BillingSource is BillingSource
    assert exp.ConnectionConfig is ConnectionConfig
    assert exp.DiscoveredModel is DiscoveredModel
    assert exp.ModelCapabilities is ModelCapabilities
    assert exp.ModelCatalog is ModelCatalog
    assert exp.ModelRecord is ModelRecord
    assert exp.ModelRoles is ModelRoles
    assert exp.ResolvedDiscoveredModel is ResolvedDiscoveredModel
    assert exp.resolve_discovered_model is resolve_discovered_model
    assert exp.RuntimeModelCatalog is RuntimeModelCatalog
    assert exp.BillingSourceEconomics is BillingSourceEconomics
    assert exp.RoutedCompletionEconomics is RoutedCompletionEconomics
    assert exp.RoutedProviderComponent is RoutedProviderComponent
    assert exp.RoutedProviderOperation is RoutedProviderOperation
    assert exp.RoutedSpendDisposition is RoutedSpendDisposition
    assert exp.RoutedSpendLedger is RoutedSpendLedger
    assert exp.RoutedModelResponse is RoutedModelResponse
    assert ModelRecord.model_fields["billing_source"].is_required()
    assert ModelSnapshot.model_fields["billing_source"].is_required()
    assert set(RoutedCompletionEconomics.model_fields) == {
        "operations",
        "operation_count",
        "router_embedding",
        "selected_candidate",
        "by_billing_source",
        "total",
    }
    assert exp.load_project_router is load_project_router
    assert exp.load_router is load_router
    assert "ghost" in signature(exp.load_router).parameters
    assert "create_project_router_app" not in exp.__all__


def test_offline_workflow_apis_are_absent() -> None:
    """Only supported product entry points resolve through the lazy exports."""
    removed = {
        "evaluate_models",
        "load_world_model",
        "build_project",
        "build_task_set",
        "prepare_project_traces",
        "prepare_model_evaluation",
        "calibrate_manual_judge",
        "compose_router",
        "fit_router",
        "optimize_router",
        "report_router",
        "run_hosted_router_workflow",
        "RouterOptimizationConfig",
    }
    assert not removed.intersection(exp.__all__)
    assert all(not hasattr(exp, name) for name in removed)
