"""Experiential public customer services with lazy package-root exports."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from exp.common.models import BillingSource as BillingSource
    from exp.common.models import ConnectionConfig as ConnectionConfig
    from exp.common.models import DiscoveredModel as DiscoveredModel
    from exp.common.models import ModelCapabilities as ModelCapabilities
    from exp.common.models import ModelCatalog as ModelCatalog
    from exp.common.models import ModelRecord as ModelRecord
    from exp.common.models import ModelRoles as ModelRoles
    from exp.common.models import ResolvedDiscoveredModel as ResolvedDiscoveredModel
    from exp.common.models import resolve_discovered_model as resolve_discovered_model
    from exp.common.project import ProjectStore as ProjectStore
    from exp.runtime.models import RuntimeModelCatalog as RuntimeModelCatalog
    from exp.runtime.models.budget import SpendLimitReached as SpendLimitReached
    from exp.runtime.router.application import load_project_router as load_project_router
    from exp.runtime.router.application import load_router as load_router
    from exp.runtime.router.economics import BillingSourceEconomics as BillingSourceEconomics
    from exp.runtime.router.economics import RoutedCompletionEconomics as RoutedCompletionEconomics
    from exp.runtime.router.economics import RoutedProviderComponent as RoutedProviderComponent
    from exp.runtime.router.economics import RoutedProviderOperation as RoutedProviderOperation
    from exp.runtime.router.economics import RoutedSpendDisposition as RoutedSpendDisposition
    from exp.runtime.router.economics import RoutedSpendLedger as RoutedSpendLedger
    from exp.runtime.router.runtime import RoutedModelResponse as RoutedModelResponse
    from exp.runtime.router.runtime import RouterRuntime as RouterRuntime

_EXPORT_MODULES = {
    "SpendLimitReached": "exp.runtime.models.budget",
    "BillingSource": "exp.common.models",
    "ConnectionConfig": "exp.common.models",
    "DiscoveredModel": "exp.common.models",
    "ModelCapabilities": "exp.common.models",
    "ModelCatalog": "exp.common.models",
    "ModelRecord": "exp.common.models",
    "ModelRoles": "exp.common.models",
    "ResolvedDiscoveredModel": "exp.common.models",
    "resolve_discovered_model": "exp.common.models",
    "RuntimeModelCatalog": "exp.runtime.models",
    "ProjectStore": "exp.common.project",
    "RouterRuntime": "exp.runtime.router.runtime",
    "load_project_router": "exp.runtime.router.application",
    "load_router": "exp.runtime.router.application",
    "BillingSourceEconomics": "exp.runtime.router.economics",
    "RoutedCompletionEconomics": "exp.runtime.router.economics",
    "RoutedProviderComponent": "exp.runtime.router.economics",
    "RoutedProviderOperation": "exp.runtime.router.economics",
    "RoutedSpendDisposition": "exp.runtime.router.economics",
    "RoutedSpendLedger": "exp.runtime.router.economics",
    "RoutedModelResponse": "exp.runtime.router.runtime",
}

__all__ = list(_EXPORT_MODULES)


def __getattr__(name: str) -> object:
    """Resolve one supported package-root service on first access.

    Args:
        name: Package attribute requested by Python.

    Returns:
        The supported public object loaded from its owning domain module.

    Raises:
        AttributeError: The name is not part of the supported public API.
    """
    module_name = _EXPORT_MODULES.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module_name), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Return module globals plus supported lazy exports for introspection."""
    return sorted(set(globals()) | set(__all__))
