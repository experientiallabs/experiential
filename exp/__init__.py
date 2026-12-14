"""Experiential public customer services with lazy package-root exports."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from exp.common.evaluations import FidelityReport as FidelityReport
    from exp.common.evaluations import (
        build_fidelity_evaluation_plan as build_fidelity_evaluation_plan,
    )
    from exp.common.evaluations import build_fidelity_report as build_fidelity_report
    from exp.common.evaluations.model_report import ModelEvaluationReport as ModelEvaluationReport
    from exp.common.judging import JudgeDefinition as JudgeDefinition
    from exp.common.judging import RubricDimension as RubricDimension
    from exp.common.judging import ScoreAnchor as ScoreAnchor
    from exp.common.models import BillingSource as BillingSource
    from exp.common.models import ConnectionConfig as ConnectionConfig
    from exp.common.models import DiscoveredModel as DiscoveredModel
    from exp.common.models import ModelCapabilities as ModelCapabilities
    from exp.common.models import ModelCatalog as ModelCatalog
    from exp.common.models import ModelRecord as ModelRecord
    from exp.common.models import ModelRoles as ModelRoles
    from exp.common.models import ResolvedDiscoveredModel as ResolvedDiscoveredModel
    from exp.common.models import resolve_discovered_model as resolve_discovered_model
    from exp.common.project import ExportedProjectBundle as ExportedProjectBundle
    from exp.common.project import ProjectBudgetConfiguration as ProjectBudgetConfiguration
    from exp.common.project import ProjectModelConfiguration as ProjectModelConfiguration
    from exp.common.project import ProjectProviderFreeStage as ProjectProviderFreeStage
    from exp.common.project import ProjectRetrievalConfiguration as ProjectRetrievalConfiguration
    from exp.common.project import ProjectStage as ProjectStage
    from exp.common.project import ProjectStageEvent as ProjectStageEvent
    from exp.common.project import ProjectStore as ProjectStore
    from exp.common.project import ProjectSystemConfiguration as ProjectSystemConfiguration
    from exp.common.project import (
        ProjectTracePreparationSettings as ProjectTracePreparationSettings,
    )
    from exp.common.project import export_project_bundle as export_project_bundle
    from exp.common.project import restore_project_bundle as restore_project_bundle
    from exp.optimize.evaluation.contracts import EvaluationBudget as EvaluationBudget
    from exp.optimize.evaluation.contracts import EvaluationServices as EvaluationServices
    from exp.optimize.evaluation.contracts import EvaluationSetup as EvaluationSetup
    from exp.optimize.evaluation.judging.contracts import (
        JudgeCalibrationBudget as JudgeCalibrationBudget,
    )
    from exp.optimize.evaluation.judging.contracts import (
        ManualJudgeCalibrationResult as ManualJudgeCalibrationResult,
    )
    from exp.optimize.evaluation.judging.contracts import ManualJudgeLabel as ManualJudgeLabel
    from exp.optimize.evaluation.judging.service import (
        ManualJudgeCalibrationPlan as ManualJudgeCalibrationPlan,
    )
    from exp.optimize.evaluation.judging.service import ManualJudgeSetupPlan as ManualJudgeSetupPlan
    from exp.optimize.evaluation.judging.service import (
        calibrate_manual_judge as calibrate_manual_judge,
    )
    from exp.optimize.evaluation.judging.service import (
        commit_manual_judge_setup as commit_manual_judge_setup,
    )
    from exp.optimize.evaluation.judging.service import (
        estimate_manual_judge_budget as estimate_manual_judge_budget,
    )
    from exp.optimize.evaluation.judging.service import (
        prepare_manual_judge_calibration as prepare_manual_judge_calibration,
    )
    from exp.optimize.evaluation.judging.service import (
        prepare_manual_judge_setup as prepare_manual_judge_setup,
    )
    from exp.optimize.evaluation.judging.template_bind import judge_template as judge_template
    from exp.optimize.evaluation.planning import EvaluationCostPlan as EvaluationCostPlan
    from exp.optimize.evaluation.planning import (
        estimate_model_evaluation as estimate_model_evaluation,
    )
    from exp.optimize.evaluation.prepare import ModelEvaluationOptions as ModelEvaluationOptions
    from exp.optimize.evaluation.prepare import PreparedModelEvaluation as PreparedModelEvaluation
    from exp.optimize.evaluation.prepare import prepare_model_evaluation as prepare_model_evaluation
    from exp.optimize.evaluation.runtime import (
        run_prepared_model_evaluation as run_prepared_model_evaluation,
    )
    from exp.optimize.evaluation.service import ModelEvaluationResult as ModelEvaluationResult
    from exp.optimize.evaluation.service import evaluate_models as evaluate_models
    from exp.runtime.models import RuntimeModelCatalog as RuntimeModelCatalog
    from exp.runtime.models.budget import SpendLimitReached as SpendLimitReached
    from exp.runtime.router.application import load_project_router as load_project_router
    from exp.runtime.router.application import load_router as load_router
    from exp.runtime.router.economics import (
        BillingSourceEconomics as BillingSourceEconomics,
    )
    from exp.runtime.router.economics import (
        RoutedCompletionEconomics as RoutedCompletionEconomics,
    )
    from exp.runtime.router.economics import (
        RoutedProviderComponent as RoutedProviderComponent,
    )
    from exp.runtime.router.economics import (
        RoutedProviderOperation as RoutedProviderOperation,
    )
    from exp.runtime.router.economics import (
        RoutedSpendDisposition as RoutedSpendDisposition,
    )
    from exp.runtime.router.economics import RoutedSpendLedger as RoutedSpendLedger
    from exp.runtime.router.runtime import RoutedModelResponse as RoutedModelResponse
    from exp.runtime.router.runtime import RouterRuntime as RouterRuntime
    from exp.simulation.build import BuildReviewReadiness as BuildReviewReadiness
    from exp.simulation.build import ProjectBuild as ProjectBuild
    from exp.simulation.build import TaskSetBuild as TaskSetBuild
    from exp.simulation.build import build_project as build_project
    from exp.simulation.build import build_task_set as build_task_set
    from exp.simulation.build import (
        load_project_provider_free_stage as load_project_provider_free_stage,
    )
    from exp.simulation.build import prepare_project_traces as prepare_project_traces
    from exp.simulation.world_model.application import WorldModel as WorldModel
    from exp.simulation.world_model.application import (
        WorldModelLoadError as WorldModelLoadError,
    )
    from exp.simulation.world_model.application import (
        WorldModelObservation as WorldModelObservation,
    )
    from exp.simulation.world_model.application import (
        WorldModelSession as WorldModelSession,
    )
    from exp.simulation.world_model.application import (
        WorldModelSessionError as WorldModelSessionError,
    )
    from exp.simulation.world_model.application import (
        WorldModelSessionLimits as WorldModelSessionLimits,
    )
    from exp.simulation.world_model.application import load_world_model as load_world_model

_EXPORT_MODULES = {
    "ModelEvaluationReport": "exp.common.evaluations.model_report",
    "EvaluationBudget": "exp.optimize.evaluation.contracts",
    "EvaluationServices": "exp.optimize.evaluation.contracts",
    "EvaluationSetup": "exp.optimize.evaluation.contracts",
    "EvaluationCostPlan": "exp.optimize.evaluation.planning",
    "estimate_model_evaluation": "exp.optimize.evaluation.planning",
    "ModelEvaluationOptions": "exp.optimize.evaluation.prepare",
    "PreparedModelEvaluation": "exp.optimize.evaluation.prepare",
    "prepare_model_evaluation": "exp.optimize.evaluation.prepare",
    "run_prepared_model_evaluation": "exp.optimize.evaluation.runtime",
    "SpendLimitReached": "exp.runtime.models.budget",
    "ModelEvaluationResult": "exp.optimize.evaluation.service",
    "evaluate_models": "exp.optimize.evaluation.service",
    "ManualJudgeSetupPlan": "exp.optimize.evaluation.judging.service",
    "ManualJudgeCalibrationPlan": "exp.optimize.evaluation.judging.service",
    "prepare_manual_judge_setup": "exp.optimize.evaluation.judging.service",
    "commit_manual_judge_setup": "exp.optimize.evaluation.judging.service",
    "prepare_manual_judge_calibration": "exp.optimize.evaluation.judging.service",
    "estimate_manual_judge_budget": "exp.optimize.evaluation.judging.service",
    "calibrate_manual_judge": "exp.optimize.evaluation.judging.service",
    "ManualJudgeLabel": "exp.optimize.evaluation.judging.contracts",
    "JudgeCalibrationBudget": "exp.optimize.evaluation.judging.contracts",
    "ManualJudgeCalibrationResult": "exp.optimize.evaluation.judging.contracts",
    "JudgeDefinition": "exp.common.judging",
    "RubricDimension": "exp.common.judging",
    "ScoreAnchor": "exp.common.judging",
    "judge_template": "exp.optimize.evaluation.judging.template_bind",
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
    "ExportedProjectBundle": "exp.common.project",
    "export_project_bundle": "exp.common.project",
    "restore_project_bundle": "exp.common.project",
    "ProjectProviderFreeStage": "exp.common.project",
    "ProjectBudgetConfiguration": "exp.common.project",
    "ProjectModelConfiguration": "exp.common.project",
    "ProjectRetrievalConfiguration": "exp.common.project",
    "ProjectStage": "exp.common.project",
    "ProjectStageEvent": "exp.common.project",
    "ProjectStore": "exp.common.project",
    "ProjectSystemConfiguration": "exp.common.project",
    "ProjectTracePreparationSettings": "exp.common.project",
    "BuildReviewReadiness": "exp.simulation.build",
    "ProjectBuild": "exp.simulation.build",
    "TaskSetBuild": "exp.simulation.build",
    "build_project": "exp.simulation.build",
    "build_task_set": "exp.simulation.build",
    "load_project_provider_free_stage": "exp.simulation.build",
    "prepare_project_traces": "exp.simulation.build",
    "WorldModel": "exp.simulation.world_model.application",
    "WorldModelLoadError": "exp.simulation.world_model.application",
    "WorldModelObservation": "exp.simulation.world_model.application",
    "WorldModelSession": "exp.simulation.world_model.application",
    "WorldModelSessionError": "exp.simulation.world_model.application",
    "WorldModelSessionLimits": "exp.simulation.world_model.application",
    "load_world_model": "exp.simulation.world_model.application",
    "FidelityReport": "exp.common.evaluations",
    "build_fidelity_evaluation_plan": "exp.common.evaluations",
    "build_fidelity_report": "exp.common.evaluations",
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
