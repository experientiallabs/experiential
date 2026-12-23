"""Compose independent feature, clustering, review and error operations."""

from __future__ import annotations

from exp.build.analyze.base import AnalysisModels, Views
from exp.build.analyze.contracts import AnalysisPolicy, AnalysisResult, RerunFrom
from exp.build.analyze.families.clustering import cluster_features
from exp.build.analyze.families.review import review_families
from exp.build.analyze.tagging.service import tag_environment, tag_errors
from exp.build.analyze.verify import LEVELS, family_views, feature_matrix, verify_analysis_inputs
from exp.build.analyze.views import evidence_views
from exp.build.prepare.evidence_records import PreparedEvidence


def analyze_evidence(
    evidence: PreparedEvidence,
    policy: AnalysisPolicy,
    models: AnalysisModels,
) -> AnalysisResult:
    """Analyze prepared evidence in memory using caller-owned Experiential bindings.

    Args:
        evidence: Sanitized prepared evidence for the whole corpus.
        policy: Typed controls for the environment and error banks, clustering and review.
        models: Caller-owned model interface responsible for admission and accounting.

    Returns:
        Complete scored evidence and reviewed memberships without project publication.

    Raises:
        ValueError: Required evidence, scores, approved families or error banks are absent.
    """
    return analyze_views(evidence_views(evidence), policy, models)


def analyze_views(
    views: Views,
    policy: AnalysisPolicy,
    models: AnalysisModels,
    *,
    baseline: AnalysisResult | None = None,
    rerun_from: RerunFrom | None = None,
) -> AnalysisResult:
    """Run in dependency order using verified upstream steps for intentional reruns.

    Args:
        views: Full set of canonical evidence units.
        policy: Analysis settings bound to the same inputs as any supplied baseline.
        models: Authorized role bindings.
        baseline: Earlier verified result for the same operation settings.
        rerun_from: Step whose results and dependent work should be refreshed.

    Returns:
        Complete analysis retaining original graph, unit and leakage links.

    Raises:
        ValueError: An input or exact baseline is missing, or a step is incomplete.
    """
    requests = tuple(v for v in views if v.level == "request")
    if not requests or policy.clustering.request is None:
        raise ValueError("Family review requires prepared requests and enabled request clustering.")
    if (baseline is None) != (rerun_from is None):
        raise ValueError("Supply the verified baseline and rerun step together.")
    verify_analysis_inputs(views, policy)
    config = policy.tagging
    if baseline is None or rerun_from == "discovery":
        environment = tag_environment(views, config, models)
    elif rerun_from == "tagging":
        before = baseline.environment
        fixed = config.model_copy(update={"bank": before.bank, "mode": "fixed"})
        rescored = tag_environment(views, fixed, models)
        environment = rescored.model_copy(
            update={
                "selection": before.selection,
                "samples": before.samples,
                "pilot_scores": before.pilot_scores,
                "unmatched": rescored.unmatched if config.mode == "fixed" else (),
            }
        )
    else:
        environment = baseline.environment
    if baseline is not None and rerun_from in ("review", "errors"):
        clusters = baseline.clusters
    else:
        clusters = {
            level: cluster_features(
                feature_matrix(views, environment, level), spec, seed=config.seed
            )
            for level in LEVELS
            if (spec := policy.clustering.for_level(level)) is not None
        }
    if baseline is not None and rerun_from == "errors":
        review = baseline.review
    else:
        review = review_families(
            requests,
            clusters["request"],
            models,
            policy.review,
            seed=config.seed,
            random_fraction=config.random_fraction,
        )
    shared = (
        baseline.shared
        if baseline is not None and rerun_from != "errors"
        else tag_errors(views, config, models)
    )
    additions = {}
    for family in review.families:
        members = family_views(views, family.members)
        scoped = tag_errors(members, config, models, family_id=family.family_id, shared=shared)
        levels = {q.level for q in (*shared.bank.questions, *scoped.bank.questions)}
        if not any(v.level in levels for v in members):
            raise ValueError(
                f"No usable error questions for {family.family_id}. Supply an error bank."
            )
        additions[family.family_id] = scoped
    return AnalysisResult(
        environment=environment,
        clusters=clusters,
        review=review,
        shared=shared,
        additions=additions,
    )
