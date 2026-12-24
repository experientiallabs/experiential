"""Verify the lineage of analysis outputs against a recovered prepared request graph."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterator

from exp.build.analyze.base import Level, Views
from exp.build.analyze.contracts import (
    AnalysisBinding,
    AnalysisPolicy,
    AnalysisReport,
    AnalysisResult,
    AnalyzedCorpus,
    RerunFrom,
)
from exp.build.analyze.families.contracts import FeatureMatrix, FeatureRow
from exp.build.analyze.families.review import verify_review_views
from exp.build.analyze.tagging.contracts import Question, ScoreRow, TaggingResult
from exp.build.analyze.tagging.sampling import pilot_views
from exp.build.analyze.tagging.scoring import aligned_vectors, question_batches
from exp.build.analyze.tagging.service import verify_discovery
from exp.build.analyze.views import compact_view
from exp.common.core.artifacts import ArtifactInput, assert_secret_free, sha256_json, stable_id

LEVELS: tuple[Level, ...] = ("conversation", "request", "call", "action", "observation")


def family_views(views: Views, members: tuple[str, ...]) -> Views:
    """Keep member evidence, including shared setup even for cross-family conversations."""
    selected = set(members)
    roots = {v.conversation_id: v for v in views if v.level == "conversation"}
    seen: set[str] = set()
    subset = []
    for v in views:
        if v.level == "conversation" or v.request_id not in selected:
            continue
        if v.conversation_id not in seen:
            seen.add(v.conversation_id)
            subset.append(roots[v.conversation_id].model_copy(update={"request_id": v.request_id}))
        subset.append(v)
    return tuple(subset)


def feature_columns(questions: tuple[Question, ...], level: Level) -> tuple[str, ...]:
    """Resolve applicable environment columns identically for planning and clustering."""
    order = ("conversation", "request") if level == "request" else (level,)
    columns = tuple(f"{part}:{q.id}" for part in order for q in questions if q.level == part)
    if not columns:
        raise ValueError(
            f"Missing {level} features. Supply questions at this level or disable its clustering."
        )
    return columns


def verify_analysis_inputs(views: Views, policy: AnalysisPolicy) -> None:
    """Validate evidence and fixed columns before scheduling any paid analysis."""
    fixed = policy.tagging.bank if policy.tagging.mode == "fixed" else None
    levels = {view.level for view in views}
    for level in LEVELS:
        if policy.clustering.for_level(level) is None:
            continue
        if fixed:
            feature_columns(fixed.select("environment"), level)
        if level not in levels:
            raise ValueError(
                f"No prepared {level} units. Supply evidence or disable its clustering."
            )
    if fixed is None:
        return
    # Family membership is decided by review. A scoped addition cannot provide
    # coverage for a different family or for a request reviewed on its own.
    applicable = {q.level for q in fixed.select("error")}
    requests = [v.request_id for v in views if v.level == "request"]
    if len(requests) == 1:
        # The only possible approved family has a known identity.
        applicable.update(q.level for q in fixed.select("error", stable_id("family", requests)))
    if "conversation" in applicable or "request" in applicable:
        return
    covered = {v.request_id for v in views if v.level in applicable}
    if not covered.issuperset(requests):
        raise ValueError(
            "No usable error questions for some requests. Include a shared error question "
            "at a level present for every request, such as request or conversation."
        )


def feature_matrix(views: Views, result: TaggingResult, level: Level) -> FeatureMatrix:
    """Build a level-qualified dense matrix in the canonical input and bank orders."""
    columns = feature_columns(result.bank.questions, level)
    rows = tuple(
        FeatureRow(unit_id=v.unit_id, group_id=v.group_id, values=result.vectors[v.unit_id])
        for v in views
        if v.level == level and v.unit_id in result.vectors
    )
    if not rows or len(rows) != sum(v.level == level for v in views):
        raise ValueError(f"Incomplete {level} evidence. Check inputs and resume scoring.")
    return FeatureMatrix(level=level, columns=columns, rows=rows)


def _scopes(result: AnalysisResult, views: Views) -> Iterator[tuple[TaggingResult, Views]]:
    """Pair every matrix with its authorized evidence scope."""
    yield result.environment, views
    yield result.shared, views
    for family in result.review.families:
        scope = family_views(views, family.members)
        bank = result.additions[family.family_id]
        levels = {q.level for q in (*bank.bank.questions, *result.shared.bank.questions)}
        if not any(v.level in levels for v in scope):
            raise ValueError(
                f"No usable error questions for {family.family_id}. Supply an applicable bank."
            )
        yield bank, scope


def _verify_rows(
    rows: tuple[ScoreRow, ...],
    questions: tuple[Question, ...],
    role: str,
    views: Views,
    binding: AnalysisBinding,
) -> None:
    """Require complete provenance, including exact post-compression input digests."""
    scores = {row.unit_id: row for row in rows}
    columns = {}
    capacity: dict[Level, int] = {}
    for level in {q.level for q in questions}:
        if role not in binding.models:
            raise ValueError("Missing scoring model. Restore the verified analysis.")
        selected = [q for q in questions if q.level == level]
        columns[level] = tuple(q.id for q in selected)
        _, capacity[level] = question_batches(selected, binding.models[role].model.context_tokens)
    for view in views:
        if view.level not in capacity:
            continue
        row = scores.pop(view.unit_id, None)
        if (
            row is None
            or row.request_id != view.request_id
            or row.level != view.level
            or row.question_ids != columns[view.level]
            or row.evidence_sha256 != sha256_json(compact_view(view, capacity[view.level]).state)
        ):
            raise ValueError(
                "Missing or changed evidence in scoring rows. Resume analysis from verified inputs."
            )
    if scores or len({row.unit_id for row in rows}) != len(rows):
        raise ValueError("Unexpected or duplicate decision rows. Restore verified evidence.")


def _verify_scores(result: TaggingResult, views: Views, binding: AnalysisBinding) -> None:
    """Validate decisions from discovery and the full pass against their separate scopes."""
    environment = result.purpose == "environment"
    asked = verify_discovery(result, views, binding.policy.tagging)
    pilot = pilot_views(views, result.samples.pilot) if result.samples else ()
    pilot_role = "discovery.pilot" if environment else "errors.pilot"
    _verify_rows(result.pilot_scores, asked, pilot_role, pilot, binding)
    role = "tagging.environment" if environment else "errors.score"
    _verify_rows(result.scores, result.bank.questions, role, views, binding)
    if aligned_vectors(views, result.scores, environment=environment) != result.vectors:
        raise ValueError(
            "Score vectors differ from recorded evidence. Restore a verified checkpoint."
        )


def report_for(
    binding: AnalysisBinding,
    result: AnalysisResult,
    views: Views,
    *,
    operation_id: str,
    baseline: ArtifactInput | None,
    rerun_from: RerunFrom | None,
    calls: dict[str, int],
    reused: dict[str, int],
    spend_by_alias: dict[str, float],
    spent_usd: float,
    ceiling_usd: float,
) -> AnalysisReport:
    """Compute coverage and costs directly from verified memberships and receipts."""
    families = {f.family_id: len(f.members) for f in result.review.families}
    banks = (result.environment, result.shared, *result.additions.values())
    requests = [v for v in views if v.level == "request"]
    return AnalysisReport(
        operation_id=operation_id,
        upstream=binding.upstream,
        binding_sha256=binding.identity,
        baseline=baseline,
        rerun_from=rerun_from,
        requests=len(requests),
        conversations=len({v.conversation_id for v in requests}),
        groups=len({v.group_id for v in requests}),
        dimensions=len(result.environment.vectors[requests[0].unit_id]),
        clusters=result.clusters["request"].count,
        families=families,
        family_revisions={f.family_id: f.revision for f in result.review.families},
        selection_reasons=dict(Counter(s.reason for bank in banks for s in bank.selection)),
        assigned=sum(families.values()),
        rejected=sum(v.verdict == "reject" for v in result.review.unassigned),
        uncertain=sum(v.verdict == "uncertain" for v in result.review.unassigned),
        shared_questions=result.shared.active_count,
        family_questions={fid: bank.active_count for fid, bank in result.additions.items()},
        calls=calls,
        reused=reused,
        spend_by_alias=spend_by_alias,
        spent_usd=spent_usd,
        ceiling_usd=ceiling_usd,
    )


def verify_analysis(output: AnalyzedCorpus, views: Views) -> None:
    """Validate the complete graph before publication, reuse or a portable restore."""
    assert_secret_free(output)
    result = output.result
    binding = output.binding
    config = binding.policy
    for bank, scope in _scopes(result, views):
        _verify_scores(bank, scope, binding)
    if set(result.clusters) != {
        key for key in LEVELS if config.clustering.for_level(key) is not None
    }:
        raise ValueError("Enabled cluster levels differ. Recompute analysis.")
    for level, clustering in result.clusters.items():
        if (
            clustering.spec != config.clustering.for_level(level)
            or clustering.seed != config.tagging.seed
        ):
            raise ValueError("Clustering policy mismatch. Recompute analysis.")
        clustering.verify(feature_matrix(views, result.environment, level))
    if (
        result.review.config != config.review
        or result.review.seed != config.tagging.seed
        or result.review.random_fraction != config.tagging.random_fraction
    ):
        raise ValueError("Review settings differ. Restore a verified analysis.")
    requests = tuple(v for v in views if v.level == "request")
    result.review.verify(requests, result.clusters["request"])
    verify_review_views(result.review, requests)
    report = output.report
    expected = report_for(
        binding,
        result,
        views,
        operation_id=report.operation_id,
        baseline=report.baseline,
        rerun_from=report.rerun_from,
        calls=report.calls,
        reused=report.reused,
        spend_by_alias=report.spend_by_alias,
        spent_usd=report.spent_usd,
        ceiling_usd=report.ceiling_usd,
    )
    if (
        expected != report
        or report.assigned + report.rejected + report.uncertain != len(requests)
        or not math.isclose(
            math.fsum(report.spend_by_alias.values()), report.spent_usd, abs_tol=1e-12
        )
        or report.spent_usd > report.ceiling_usd
    ):
        raise ValueError(
            "Analysis report differs from membership evidence. Restore the verified checkpoint."
        )
