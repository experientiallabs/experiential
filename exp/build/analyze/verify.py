"""Rebuild all deterministic decisions from the prepared evidence and pinned model results."""

from __future__ import annotations

import math
from collections import Counter

from exp.build.analyze.calls import TOOL_ROLE
from exp.build.analyze.contracts import (
    STATE_ROLE,
    AnalysisBinding,
    AnalysisReport,
    AnalysisResult,
    AnalyzedCorpus,
)
from exp.build.analyze.engine import analyze
from exp.build.analyze.errors.contracts import REQUEST_ROLE, TURN_ROLE
from exp.build.analyze.errors.encoding import summarize
from exp.build.analyze.errors.encoding import volumes as error_volumes
from exp.build.analyze.inventory import Corpus, tool_text
from exp.build.analyze.state.pipeline import coverage, receipts
from exp.common.core.artifacts import JsonObject, assert_secret_free, sha256_json, stable_id
from exp.common.models import Embedding


class RecordedModels:
    """Supply only exact model evidence from a completed analysis, without I/O."""

    def __init__(self, result: AnalysisResult) -> None:
        """Resolve tool vectors by text and state scores by packet digest."""
        self._tools = {
            tool_text(t): result.embeddings[k]
            for k, t in result.definitions.items()
            if k in result.embeddings
        }
        self._scores = {
            STATE_ROLE: {
                digest: answers
                for r in result.requests
                if r.state
                for digest, answers in receipts(r.state)
            },
            TURN_ROLE: {
                turn.evidence_sha256: turn.probabilities
                for row in result.requests
                if row.error_checks
                for turn in row.error_checks.turns
            },
            REQUEST_ROLE: {
                row.error_checks.request.evidence_sha256: row.error_checks.request.probabilities
                for row in result.requests
                if row.error_checks and row.error_checks.request
            },
        }

    def decide(
        self, role: str, digest: str, data: JsonObject, questions: dict[str, str]
    ) -> dict[str, float]:
        """Replay only decisions matching the reconstructed role, evidence and questions."""
        scores = self._scores[role].get(digest)
        if scores is None or scores.keys() != questions.keys():
            raise ValueError(f"Missing {role} decision evidence. Restore verified analysis.")
        return scores

    def embed(self, text: str) -> Embedding:
        """Require coverage of this exact embedding input."""
        found = self._tools.get(text)
        if found is None:
            raise ValueError("Missing embedding evidence. Restore verified analysis.")
        return found


def report_for(
    binding: AnalysisBinding,
    result: AnalysisResult,
    corpus: Corpus,
    *,
    operation_id: str,
    calls: dict[str, int],
    reused: dict[str, int],
    spend_by_alias: dict[str, float],
    spent_usd: float,
    ceiling_usd: float,
) -> AnalysisReport:
    """Derive coverage and incident counts from all requests, including unassigned ones."""
    return AnalysisReport(
        operation_id=operation_id,
        upstream=binding.upstream,
        binding_sha256=binding.identity,
        requests=len(result.requests),
        conversations=len({r.conversation_id for r in corpus.requests.values()}),
        groups=len(corpus.evidence.groups),
        tools=len(result.definitions),
        dimensions=len(result.capabilities),
        state_levels=coverage(
            binding.state_vocabulary, (r.state for r in result.requests if r.state)
        )
        if binding.state_vocabulary and binding.state_vocabulary.depth > 1
        else (),
        state_dimensions=len(binding.state_vocabulary.feature_ids)
        if binding.state_vocabulary
        else 0,
        state_requests=sum(r.state is not None for r in result.requests),
        families={f.family_id: len(f.members) for f in result.families},
        family_revisions={f.family_id: f.revision for f in result.families},
        assigned=sum(len(f.members) for f in result.families),
        exclusions=dict(Counter(p.disposition for p in result.requests if not p.family_id)),
        signals=dict(Counter(s.kind for r in result.requests for s in r.signals)),
        incidents=dict(Counter(i.kind for r in result.requests for i in r.incidents)),
        assessments=dict(Counter(r.assessment for r in result.requests)),
        error_checks=summarize(
            binding.error_vocabulary, (r.error_checks for r in result.requests if r.error_checks)
        )
        if binding.error_vocabulary
        else None,
        calls=calls,
        reused=reused,
        spend_by_alias=spend_by_alias,
        spent_usd=spent_usd,
        ceiling_usd=ceiling_usd,
    )


def verify_analysis(output: AnalyzedCorpus, corpus: Corpus) -> None:
    """Validate exact coverage, assignments, medoids, error references and metering."""
    assert_secret_free(output)
    result = output.result
    binding = output.binding
    report = output.report
    roles = set(binding.policy.decision_roles)
    if any(row.definitions for row in corpus.inventory.values()):
        roles.add(TOOL_ROLE)
    for role in binding.policy.decision_roles:
        pin = binding.models.get(role)
        if (
            pin is None
            or pin.model.kind != "decision"
            or pin.alias != binding.policy.decision_model
            or pin != binding.models.get(binding.policy.decision_roles[0])
        ):
            raise ValueError("Decision model pins differ from the analysis policy.")
    if (
        set(binding.models) != roles
        or len({pin.endpoint_sha256 for pin in binding.models.values()}) > 1
        or (TOOL_ROLE in roles and binding.models[TOOL_ROLE].model.kind != "embedding")
    ):
        raise ValueError("Analysis model pins differ from its policy.")
    if binding.reused_from and (
        report.calls or report.spent_usd or report.ceiling_usd or report.spend_by_alias
    ):
        raise ValueError("Offline regrouping must use only recorded features and local checks.")
    rebuilt = analyze(corpus, binding, RecordedModels(result))
    if sha256_json(rebuilt) != sha256_json(result):
        raise ValueError("Analysis differs from recorded evidence. Restore verified analysis.")
    expected = report_for(
        binding,
        result,
        corpus,
        operation_id=stable_id("analysis", [binding.identity]),
        calls=report.calls,
        reused=report.reused,
        spend_by_alias=report.spend_by_alias,
        spent_usd=report.spent_usd,
        ceiling_usd=report.ceiling_usd,
    )
    volumes = Counter(
        {
            TOOL_ROLE: len(result.definitions),
            **error_volumes(r.error_checks for r in result.requests if r.error_checks),
            STATE_ROLE: sum(row.batches for row in expected.state_levels)
            if expected.state_levels
            else len({p.state.evidence_sha256 for p in result.requests if p.state}),
        }
    )
    if (
        expected != report
        or report.assigned + sum(report.exclusions.values()) != report.requests
        or any(
            n <= 0 or role not in roles
            for events in (report.calls, report.reused)
            for role, n in events.items()
        )
        or Counter(report.calls) + Counter(report.reused) != volumes
        or any(v < 0 or not math.isfinite(v) for v in report.spend_by_alias.values())
        or not set(report.spend_by_alias) <= {pin.alias for pin in binding.models.values()}
        or not math.isclose(sum(report.spend_by_alias.values()), report.spent_usd, abs_tol=1e-12)
        or report.spent_usd > report.ceiling_usd
    ):
        raise ValueError("Analysis report differs from the verified result.")
