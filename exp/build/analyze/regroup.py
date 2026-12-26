"""Regroup verified Analyze features offline, including after a private bundle restore."""

from __future__ import annotations

from datetime import UTC, datetime

from exp.build.analyze.artifacts import (
    _load_verified,
    completed_reference,
    publish_analysis,
    read_analysis,
    read_output,
)
from exp.build.analyze.calls import TOOL_ROLE, operation_directory
from exp.build.analyze.contracts import (
    STATE_ROLE,
    AnalysisBinding,
    AnalysisPolicy,
    AnalysisReport,
    AnalyzedCorpus,
)
from exp.build.analyze.engine import assemble
from exp.build.analyze.errors.contracts import ERROR_ROLES
from exp.build.analyze.errors.encoding import reinterpret, volumes
from exp.build.analyze.inventory import Corpus
from exp.build.analyze.state.encoding import decision
from exp.build.analyze.state.pipeline import coverage
from exp.build.analyze.verify import report_for
from exp.common.core.artifacts import ArtifactInput, stable_id
from exp.common.core.locks import file_write_lock
from exp.common.project import ProjectStore, artifact_input
from exp.common.release_revision import installed_execution_revision


class SavedFeatures:
    """Hold a verified feature source and its prepared corpus for repeated local comparisons."""

    def __init__(self, store: ProjectStore, checkpoint: ArtifactInput) -> None:
        """Verify both stored stages once. Refuse missing or inconsistent inputs."""
        self._store = store
        self._checkpoint = checkpoint
        self._source, evidence = _load_verified(store, checkpoint)
        self._corpus = Corpus(evidence)

    @property
    def policy(self) -> AnalysisPolicy:
        """Return the original policy for local comparisons."""
        return self._source.binding.policy

    def _binding(self, policy: AnalysisPolicy) -> AnalysisBinding:
        """Pin the source, its original Prepare dependency, vocabulary and feature aliases."""
        source = self._source.binding
        policy = AnalysisPolicy.model_validate(policy.model_dump())
        if (
            policy.state_enabled != source.policy.state_enabled
            or policy.decision_model != source.policy.decision_model
        ):
            raise ValueError(
                "Reuse the saved state setting and decision model or run from Prepare."
            )
        if policy.errors == "decision" and not source.error_vocabulary:
            raise ValueError("No recorded actor scores. Run decision analysis from Prepare.")
        pins = source.models.copy()
        if policy.errors != "decision":
            for role in ERROR_ROLES:
                pins.pop(role, None)
        return AnalysisBinding(
            upstream=source.upstream,
            producer=installed_execution_revision(),
            policy=policy,
            gateway_sha256=source.gateway_sha256,
            models=pins,
            error_vocabulary=source.error_vocabulary if policy.errors == "decision" else None,
            state_vocabulary=source.state_vocabulary,
            reused_from=self._checkpoint,
        )

    def regroup(self, policy: AnalysisPolicy) -> AnalyzedCorpus:
        """Compare a grouping policy without gateway access, new receipts or durable writes.

        Supply a policy based on this reader's policy. The saved model and question
        definitions stay fixed. Use errors off to skip recomputing local diagnostics.
        """
        binding = self._binding(policy)
        source = self._source.result
        states = {}
        reused = {TOOL_ROLE: len(source.embeddings)} if source.embeddings else {}
        if bank := binding.state_vocabulary:
            states = {
                r.request_id: decision(
                    bank,
                    r.state.evidence_sha256,
                    r.state.probabilities,
                    binding.policy.state_threshold,
                    ambiguity=binding.policy.state_ambiguity,
                    followups=r.state.followups,
                )
                for r in source.requests
                if r.state is not None
            }
            if states:
                reused[STATE_ROLE] = sum(row.batches for row in coverage(bank, states.values()))
        checks = {}
        if binding.error_vocabulary:
            checks = {
                r.request_id: reinterpret(r.error_checks, binding.policy.error_ambiguity)
                for r in source.requests
                if r.error_checks
            }
            reused.update(volumes(checks.values()))
        result = assemble(self._corpus, binding, source.embeddings.copy(), states, checks)
        # Tool schema mappings are mutable. A caller may inspect or edit a trial
        # without affecting the next trial on this reader.
        result = result.model_copy(
            update={
                "definitions": {k: t.model_copy(deep=True) for k, t in result.definitions.items()}
            }
        )
        report = report_for(
            binding,
            result,
            self._corpus,
            operation_id=stable_id("analysis", [binding.identity]),
            calls={},
            reused=reused,
            spend_by_alias={},
            spent_usd=0,
            ceiling_usd=0,
        )
        return AnalyzedCorpus(
            created_at=datetime.now(UTC),
            code_revision=binding.producer,
            inputs=(binding.upstream,),
            binding=binding,
            result=result,
            report=report,
        )

    def publish(self, policy: AnalysisPolicy) -> tuple[ArtifactInput, AnalysisReport]:
        """Verify a regrouping and return its checkpoint and report.

        Reuse a completed or interrupted result with the exact same source and policy.
        The returned report is available without reopening the full Prepare corpus.
        """
        binding = self._binding(policy)
        op = stable_id("analysis", [binding.identity])
        key = stable_id("analyzed", op)
        store = self._store
        folder = operation_directory(store, op)
        with file_write_lock(folder / "active", what="analysis operation", timeout_s=1):
            if saved := completed_reference(store, op):
                output = read_analysis(store, saved, binding.upstream, self._corpus)
            elif store.artifacts.exists(key):
                ref = artifact_input(store.artifacts.read(key).manifest)
                output = read_output(store, ref, binding.upstream, self._corpus)
            else:
                output = self.regroup(policy)
            if output.binding != binding:
                raise ValueError("Saved features changed. Reload the exact analysis checkpoint.")
            return saved or publish_analysis(store, output), output.report
