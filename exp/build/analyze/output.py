"""Resolve approved families against one verified, private analysis snapshot."""

from exp.build.analyze.contracts import (
    AnalysisResult,
    EnvironmentFamily,
    FamilyEvidence,
    RecordedAction,
    RecordedCall,
    RecordedInput,
    RequestEvidence,
    TraceOrigin,
)
from exp.build.analyze.errors.contracts import ErrorVocabulary
from exp.build.analyze.inventory import action_id, observation_id
from exp.build.analyze.state.contracts import StateSummary, StateVocabulary
from exp.build.analyze.state.encoding import summarize
from exp.build.prepare.evidence_records import HistoryIndex, PreparedEvidence, PreparedRequest
from exp.common.core.artifacts import ArtifactInput


class AnalysisSnapshot:
    """Read approved families from the verified snapshot opened by load_analysis.

    The reader holds private evidence in memory. Family lookups perform no I/O
    and materialize only the requested members. A recorded history can contain
    prior turns from the same conversation regardless of family membership.
    """

    def __init__(
        self,
        checkpoint: ArtifactInput,
        result: AnalysisResult,
        evidence: PreparedEvidence,
        state_vocabulary: StateVocabulary | None,
        error_vocabulary: ErrorVocabulary | None,
    ) -> None:
        """Index the already verified records once for all subsequent family selections."""
        self._checkpoint = checkpoint
        self._state_vocabulary = state_vocabulary
        self._error_vocabulary = error_vocabulary
        self._approved = result.families
        self._families = {family.family_id: family for family in result.families}
        self._profiles = {p.request_id: p for p in result.requests}
        self._capabilities = result.capabilities
        self._requests = {r.request_id: r for r in evidence.requests}
        self._groups = {rid: g.lineage_group_id for g in evidence.groups for rid in g.request_ids}
        self._traces = {
            t.trace_ref: TraceOrigin(
                trace_ref=t.trace_ref,
                source_id=t.source_id,
                trace_id=t.trace_id,
                trace_sha256=t.trace_sha256,
            )
            for t in evidence.traces
        }
        self._history = HistoryIndex(evidence)
        self._inputs = {item.input_id: item for item in evidence.inputs}
        self._calls = {call.call_id: call for call in evidence.calls}

    @property
    def checkpoint(self) -> ArtifactInput:
        """Return the verified checkpoint for this snapshot."""
        return self._checkpoint

    @property
    def approved_families(self) -> tuple[EnvironmentFamily, ...]:
        """Return only final accepted families in the checkpoint's deterministic order."""
        return tuple(f.model_copy(deep=True) for f in self._approved)

    @property
    def error_vocabulary(self) -> ErrorVocabulary | None:
        """Expose the immutable actor checks pinned by this checkpoint."""
        return self._error_vocabulary

    @property
    def state_vocabulary(self) -> StateVocabulary | None:
        """Return the immutable question definitions from the checkpoint."""
        return self._state_vocabulary

    def _family(self, family_id: str, revision: str | None) -> EnvironmentFamily:
        """Check the selected family before accessing any member's private records."""
        family = self._families.get(family_id)
        if family is None:
            raise ValueError("Unknown approved family. Select an ID from approved_families.")
        if revision is not None and family.revision != revision:
            raise ValueError("Family revision differs. Select the original analysis checkpoint.")
        return family

    def family_state(
        self,
        family_id: str,
        *,
        revision: str | None = None,
        exclude_groups: frozenset[str] = frozenset(),
    ) -> StateSummary | None:
        """Exclude all members of held-out groups before counting or averaging state."""
        family = self._family(family_id, revision)
        if not exclude_groups or self._state_vocabulary is None:
            return family.state_summary
        return summarize(
            self._state_vocabulary,
            (
                self._profiles[k].state
                for k in family.members
                if self._groups[k] not in exclude_groups
            ),
        )

    def family_evidence(self, family_id: str, *, revision: str | None = None) -> FamilyEvidence:
        """Resolve independent inputs and profiles for one exact family."""
        family = self._family(family_id, revision)
        return FamilyEvidence(
            checkpoint=self._checkpoint,
            family=family.model_copy(deep=True),
            requests=tuple(self._member(self._requests[rid]) for rid in family.members),
            capabilities=self._capabilities,
        )

    def _member(self, request: PreparedRequest) -> RequestEvidence:
        """Resolve the original request and its distinct incident evidence."""
        key = request.request_id
        profile = self._profiles[key]
        active = set(profile.capabilities)
        return RequestEvidence(
            request_id=key,
            conversation_id=request.conversation_id,
            ordinal=request.ordinal,
            leakage_group_id=self._groups[key],
            traces=tuple(self._traces[ref] for ref in request.trace_refs),
            input=self._input(request.input_id),
            calls=tuple(self._call(call_id) for call_id in request.call_ids),
            status=request.status,
            replayable=request.replayable,
            profile=profile.model_copy(deep=True),
            environment_vector=tuple(
                1 if c.capability_id in active else 0 for c in self._capabilities
            ),
        )

    def _input(self, input_id: str) -> RecordedInput:
        """Keep the original sanitized cutoff and fidelity flags for this exact input."""
        item = self._inputs[input_id]
        return RecordedInput(
            input_id=input_id,
            messages=() if item.missing else self._history.input_messages(input_id),
            tools=item.tools,
            instructions=item.instructions,
            context=item.context,
            redacted=item.redacted,
            truncated=item.truncated,
            missing=item.missing,
            exact=item.exact,
        )

    def _call(self, call_id: str) -> RecordedCall:
        """Link source spans and evidence IDs even for repeated or unpaired tool attempts."""
        call = self._calls[call_id]
        return RecordedCall(
            call_id=call_id,
            trace_ref=call.trace_ref,
            span_ids=call.span_ids,
            model_id=call.model_id,
            input=self._input(call.input_id),
            output=call.output,
            status=call.status,
            actions=tuple(
                RecordedAction(
                    action_id=action_id(call_id, action.span_id),
                    observation_id=observation_id(call_id, action.result_span_id)
                    if action.result_span_id is not None
                    else None,
                    span_id=action.span_id,
                    result_span_id=action.result_span_id,
                    tool_call_id=action.tool_call_id,
                    name=action.name,
                    arguments=action.arguments,
                    result=action.result,
                    failed=action.failed,
                )
                for action in call.actions
            ),
        )
