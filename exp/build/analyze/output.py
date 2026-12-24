"""Resolve approved families against one verified, private analysis snapshot."""

from collections import defaultdict

from exp.build.analyze.contracts import (
    AnalysisResult,
    FamilyEvidence,
    RecordedAction,
    RecordedCall,
    RecordedInput,
    RequestEvidence,
    ScoredQuestion,
    TraceOrigin,
)
from exp.build.analyze.families.contracts import EnvironmentFamily
from exp.build.analyze.tagging.contracts import ScoreRow, TaggingResult
from exp.build.analyze.views import action_id, observation_id
from exp.build.prepare.evidence_records import HistoryIndex, PreparedEvidence, PreparedRequest
from exp.common.core.artifacts import ArtifactInput


class _Scores:
    """Index one question vocabulary without copying a probability per member."""

    def __init__(self, result: TaggingResult) -> None:
        """Keep shared setup indexed by conversation even if its first request was rejected."""
        self.bank = result.bank
        self._questions = {question.id: question for question in result.bank.questions}
        self._setup: dict[str, ScoreRow] = {}
        self._rows: defaultdict[str, list[ScoreRow]] = defaultdict(list)
        for row in result.scores:
            if row.level == "conversation":
                self._setup[row.unit_id] = row
            else:
                self._rows[row.request_id].append(row)

    def member(self, request: PreparedRequest) -> tuple[ScoredQuestion, ...]:
        """Attach each applicable question to its original probability and evidence."""
        setup = self._setup.get(request.conversation_id)
        rows = list(self._rows.get(request.request_id, ()))
        if setup is not None:
            rows.insert(0, setup)
        return tuple(
            ScoredQuestion(
                question=self._questions[key],
                probability=value,
                unit_id=row.unit_id,
                evidence_sha256=row.evidence_sha256,
            )
            for row in rows
            for key, value in zip(row.question_ids, row.values, strict=True)
        )


class AnalysisSnapshot:
    """Read approved families from the verified snapshot opened by load_analysis.

    The reader holds private evidence in memory. Family lookups perform no I/O
    and materialize only the requested members. A recorded history can contain
    prior turns from the same conversation regardless of family membership.
    """

    def __init__(
        self, checkpoint: ArtifactInput, result: AnalysisResult, evidence: PreparedEvidence
    ) -> None:
        """Index the already verified records once for all subsequent family selections."""
        self._checkpoint = checkpoint
        self._approved = result.review.families
        self._families = {family.family_id: family for family in result.review.families}
        self._reasons = {
            d.request_id: d.reason for d in result.review.decisions if d.verdict == "accept"
        }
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
        self._environment = _Scores(result.environment)
        self._vectors = result.environment.vectors
        self._shared = _Scores(result.shared)
        self._additions = {key: _Scores(bank) for key, bank in result.additions.items()}

    @property
    def checkpoint(self) -> ArtifactInput:
        """Return the verified checkpoint for this snapshot."""
        return self._checkpoint

    @property
    def approved_families(self) -> tuple[EnvironmentFamily, ...]:
        """Return only final accepted families in the checkpoint's review order."""
        return self._approved

    def family_evidence(self, family_id: str, *, revision: str | None = None) -> FamilyEvidence:
        """Check the selected family before accessing any member's private records."""
        family = self._families.get(family_id)
        if family is None:
            raise ValueError("Unknown approved family. Select an ID from approved_families.")
        if revision is not None and family.revision != revision:
            raise ValueError("Family revision differs. Select the original analysis checkpoint.")
        errors = self._additions[family_id]
        return FamilyEvidence(
            checkpoint=self._checkpoint,
            family=family,
            requests=tuple(self._member(self._requests[rid], errors) for rid in family.members),
            environment_bank=self._environment.bank,
            shared_error_bank=self._shared.bank,
            family_error_bank=errors.bank,
        )

    def _member(self, request: PreparedRequest, errors: _Scores) -> RequestEvidence:
        """Resolve one accepted request without adding other turns as members."""
        key = request.request_id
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
            review_reason=self._reasons[key],
            environment=self._environment.member(request),
            environment_vector=self._vectors[key],
            shared_errors=self._shared.member(request),
            family_errors=errors.member(request),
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
        """Link source spans and scoring IDs even for repeated or unpaired tool attempts."""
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
