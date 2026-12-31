"""Share one whole-request assessment across planning, paid execution and replay."""

from __future__ import annotations

from collections.abc import Callable

from exp.build.analyze.contracts import AnalysisBinding
from exp.build.analyze.errors.compression import plan_review
from exp.build.analyze.errors.context import Packet, Window
from exp.build.analyze.errors.contracts import (
    REQUEST_ROLE,
    TURN_ROLE,
    Abstention,
    ErrorEvidence,
    TurnDecision,
)
from exp.build.analyze.errors.encoding import decision, tag
from exp.build.analyze.errors.evidence import Trajectory
from exp.build.analyze.inventory import Corpus
from exp.build.prepare.evidence_records import PreparedRequest
from exp.common.core.artifacts import sha256_json

type Resolve = Callable[[str, Packet, dict[str, str], str | None], dict[str, float] | None]


class ActorChecks:
    """Judge a complete request, using action tags only to fit oversized observations."""

    def __init__(self, binding: AnalysisBinding) -> None:
        """Size both batches from their pinned prompts and model limits."""
        bank = binding.error_vocabulary
        if bank is None:
            raise ValueError("Select an error decision model to assess actor behavior.")
        self.bank = bank
        self.band = binding.policy.error_ambiguity
        first = binding.models[TURN_ROLE]
        last = binding.models[REQUEST_ROLE]
        self.turns = Window(first.model, first.alias, bank.turn_questions)
        self.requests = Window(last.model, last.alias, bank.questions)

    def assess(self, corpus: Corpus, request: PreparedRequest, resolve: Resolve) -> ErrorEvidence:
        """Plan the entire request before resolving any dependent decisions.

        Args:
            corpus: Verified evidence including each invocation's visible prefix.
            request: One logical user request with zero or more invocations.
            resolve: Price or score a batch. During a preview, unresolved tags give
                the dependent request a provisional key instead of a cache lookup.

        Returns:
            Request verdicts and the sparse set of compressed actions. Invalid or
            unrepresentable requests abstain before dispatch. Previews discard the
            return value and use only the batches visited by the resolver.
        """
        trace = Trajectory(corpus, request)
        actions = list(trace.turns())
        data = trace.request_data()
        missing = sum(t.action.result_span_id is None for t in actions)

        def abstain(reason: Abstention) -> ErrorEvidence:
            """Report why no complete request could be presented to the model."""
            return ErrorEvidence(
                turns=(), request=None, intact_results=0, unassessable=missing, abstention=reason
            )

        if data is None:
            return abstain("no_response")
        try:
            review = plan_review(data, actions, self.requests, self.turns)
        except (ValueError, RecursionError, OverflowError):
            return abstain("invalid_evidence")
        if review is None:
            return abstain("context_limit")

        tagged: dict[int, TurnDecision] = {}
        unresolved = []
        for index, action, packet in review.selected:
            scores = resolve(TURN_ROLE, packet, self.turns.questions, None)
            if scores is None:
                unresolved.append((index, packet.digest))
            else:
                result = tag(action, packet, self.bank, scores)
                tagged[index] = result
                action.step["tags"] = list(result.tags)

        final = review.request
        if tagged:
            # Actual scores replace the planning placeholders. Rebind the digest
            # and check the exact packet even when only some answers were cached.
            fitted = self.requests.intact(data, shortened=True)
            if fitted is None:
                raise ValueError("Tagged request exceeds its reserved window. Check model limits.")
            final = fitted
        pending = sha256_json([final.digest, unresolved]) if unresolved else None
        answers = resolve(REQUEST_ROLE, final, self.requests.questions, pending)
        if pending and answers is not None:
            raise ValueError("Resolve every selected action before judging the request.")
        return ErrorEvidence(
            turns=tuple(tagged[i] for i in sorted(tagged)),
            request=decision(final, self.bank, answers, self.band) if answers is not None else None,
            intact_results=len(actions) - missing - len(review.selected),
            unassessable=missing,
            abstention=None,
        )
