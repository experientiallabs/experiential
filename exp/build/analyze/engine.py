"""Group tool and state inventories and investigate actor mistakes independently."""

from __future__ import annotations

from typing import Protocol

from exp.build.analyze.calls import TOOL_ROLE
from exp.build.analyze.clustering import group_requests, vocabulary
from exp.build.analyze.contracts import (
    STATE_ROLE,
    AnalysisBinding,
    AnalysisResult,
    StateDecision,
)
from exp.build.analyze.errors.context import Packet
from exp.build.analyze.errors.contracts import ErrorEvidence
from exp.build.analyze.errors.pipeline import ActorChecks
from exp.build.analyze.incidents import family_statistics, local_checks
from exp.build.analyze.inventory import Corpus, tool_text
from exp.build.analyze.state.evidence import packets
from exp.build.analyze.state.pipeline import assess
from exp.build.base.parallel import ordered_map
from exp.build.prepare.evidence_records import PreparedRequest
from exp.common.core.artifacts import JsonObject
from exp.common.models import Embedding
from exp.runtime.gateway.reservation_tokenizer import count_reservation_tokens

_DECISION_WORKERS = 3


class AnalysisModels(Protocol):
    """Bound model operations or exact recorded evidence for offline verification."""

    def embed(self, text: str) -> Embedding:
        """Resolve an authorized embedding for a single tool declaration."""
        ...

    def decide(
        self, role: str, digest: str, data: JsonObject, questions: dict[str, str]
    ) -> dict[str, float]:
        """Return a complete probability vector for this exact packet and question bank."""
        ...


def _embed(texts: dict[str, str], models: AnalysisModels, context: int) -> dict[str, Embedding]:
    """Dispatch only distinct texts with bounded concurrency in canonical key order."""
    ordered = sorted(texts)

    def one(key: str) -> Embedding:
        """Reject oversize texts before dispatch."""
        text = texts[key]
        if count_reservation_tokens(text) > context:
            raise ValueError("Embedding input exceeds capacity. Select a larger embedding model.")
        return models.embed(text)

    return dict(zip(ordered, ordered_map(ordered, one, max_workers=8), strict=True))


def analyze(corpus: Corpus, binding: AnalysisBinding, models: AnalysisModels) -> AnalysisResult:
    """Resolve tool and optional state features before deriving independent error records."""
    policy = binding.policy
    definitions = corpus.available()
    embeddings = {}
    if definitions:
        context = binding.models[TOOL_ROLE].model.context_tokens
        embeddings = _embed({k: tool_text(t) for k, t in definitions.items()}, models, context)
    states = {}
    bank = binding.state_vocabulary
    if bank:
        refs, unique = packets(corpus, bank)
        keys = sorted(unique)

        def resolve(
            key: str, data: JsonObject, questions: dict[str, str], pending: bool
        ) -> dict[str, float]:
            """Dispatch only the active questions after all parent answers are known."""
            if pending:
                raise ValueError("Missing parent scores. Resume the original state analysis.")
            return models.decide(STATE_ROLE, key, data, questions)

        def score(key: str) -> StateDecision:
            """Resolve all reachable levels for one distinct request packet."""
            result = assess(bank, policy, key, unique[key], resolve)
            if result is None:
                raise ValueError("Incomplete state scores. Resume the original analysis.")
            return result

        scores = ordered_map(keys, score, max_workers=_DECISION_WORKERS)
        decisions = dict(zip(keys, scores, strict=True))
        states = {rid: decisions[key] for rid, key in refs.items()}
    checks = {}
    if binding.error_vocabulary:
        actor = ActorChecks(binding)

        def score_packet(
            role: str, packet: Packet, questions: dict[str, str], pending: str | None
        ) -> dict[str, float]:
            """Dispatch only fully materialized evidence for both levels."""
            if pending is not None:
                raise ValueError("Unresolved turn evidence. Resume the original analysis.")
            return models.decide(role, packet.digest, packet.data, questions)

        def inspect(request: PreparedRequest) -> ErrorEvidence:
            """Retain one request's transient context per worker."""
            return actor.assess(corpus, request, score_packet)

        checks = dict(
            zip(
                corpus.requests,
                ordered_map(corpus.requests.values(), inspect, max_workers=_DECISION_WORKERS),
                strict=True,
            )
        )
    return assemble(corpus, binding, embeddings, states, checks)


def assemble(
    corpus: Corpus,
    binding: AnalysisBinding,
    embeddings: dict[str, Embedding],
    states: dict[str, StateDecision],
    checks: dict[str, ErrorEvidence],
) -> AnalysisResult:
    """Group resolved features and recompute errors relative to the resulting memberships."""
    policy = binding.policy
    bank = binding.state_vocabulary
    definitions = corpus.available()
    capabilities = vocabulary(definitions, embeddings, policy)
    rows, families = group_requests(corpus, capabilities, policy, states=states, bank=bank)
    if policy.errors != "off":
        indexed = {}
        for row in rows:
            signals, local = local_checks(corpus, corpus.requests[row.request_id])
            indexed[row.request_id] = row.model_copy(
                update={
                    "signals": signals,
                    "incidents": local,
                    "assessment": "local",
                    "error_checks": checks.get(row.request_id),
                }
            )
        families = tuple(family_statistics(corpus, f, indexed) for f in families)
        rows = tuple(indexed.values())
    return AnalysisResult(
        definitions=definitions,
        embeddings=embeddings,
        capabilities=capabilities,
        requests=rows,
        families=families,
    )
