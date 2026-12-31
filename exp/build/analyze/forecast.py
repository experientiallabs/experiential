"""Preflight uncached tool embeddings, state decisions and dependent actor checks."""

from __future__ import annotations

import json
import math
from collections import defaultdict

from exp.build.analyze.calls import TOOL_ROLE, BoundModels
from exp.build.analyze.contracts import STATE_ROLE, AnalysisBinding, RoleEstimate
from exp.build.analyze.errors.context import Packet
from exp.build.analyze.errors.pipeline import ActorChecks
from exp.build.analyze.inventory import Corpus, tool_text
from exp.build.analyze.state.evidence import packets
from exp.build.analyze.state.pipeline import assess
from exp.common.core.artifacts import JsonObject, canonical_json_bytes
from exp.runtime.gateway.decisions_contracts import DecisionQuestion, DecisionRequest, NoulQuestion
from exp.runtime.gateway.reservation_tokenizer import count_reservation_tokens
from exp.runtime.models.providers.openai_compatible import openai_embedding_request


def estimate(
    binding: AnalysisBinding,
    corpus: Corpus,
    models: BoundModels,
) -> tuple[RoleEstimate, ...]:
    """Price distinct uncached inputs without dispatch or receipts.

    Request evidence depends on turn scores. Until all scores are available,
    reserve for a full context and estimate with the complete set of tags.
    A cached turn supplies its actual tags, allowing exact request cache hits.
    Unknown state routes reserve all still reachable questions on the same packet.
    """
    costs: dict[str, list[tuple[float, float]]] = defaultdict(list)
    seen: set[tuple[str, str]] = set()
    for definition in corpus.available().values():
        tool = binding.models[TOOL_ROLE]
        text = tool_text(definition)
        tokens = count_reservation_tokens(text)
        if tokens > tool.model.context_tokens:
            raise ValueError(
                "Tool definition exceeds embedding capacity. Choose a larger embedding model."
            )
        if models.has_tool_embedding(text):
            continue
        body = openai_embedding_request(tool.alias, (text,))
        encoded = len(json.dumps(body, ensure_ascii=False, allow_nan=False).encode())
        costs[TOOL_ROLE].append(
            (
                tokens * tool.model.input_usd_per_million / 1e6,
                tool.model.bound_usd(input_bytes=encoded),
            )
        )

    def price(
        role: str, packet: Packet, questions: dict[str, str], pending: str | None
    ) -> dict[str, float] | None:
        """Return existing scores or reserve once for a distinct input or dependency set."""
        key = (role, pending or packet.digest)
        if key in seen:
            return None
        if pending is None:
            scores = models.cached_decision(role, packet.digest, questions)
            if scores is not None:
                return scores
        seen.add(key)
        pin = binding.models[role]
        bank: dict[str, DecisionQuestion] = {
            name: NoulQuestion(instructions=text) for name, text in questions.items()
        }
        body = DecisionRequest(state=packet.data, questions=bank).provider_body(pin.alias)
        tokens = count_reservation_tokens(canonical_json_bytes(body).decode())
        if tokens > pin.model.context_tokens:
            raise ValueError(f"{role} evidence exceeds capacity. Select a larger decision model.")
        size = (
            None
            if pending and role != STATE_ROLE
            else len(json.dumps(body, ensure_ascii=False, allow_nan=False).encode())
        )
        costs[role].append(
            (
                tokens * pin.model.input_usd_per_million / 1e6,
                pin.model.bound_usd(len(bank), input_bytes=size),
            )
        )
        return None

    if vocab := binding.state_vocabulary:

        def price_state(
            key: str, data: JsonObject, questions: dict[str, str], pending: bool
        ) -> dict[str, float] | None:
            """An unobserved route can activate any subset of the provisional questions."""
            return price(STATE_ROLE, Packet(data, key, False), questions, key if pending else None)

        for key, data in packets(corpus, vocab)[1].items():
            assess(vocab, binding.policy, key, data, price_state)
    if binding.error_vocabulary:
        actor = ActorChecks(binding)
        for request in corpus.requests.values():
            actor.assess(corpus, request, price)
    return tuple(
        RoleEstimate(
            role=role,
            alias=binding.models[role].alias,
            calls=len(rows),
            max_usd=math.fsum(bound for _, bound in rows),
            expected_calls=len(rows),
            expected_usd=math.fsum(value for value, _ in rows),
        )
        for role, rows in costs.items()
    )
