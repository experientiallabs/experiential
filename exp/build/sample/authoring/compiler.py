"""Meter and resume a single bounded author decision per selected cutoff."""

from __future__ import annotations

from pydantic import ValidationError

from exp.build.sample.authoring.context import INSTRUCTIONS, REPAIR, Packet, author_schema
from exp.build.sample.authoring.contracts import REASONING_TOKENS, Authoring, Decision, Receipt
from exp.build.sample.authoring.validation import validate
from exp.common.core.artifacts import canonical_json_bytes, sha256_json
from exp.common.project.records import ProjectRecords
from exp.common.project.request_budget import has_duplicate_recorded_json_keys
from exp.runtime.models.gateway import (
    GatewayCompletionLimit,
    GatewayOutcomeUnknown,
    GatewayResponseRejected,
    GatewaySession,
)


def identity(packet: Packet, binding: str) -> str:
    """Bind receipts to the exact authorized prompt, recording, assets and model."""
    return sha256_json(
        [
            binding,
            INSTRUCTIONS,
            REPAIR,
            sha256_json(packet.candidate),
            packet.payload,
            {k: sha256_json(v) for k, v in packet.inventory.assets.items()},
            sha256_json(packet.exclusion) if packet.exclusion else None,
        ]
    )


def cached(records: ProjectRecords, key: str) -> Receipt | None:
    """Read a verified private receipt, failing closed on uncertain prior calls."""
    raw = records.read(key)
    if raw is None:
        return None
    if raw == b"pending":
        raise ValueError("Unresolved task authoring call. Reconcile the gateway charge first.")
    receipt = Receipt.model_validate_json(raw)
    if receipt.key != key:
        raise ValueError("Authoring cache key changed. Restore verified evidence.")
    return receipt


def generate(
    packet: Packet, config: Authoring, seed: int, session: GatewaySession
) -> tuple[Decision, int, float]:
    """Ask for structured evidence references and repair only an invalid response."""
    spent = 0.0
    feedback = ""
    for i in range(config.max_repairs + 1):
        cutoff = None
        try:
            raw = session.chat(
                config.model,
                INSTRUCTIONS + feedback,
                packet.payload,
                reasoning_effort=config.reasoning_effort,
                seed=seed,
                max_tokens=config.max_output_tokens,
                response_format=author_schema(packet.slots, packet.payload),
            )
        except GatewayCompletionLimit as exc:
            cutoff = exc
            raw = None
            feedback = (
                "\nThe previous response hit its completion limit. Keep reasoning focused. "
                "Group citations, shorten wording and finish every required JSON field."
            )
        except GatewayResponseRejected:
            raw = None
            feedback = (
                REPAIR + " Use only roles and evidence IDs. Omit sensitive labels, "
                "values and assignments."
            )
        charge = session.last_charge_usd
        if charge is None:
            raise GatewayOutcomeUnknown("Missing generation charge. Reconcile authoring spend.")
        spent += charge
        if raw is None:
            if cutoff and (
                i == config.max_repairs
                or (cutoff.reasoning_only and config.max_output_tokens >= REASONING_TOKENS)
            ):
                return (
                    Decision(rejection="completion_limit", reason=str(cutoff), task=None),
                    i + 1,
                    spent,
                )
            continue
        try:
            if has_duplicate_recorded_json_keys(raw):
                raise ValueError("Use unique JSON fields.")
            result = Decision.model_validate_json(raw)
            if result.rejection == "completion_limit":
                raise ValueError("Use a supported semantic rejection code.")
            validate(result, packet)
            return result, i + 1, spent
        except ValidationError as exc:
            fields = exc.errors(include_input=False, include_context=False, include_url=False)[0][
                "loc"
            ]
            known = {
                "bindings",
                "checks",
                "sources",
                "slot",
                "weight",
                "category",
                "task",
                "critical",
                "kind",
                "objective",
                "reason",
            }
            feedback = (
                REPAIR
                + " Verify required fields and types: "
                + ", ".join(str(k) for k in fields if k in known)
            )
        except ValueError:
            feedback = REPAIR + (
                " Use only cited pre-existing facts, cover all slots, bind referenced E IDs "
                "and give each substantive check positive points. No sensitive values."
            )
    return (
        Decision(
            rejection="invalid_response",
            reason="Invalid JSON, evidence or grading structure.",
            task=None,
        ),
        config.max_repairs + 1,
        spent,
    )


def compile_task(
    packet: Packet,
    config: Authoring,
    seed: int,
    session: GatewaySession | None,
    records: ProjectRecords,
    key: str,
    operation: str,
) -> Receipt:
    """Reuse completed decisions or atomically record this candidate's terminal outcome."""
    rid = packet.candidate.request_id
    if packet.exclusion:
        return Receipt(
            key=key,
            operation=operation,
            request_id=rid,
            decision=packet.exclusion,
            calls=0,
            charged_usd=0.0,
        )
    saved = cached(records, key)
    if saved:
        if saved.request_id != rid:
            raise ValueError("Unexpected cached candidate. Restore verified evidence.")
        validate(saved.decision, packet)
        return saved
    if session is None:
        raise ValueError("Missing generation authorization. Preview the selection again.")
    records.write(key, b"pending", exclusive=True)
    try:
        decision, calls, spent = generate(packet, config, seed, session)
    except GatewayOutcomeUnknown:
        raise
    except ValueError:
        records.replace(key, expected=b"pending", replacement=None)
        raise
    receipt = Receipt(
        key=key,
        operation=operation,
        request_id=rid,
        decision=decision,
        calls=calls,
        charged_usd=spent,
    )
    records.replace(key, expected=b"pending", replacement=canonical_json_bytes(receipt))
    return receipt
