"""Meter and resume a single bounded author decision per selected cutoff."""

from __future__ import annotations

from pydantic import Field, ValidationError

from exp.build.sample.authoring.context import (
    INSTRUCTIONS,
    REPAIR,
    RUBRIC_INSTRUCTIONS,
    Packet,
    RubricPacket,
    author_schema,
    rubric_schema,
)
from exp.build.sample.authoring.contracts import (
    REASONING_TOKENS,
    Authoring,
    Decision,
    Receipt,
    RubricDraft,
)
from exp.build.sample.authoring.validation import validate, validate_rubric
from exp.common.core.artifacts import ContractModel, canonical_json_bytes, sha256_json
from exp.common.project.records import ProjectRecords
from exp.common.project.request_budget import has_duplicate_recorded_json_keys
from exp.runtime.models.gateway import (
    GatewayCompletionLimit,
    GatewayInvalidCompletion,
    GatewayOutcomeUnknown,
    GatewayResponseRejected,
    GatewaySession,
)


def identity(packet: Packet | RubricPacket, binding: str) -> str:
    """Bind receipts to the exact authorized prompt, recording, assets and model."""
    if isinstance(packet, RubricPacket):
        return sha256_json(
            [binding, RUBRIC_INSTRUCTIONS, REPAIR, packet.scenario_id, packet.payload]
        )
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


class Repair(ContractModel):
    """A metered initial reply that needs its single authorized repair.

    Attributes:
        feedback: Content-free validation advice for the repair prompt.
        charged_usd: Observed cost of the consumed completion in this operation.
    """

    feedback: str = Field(min_length=1)
    charged_usd: float = Field(ge=0, allow_inf_nan=False)


def repair_key(operation: str, key: str) -> str:
    """Scope consumed attempts to the exact candidate and operation ledger."""
    return sha256_json(["repair", operation, key])


def generate(
    packet: Packet | RubricPacket,
    config: Authoring,
    seed: int,
    session: GatewaySession,
    records: ProjectRecords,
    progress_key: str,
) -> tuple[Decision | RubricDraft, int, float]:
    """Ask for structured evidence references and repair only an invalid response."""
    if isinstance(packet, RubricPacket):
        prompt, schema = RUBRIC_INSTRUCTIONS, rubric_schema()
    else:
        prompt, schema = INSTRUCTIONS, author_schema(packet.slots, packet.payload)
    saved = records.read(progress_key)
    prior = Repair.model_validate_json(saved) if saved is not None else None
    spent = prior.charged_usd if prior else 0.0
    feedback = prior.feedback if prior else ""
    for i in range(int(prior is not None), config.max_repairs + 1):
        if i and not prior:
            # A known refusal may restart this worker. It must resume the same prompt
            # without regaining the initial generation or losing its charge.
            repair = Repair(feedback=feedback, charged_usd=spent)
            records.write(progress_key, canonical_json_bytes(repair), exclusive=True)
        cutoff = None
        try:
            raw = session.chat(
                config.model,
                prompt + feedback,
                packet.payload,
                reasoning_effort=config.reasoning_effort,
                seed=seed,
                max_tokens=config.max_output_tokens,
                response_format=schema,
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
        except GatewayInvalidCompletion:
            raw = None
            feedback = REPAIR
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
            if isinstance(packet, RubricPacket):
                rubric = RubricDraft.model_validate_json(raw)
                validate_rubric(rubric)
                return rubric, i + 1, spent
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
                " Cite U, T or C only. Include a positive outcome check and no sensitive values."
                if isinstance(packet, RubricPacket)
                else " Use only cited pre-existing facts, cover all slots, bind referenced E IDs "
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


def verify_receipt(receipt: Receipt, packet: Packet | RubricPacket, key: str, repairs: int) -> None:
    """Verify the exact source, generation role and allowance on resume and readback."""
    if receipt.key != key or receipt.calls > 1 + repairs:
        raise ValueError("Task lineage or admission order changed. Restore the verified tasks.")
    if isinstance(packet, RubricPacket):
        if (
            receipt.scenario_id != packet.scenario_id
            or receipt.request_id is not None
            or not receipt.calls
            or not isinstance(receipt.decision, RubricDraft)
        ):
            raise ValueError(
                f"Missing valid checks for scenario {packet.scenario_id}. Supply its rubric."
            )
        validate_rubric(receipt.decision)
    else:
        if (
            receipt.request_id != packet.candidate.request_id
            or receipt.scenario_id is not None
            or bool(receipt.calls) != (packet.exclusion is None)
            or not isinstance(receipt.decision, Decision)
        ):
            raise ValueError("Unexpected candidate or authoring role. Restore verified evidence.")
        validate(receipt.decision, packet)


def compile_task(
    packet: Packet | RubricPacket,
    config: Authoring,
    seed: int,
    session: GatewaySession | None,
    records: ProjectRecords,
    key: str,
    operation: str,
) -> Receipt:
    """Reuse completed decisions or atomically record this candidate's terminal outcome."""
    rid = packet.candidate.request_id if isinstance(packet, Packet) else None
    sid = packet.scenario_id if isinstance(packet, RubricPacket) else None
    if isinstance(packet, Packet) and packet.exclusion:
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
        verify_receipt(saved, packet, key, config.max_repairs)
        return saved
    if session is None:
        raise ValueError("Missing generation authorization. Preview the selection again.")
    records.write(key, b"pending", exclusive=True)
    try:
        decision, calls, spent = generate(
            packet, config, seed, session, records, repair_key(operation, key)
        )
    except GatewayOutcomeUnknown:
        raise
    except ValueError:
        records.replace(key, expected=b"pending", replacement=None)
        raise
    receipt = Receipt(
        key=key,
        operation=operation,
        request_id=rid,
        scenario_id=sid,
        decision=decision,
        calls=calls,
        charged_usd=spent,
    )
    records.replace(key, expected=b"pending", replacement=canonical_json_bytes(receipt))
    return receipt
