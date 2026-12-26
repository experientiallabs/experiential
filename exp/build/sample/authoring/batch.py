"""Bind candidate inputs to a priced generation plan and reproduce frozen outputs offline."""

from __future__ import annotations

from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

from exp.build.base.parallel import ordered_map
from exp.build.ground.contracts import Grounding
from exp.build.sample.authoring.assets import assemble, attempt_budget, authoring_rounds
from exp.build.sample.authoring.compiler import cached, compile_task, identity, repair_key
from exp.build.sample.authoring.context import Packet, packet
from exp.build.sample.authoring.contracts import Authoring, AuthorPin, Receipt
from exp.build.sample.authoring.evidence import recordings
from exp.build.sample.contracts import (
    AuthoredSuite,
    Candidate,
    SampleInput,
    SamplePreview,
    Selection,
)
from exp.common.core.artifacts import sha256_json
from exp.common.project import ProjectStore
from exp.common.project.records import ProjectRecords
from exp.runtime.models.gateway import (
    GatewaySession,
    GatewaySettings,
    ModelKind,
    read_gateway_spend,
)
from exp.runtime.models.gateway_local import local_gateway_settings
from exp.runtime.transport.contracts import JsonHttpTransport


def resolve_gateway(
    store: ProjectStore, inputs: SampleInput
) -> tuple[GatewaySettings, AuthorPin | None]:
    """Resolve deployment limits and prices without credentials or a network client."""
    config = inputs.authoring
    gateway = inputs.gateway
    if config is None:
        return gateway, None
    if config.reasoning_effort == "high" and "timeout_seconds" not in gateway.model_fields_set:
        gateway = gateway.model_copy(update={"timeout_seconds": 1800.0})
    if not gateway.models:
        models: dict[str, ModelKind] = {config.model: "chat"}
        gateway = local_gateway_settings(store.paths.root, gateway, models)
    model = gateway.require(config.model, "chat")
    model.bound_usd(max_tokens=config.bounded(model).max_output_tokens)
    return gateway, AuthorPin(model=model, gateway_sha256=gateway.fingerprint)


@dataclass(frozen=True)
class Batch:
    """An exact ordered sequence of attempts and optional replacements.

    Attributes:
        pin: Effective author deployment and prices.
        config: Deployment-bounded settings shared by pricing and execution.
        packets: Authorized private inputs, including deterministic exclusions.
        keys: Per-request content identities independent of selection size.
    """

    pin: AuthorPin
    config: Authoring
    packets: tuple[Packet, ...]
    keys: tuple[str, ...]


def prepare(
    ground: Grounding,
    selection: Selection,
    pin: AuthorPin,
    producer: str,
    replacements: tuple[Candidate, ...] = (),
) -> Batch:
    """Reconstruct the prompt and all authorized evidence before any paid work."""
    config = selection.settings.authoring
    assert config
    config = config.bounded(pin.model)
    outcomes = {o.environment.ref: o for o in ground.outcomes if o.environment}
    data = recordings(ground, selection, replacements)
    packets = tuple(
        packet(c, data, outcomes[c.environment], config)
        for c in selection.candidates + replacements
    )
    binding = sha256_json(
        [
            producer,
            ground.checkpoint.sha256,
            sha256_json(pin),
            sha256_json(config),
            selection.settings.seed,
        ]
    )
    return Batch(pin, config, packets, tuple(identity(p, binding) for p in packets))


def _records(store: ProjectStore) -> ProjectRecords:
    """Keep cached model decisions outside transferable build dependencies."""
    return ProjectRecords(store.paths.root, store.paths.project_id, "sample-author")


def _ledger(store: ProjectStore, key: str) -> Path:
    """Isolate operation spend independently of project warning thresholds."""
    return store.paths.runtime_directory / "build-sample" / key / "spend.db"


def estimate(
    store: ProjectStore, inputs: SampleInput, batch: Batch, preview: SamplePreview
) -> SamplePreview:
    """Bound all remaining author and repair calls before asking for consent."""
    config = batch.config
    records = _records(store)
    spend = read_gateway_spend(_ledger(store, preview.output_id))
    if spend and (
        spend.unknown_usd
        or spend.in_flight_usd
        or spend.unpriced_attempts
        or spend.overrun_attempts
    ):
        raise ValueError("Unsettled authoring charges. Reconcile the ledger before resuming.")
    accounted = spend.accounted_usd if spend else 0.0
    calls = 0
    accepted: Counter[str] = Counter()
    remaining = attempt_budget(inputs.max_attempts, preview.report.rejected)
    multiple = len({p.candidate.environment.family_id for p in batch.packets}) > 1
    upper_calls = None
    for wave in authoring_rounds(batch.packets, inputs.limit, accepted):
        if remaining == 0:
            break
        if remaining is not None:
            wave = wave[:remaining]
            remaining -= len(wave)
        prior = calls
        for i in wave:
            item = batch.packets[i]
            if item.exclusion:
                continue
            receipt = cached(records, batch.keys[i])
            if receipt is None:
                repairing = records.read(repair_key(preview.output_id, batch.keys[i])) is not None
                if repairing and not spend:
                    raise ValueError("Missing repair ledger. Restore the original project.")
                calls += 1 + config.max_repairs - int(repairing)
            elif receipt.operation == preview.output_id and receipt.calls and not spend:
                raise ValueError("Missing authoring ledger. Restore the original project.")
            elif receipt.decision.task:
                accepted[item.candidate.environment.family_id] += 1
        # After an unknown outcome, a full family can drop out and a paid
        # replacement in another family can move ahead of a free exclusion.
        # Bound that uncertain suffix without charging for earlier exclusions.
        if multiple and inputs.limit and remaining and calls > prior:
            upper_calls = calls + remaining * (1 + config.max_repairs)
            remaining = None
    if upper_calls is not None:
        calls = min(calls, upper_calls)
    upper = calls * batch.pin.model.bound_usd(max_tokens=config.max_output_tokens)
    cap = inputs.max_usd
    if cap is None:
        cap = spend.ceiling_usd if spend else upper
    ceiling = min(cap, accounted + upper)
    if ceiling < accounted or (calls and ceiling <= accounted):
        raise ValueError("Insufficient authoring budget. Raise --max-usd to resume.")
    return preview.model_copy(
        update={
            "calls": calls,
            "estimated_cost_usd": ceiling - accounted,
            "accounted_usd": accounted,
            "ceiling_usd": ceiling,
        }
    )


def run(
    store: ProjectStore,
    selection: Selection,
    batch: Batch,
    gateway: GatewaySettings,
    preview: SamplePreview,
    transport: JsonHttpTransport | None,
) -> AuthoredSuite:
    """Admit only the requested slots per family, replacing rejected candidates within budget."""
    config = batch.config
    if gateway.fingerprint != batch.pin.gateway_sha256:
        raise ValueError("Author deployment changed. Preview the selection again.")
    operation = preview.output_id
    records = _records(store)
    receipts: list[Receipt] = []
    accepted: Counter[str] = Counter()
    spent = preview.accounted_usd
    with (
        GatewaySession(
            gateway,
            ledger=_ledger(store, operation),
            max_usd=preview.ceiling_usd,
            artifacts=store.artifacts,
            transport=transport,
        )
        if preview.calls
        else nullcontext(None) as session
    ):

        def one(i: int) -> Receipt:
            """Validate one generation against its own inventory only."""
            return compile_task(
                batch.packets[i],
                config,
                selection.settings.seed,
                session,
                records,
                batch.keys[i],
                operation,
            )

        for wave in authoring_rounds(
            batch.packets,
            selection.settings.limit,
            accepted,
            remaining=attempt_budget(selection.settings.max_attempts, selection.report.rejected),
        ):
            for i, receipt in zip(wave, ordered_map(wave, one, max_workers=4), strict=True):
                receipts.append(receipt)
                if receipt.decision.task:
                    accepted[batch.packets[i].candidate.environment.family_id] += 1
        if session:
            summary = session.summary()
            if (
                summary.unknown_usd
                or summary.in_flight_usd
                or summary.unpriced_attempts
                or summary.overrun_attempts
                or summary.accounted_usd > preview.ceiling_usd
            ):
                raise ValueError("Unsettled authoring charges. Reconcile before publishing.")
            spent = summary.settled_usd
    result = assemble(
        selection, batch.pin, batch.packets, batch.keys, tuple(receipts), operation, spent
    )
    if result.report.accepted < (selection.settings.required_count or 1):
        raise ValueError(
            f"Only {result.report.accepted} authored tasks. Exclusions: {result.report.rejected}. "
            "Inspect source coverage or increase max_attempts."
        )
    return result


def verify(
    ground: Grounding,
    selection: Selection,
    authored: AuthoredSuite,
    producer: str,
    operation: str,
    replacements: tuple[Candidate, ...],
) -> None:
    """Rebuild private state, references, scoring and episode bounds without a model."""
    batch = prepare(ground, selection, authored.pin, producer, replacements)
    expected = assemble(
        selection,
        batch.pin,
        batch.packets,
        batch.keys,
        authored.receipts,
        operation,
        authored.report.spent_usd,
    )
    if len(authored.tasks) < (selection.settings.required_count or 1) or expected != authored:
        raise ValueError("Authored tasks differ from bound evidence. Restore the verified suite.")
