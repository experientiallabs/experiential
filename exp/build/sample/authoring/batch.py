"""Bind candidate inputs to a priced generation plan and reproduce frozen outputs offline."""

from __future__ import annotations

from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

from exp.build.base.parallel import ordered_map
from exp.build.ground.contracts import Grounding
from exp.build.sample.authoring.assets import assemble, attempt_budget, authoring_rounds
from exp.build.sample.authoring.compiler import (
    cached,
    compile_task,
    identity,
    repair_key,
    verify_receipt,
)
from exp.build.sample.authoring.context import Packet, RubricPacket, packet, rubric_packet
from exp.build.sample.authoring.contracts import Authoring, AuthorPin, Decision, Receipt
from exp.build.sample.authoring.evidence import recordings
from exp.build.sample.contracts import (
    AuthoredSuite,
    Candidate,
    SampleInput,
    SamplePreview,
    Selection,
)
from exp.build.sample.engine import BoundScenario, bind_scenarios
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
    if not inputs.needs_authoring or config is None:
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
        pin: Effective author deployment and prices, absent for local builds.
        config: Deployment-bounded settings shared by pricing and execution.
        cases: Validated caller inputs bound before authoring starts.
        packets: Authorized private inputs, including deterministic exclusions.
        keys: Per-request content identities independent of selection size.
    """

    pin: AuthorPin | None
    config: Authoring | None
    cases: tuple[BoundScenario, ...]
    packets: tuple[Packet | RubricPacket, ...]
    keys: tuple[str, ...]


def prepare(
    ground: Grounding,
    selection: Selection,
    pin: AuthorPin | None,
    producer: str,
    replacements: tuple[Candidate, ...] = (),
) -> Batch:
    """Reconstruct the prompt and all authorized evidence before any paid work."""
    inputs = selection.settings
    candidates = selection.candidates + replacements
    cases = bind_scenarios(ground, inputs, candidates)
    if inputs.needs_authoring != bool(pin):
        raise ValueError("Inconsistent authoring pin. Rebuild the sample.")
    if pin is None:
        return Batch(None, None, cases, (), ())
    assert inputs.authoring
    config = inputs.authoring.bounded(pin.model)
    packets: list[Packet | RubricPacket] = [
        rubric_packet(c, ground.environment(c.environment).simulator.system_prompt, config)
        for c in cases
        if not (c.case.rubric or inputs.rubric)
    ]
    if candidates:
        outcomes = {o.environment.ref: o for o in ground.outcomes if o.environment}
        data = recordings(ground, selection, replacements)
        recorded = tuple(packet(c, data, outcomes[c.environment], config) for c in candidates)
        if any(item.exclusion for item in recorded):
            _check_capacity(recorded, selection)
        packets.extend(recorded)
    binding = sha256_json(
        [
            producer,
            ground.checkpoint.sha256,
            sha256_json(pin),
            sha256_json(config),
            selection.settings.seed,
        ]
    )
    return Batch(pin, config, cases, tuple(packets), tuple(identity(p, binding) for p in packets))


def _check_capacity(recorded: tuple[Packet, ...], selection: Selection) -> None:
    """Reject an impossible batch before charging for any supplied or recorded work.

    Even if every fitting recording succeeds, local exclusions still consume attempts.
    Draw replacements with the same family limits and ordering as execution.
    """
    inputs = selection.settings
    accepted: Counter[str] = Counter()
    remaining = attempt_budget(inputs.max_attempts, selection.report.rejected)
    for wave in authoring_rounds(recorded, inputs.limit, accepted, remaining=remaining):
        for i in wave:
            if not recorded[i].exclusion:
                accepted[recorded[i].candidate.environment.family_id] += 1
    if accepted.total() < (inputs.required_count or 1):
        raise ValueError(
            f"Only {accepted.total()} recorded tasks fit the author context and attempt limits. "
            "Increase the input or attempt limit, or select different recordings."
        )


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
    if not config or not batch.pin:
        return preview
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
    multiple = (
        len({p.candidate.environment.family_id for p in batch.packets if isinstance(p, Packet)}) > 1
    )
    upper_calls = None
    for wave in authoring_rounds(batch.packets, inputs.limit, accepted):
        recorded = isinstance(batch.packets[wave[0]], Packet)
        if recorded and remaining == 0:
            break
        if recorded and remaining is not None:
            wave = wave[:remaining]
            remaining -= len(wave)
        prior = calls
        for i in wave:
            item = batch.packets[i]
            if isinstance(item, Packet) and item.exclusion:
                continue
            receipt = cached(records, batch.keys[i])
            if receipt is None:
                repairing = records.read(repair_key(preview.output_id, batch.keys[i])) is not None
                if repairing and not spend:
                    raise ValueError("Missing repair ledger. Restore the original project.")
                calls += 1 + config.max_repairs - int(repairing)
            elif receipt.operation == preview.output_id and receipt.calls and not spend:
                raise ValueError("Missing authoring ledger. Restore the original project.")
            else:
                verify_receipt(receipt, item, batch.keys[i], config.max_repairs)
                if (
                    isinstance(item, Packet)
                    and isinstance(receipt.decision, Decision)
                    and receipt.decision.task
                ):
                    accepted[item.candidate.environment.family_id] += 1
        # After an unknown outcome, a full family can drop out and a paid
        # replacement in another family can move ahead of a free exclusion.
        # Bound that uncertain suffix without charging for earlier exclusions.
        if recorded and multiple and inputs.limit and remaining and calls > prior:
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
    if config is None or batch.pin is None:
        return assemble(selection, None, (), (), (), preview.output_id, 0, batch.cases)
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
                item = batch.packets[i]
                if isinstance(item, RubricPacket):
                    verify_receipt(receipt, item, batch.keys[i], config.max_repairs)
                elif isinstance(receipt.decision, Decision) and receipt.decision.task:
                    accepted[item.candidate.environment.family_id] += 1
                receipts.append(receipt)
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
        selection,
        batch.pin,
        batch.packets,
        batch.keys,
        tuple(receipts),
        operation,
        spent,
        batch.cases,
    )
    recorded = result.report.accepted - result.report.supplied
    if selection.settings.include_recorded and recorded < (selection.settings.required_count or 1):
        raise ValueError(
            f"Only {recorded} authored tasks from recordings. Excluded: {result.report.rejected}. "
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
        batch.cases,
    )
    required = (
        (selection.settings.required_count or 1) if selection.settings.include_recorded else 0
    )
    if len(authored.tasks) < len(batch.cases) + required or expected != authored:
        raise ValueError("Authored tasks differ from bound evidence. Restore the verified suite.")
