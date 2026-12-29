"""Plan and execute two bounded, independently resumable world model passes."""

from __future__ import annotations

import math
from dataclasses import dataclass

from pydantic import Field, ValidationError

from exp.build.base.costs import TokenForecast
from exp.build.ground.construction import Candidate, attach
from exp.build.ground.contracts import GroundBinding
from exp.build.ground.world.context import (
    digest,
    instructions,
    payload,
    render,
    revision_input,
)
from exp.build.ground.world.contracts import (
    Claim,
    Compilation,
    CompilerPin,
    Component,
    Placeholder,
    WorldModel,
)
from exp.build.ground.world.evidence import Evidence
from exp.build.ground.world.policy import POLICY
from exp.common.core.artifacts import (
    ArtifactId,
    ContractModel,
    Sha256,
    canonical_json_bytes,
    sha256_json,
)
from exp.common.models.client import RequestAdmissionRefused
from exp.common.project.records import ProjectRecords
from exp.common.project.request_budget import has_duplicate_recorded_json_keys
from exp.runtime.models.gateway import (
    GatewayCallError,
    GatewayCompletionLimit,
    GatewayInvalidCompletion,
    GatewayOutcomeUnknown,
    GatewayResponseRejected,
    GatewaySession,
)


class PassReceipt(ContractModel):
    """A successful draft or revision, including any format repair.

    Attributes:
        key: Digest of the exact compiler task and any preceding draft.
        operation: Ground operation that paid for this result.
        result: Validated private world model.
        charged_usd: Settled spend for this pass including repair.
    """

    key: Sha256
    operation: ArtifactId
    result: WorldModel = Field(repr=False)
    charged_usd: float = Field(ge=0, allow_inf_nan=False)


@dataclass(frozen=True)
class CompilerFailure:
    """A family whose compiler settled without producing a usable result.

    Attributes:
        charged_usd: Total cost of this family's passes charged to this operation.
    """

    charged_usd: float


class _Repair(ContractModel):
    """A paid draft or revision requiring repair or already exhausted.

    Attributes:
        key: Identity of this operation and draft or revision.
        feedback: Compiler-generated guidance, empty once the pass is exhausted.
        charged_usd: Settled cost of this pass including any failed repair.
        exhausted: No further attempt is allowed for this operation.
    """

    key: Sha256
    feedback: str
    charged_usd: float = Field(ge=0, allow_inf_nan=False)
    exhausted: bool = False


def _repair_key(operation: str, key: str) -> str:
    """Scope an incomplete pass to its own spend ledger."""
    return sha256_json(["repair", operation, key])


@dataclass(frozen=True)
class Job:
    """One pinned family compilation and any previously completed work.

    Attributes:
        key: Identity of the first pass.
        compiler: Authorized gateway pin.
        evidence: Bounded, training-only input.
        seed: Shared deterministic sampling seed.
        receipts: Verified draft followed by the verified revision when available.
        repair: Saved progress for the first incomplete pass, if any.
    """

    key: str
    compiler: CompilerPin
    evidence: Evidence
    seed: int
    receipts: tuple[PassReceipt, ...]
    repair: _Repair | None

    @property
    def exhausted(self) -> bool:
        """Return whether a settled failure has closed the family for this operation."""
        return self.repair is not None and self.repair.exhausted

    @property
    def remaining(self) -> int:
        """Count logical passes that still need authorization."""
        return 0 if self.exhausted else 2 - len(self.receipts)

    @property
    def completion_limit(self) -> int:
        """Use the same hard cap in preflight, execution and repair."""
        return POLICY.completion_limit(self.compiler.model)

    @property
    def target(self) -> int:
        """Scale the requested text for a deployment with a smaller completion window."""
        return min(POLICY.target_tokens, self.completion_limit * 4 // 5)

    @property
    def bound_usd(self) -> float:
        """Allow at most one format or citation repair per missing pass."""
        if not self.remaining:
            return 0.0
        calls = 2 * self.remaining - int(self.repair is not None)
        return calls * self.compiler.model.bound_usd(max_tokens=self.completion_limit)

    @property
    def expected_usd(self) -> float:
        """Estimate one successful generation per missing pass from actual evidence."""
        if not self.remaining:
            return 0.0
        forecast = TokenForecast()
        if not self.receipts:
            forecast.chat(
                instructions(revision=False, target=self.target),
                payload(self.evidence, None),
                self.target,
            )
            data = revision_input(self.evidence)
            forecast.input_tokens += self.target
        else:
            data = payload(self.evidence, self.receipts[0].result)
        forecast.chat(instructions(revision=True, target=self.target), data, self.target)
        return min(self.bound_usd, forecast.cost_usd(self.compiler.model))


def _revision_key(key: str, draft: WorldModel) -> str:
    """Never reuse a revision evaluated against a different proposal."""
    return sha256_json([key, "revision", sha256_json(draft)])


def _receipt(records: ProjectRecords, key: str, evidence: Evidence) -> PassReceipt | None:
    """Check a single pass, including a draft saved before a retryable refusal."""
    raw = records.read(key)
    if raw is None:
        return None
    if raw == b"pending":
        raise ValueError("Unresolved world compilation. Reconcile its charge before resuming.")
    receipt = PassReceipt.model_validate_json(raw)
    if receipt.key != key:
        raise ValueError("Compiler receipt differs. Restore the original project.")
    render(receipt.result, evidence)
    return receipt


def should_compile(binding: GroundBinding, candidate: Candidate) -> bool:
    """Identify candidates requiring a compiler result or explicit failure."""
    return bool(binding.compiler and candidate.world and candidate.world.operations)


def plan_compilation(
    records: ProjectRecords,
    binding: GroundBinding,
    candidate: Candidate,
    producer: str,
    operation: str,
) -> Job | None:
    """Check the complete cache prefix before credentials or client construction."""
    compiler = binding.compiler
    evidence = candidate.evidence
    if not should_compile(binding, candidate):
        return None
    if compiler is None or evidence is None:
        raise ValueError("Missing compiler input. Rebuild the family evidence.")
    key = sha256_json(
        [
            producer,
            binding.gateway_sha256,
            sha256_json(candidate.family),
            digest(evidence),
            sha256_json(compiler),
            binding.seed,
        ]
    )
    found = []
    repair = None
    for index in range(2):
        current = key if not index else _revision_key(key, found[0].result)
        progress_key = _repair_key(operation, current)
        saved = records.read(progress_key)
        repair = _Repair.model_validate_json(saved) if saved is not None else None
        if repair and repair.key != progress_key:
            raise ValueError("Compiler repair changed. Restore the original project.")
        receipt = _receipt(records, current, evidence if index else evidence.for_draft())
        if not receipt or (repair and repair.exhausted):
            break
        repair = None
        found.append(receipt)
    return Job(key, compiler, evidence, binding.seed, tuple(found), repair)


def _generate(
    job: Job,
    draft: WorldModel | None,
    session: GatewaySession,
    records: ProjectRecords,
    progress_key: str,
) -> tuple[WorldModel, float]:
    """Enforce bounded JSON and citation checks without resending rejected model text."""
    prior = job.repair if job.repair and job.repair.key == progress_key else None
    cost = prior.charged_usd if prior else 0.0
    feedback = prior.feedback if prior else ""
    for repair in (True,) if prior else (False, True):
        if repair and not prior:
            progress = _Repair(key=progress_key, feedback=feedback, charged_usd=cost)
            records.write(progress_key, canonical_json_bytes(progress), exclusive=True)
        try:
            raw = session.chat(
                job.compiler.alias,
                instructions(revision=draft is not None, repair=repair, target=job.target)
                + feedback,
                payload(job.evidence, draft),
                seed=job.seed,
                max_tokens=job.completion_limit,
                reasoning_effort=job.compiler.reasoning_effort,
            )
        except (GatewayCompletionLimit, GatewayResponseRejected) as exc:
            # A long reasoning-only exhaustion has no partial answer to correct.
            # Do not automatically spend the entire large allowance a second time.
            if repair or (
                isinstance(exc, GatewayCompletionLimit)
                and exc.reasoning_only
                and job.completion_limit >= POLICY.reasoning_tokens
            ):
                raise
            feedback = (
                "\nThe previous answer was truncated. Compress the wording and finish all fields."
                if isinstance(exc, GatewayCompletionLimit)
                else "\nUse plain descriptions of roles and permissions only. Leave all "
                "sensitive labels, values and assignments out of the result."
            )
            raw = None
        charge = session.last_charge_usd
        if charge is None:
            raise GatewayOutcomeUnknown("Missing compiler charge. Reconcile this operation.")
        cost += charge
        if raw is None:
            continue
        try:
            if has_duplicate_recorded_json_keys(raw):
                raise ValueError("Ambiguous compiler output.")
            result = WorldModel.model_validate_json(raw)
            render(result, job.evidence if draft else job.evidence.for_draft())
            return result, cost
        except ValueError as exc:
            # Never feed arbitrary provider text or rejected field names back into a prompt.
            feedback = "\nCheck the citations, confidence labels and maximum world length."
            if isinstance(exc, ValidationError):
                first = exc.errors(include_input=False, include_context=False, include_url=False)[0]
                field = first["loc"][0] if first["loc"] else None
                if field in WorldModel.model_fields:
                    feedback = f"\nCheck {field}. Use short sentences."
                    if "ops" in first["loc"]:
                        feedback += " Use only distinct positive catalog IDs, even for failures."
                    if field not in {"scope", "limits"}:
                        shape = {"components": Component, "initialization": Placeholder}.get(
                            field, Claim
                        )
                        keys = ", ".join(shape.model_fields)
                        feedback += f" Each {field} entry must contain exactly these keys: {keys}."
                elif not field:
                    feedback = "\nCite evidence in a core component and a transition."
            if repair:
                raise GatewayInvalidCompletion(
                    "Invalid world model after repair. Check the compiler's JSON support."
                ) from None
    raise AssertionError("Missing compiler result")


def _close_failed_pass(
    records: ProjectRecords, key: str, progress_key: str, charge: float | None
) -> float:
    """Save all discarded charges atomically with closing the dispatch claim."""
    if charge is None:
        raise GatewayOutcomeUnknown("Missing compiler charge. Reconcile this operation.")
    with records.transaction():
        saved = records.read(progress_key)
        if saved is not None:
            prior = _Repair.model_validate_json(saved)
            if prior.key != progress_key or prior.exhausted:
                raise ValueError("Compiler repair changed. Restore the original project.")
            charge += prior.charged_usd
        terminal = _Repair(key=progress_key, feedback="", charged_usd=charge, exhausted=True)
        records.write(progress_key, canonical_json_bytes(terminal))
        records.replace(key, expected=b"pending", replacement=None)
    return charge


def compile_family(
    candidate: Candidate,
    job: Job | None,
    records: ProjectRecords,
    operation: str,
    session: GatewaySession | None,
) -> tuple[Candidate, tuple[PassReceipt, ...]] | CompilerFailure:
    """Compile or reuse the private model, isolating only settled output failures."""
    if job is None:
        return attach(candidate, None), ()
    receipts = list(job.receipts)

    def failure(cost: float) -> CompilerFailure:
        """Count prior passes only if this operation bought them."""
        return CompilerFailure(
            cost + math.fsum(r.charged_usd for r in receipts if r.operation == operation)
        )

    if job.repair and job.repair.exhausted:
        return failure(job.repair.charged_usd)
    while len(receipts) < 2:
        if session is None:
            raise ValueError("Missing compiler authorization. Review a new ground preview.")
        draft = receipts[0].result if receipts else None
        key = _revision_key(job.key, draft) if draft else job.key
        # A rate-limited revision retries this family with the original preview.
        if saved := _receipt(records, key, job.evidence if draft else job.evidence.for_draft()):
            receipts.append(saved)
            continue
        records.write(key, b"pending", exclusive=True)
        progress_key = _repair_key(operation, key)
        try:
            result, cost = _generate(job, draft, session, records, progress_key)
        except GatewayOutcomeUnknown:
            raise
        except (GatewayCompletionLimit, GatewayInvalidCompletion, GatewayResponseRejected):
            return failure(_close_failed_pass(records, key, progress_key, session.last_charge_usd))
        except (GatewayCallError, RequestAdmissionRefused):
            records.replace(key, expected=b"pending", replacement=None)
            raise
        receipt = PassReceipt(key=key, operation=operation, result=result, charged_usd=cost)
        records.replace(key, expected=b"pending", replacement=canonical_json_bytes(receipt))
        receipts.append(receipt)
    record = Compilation(
        evidence_sha256=digest(job.evidence),
        draft_sha256=sha256_json(receipts[0].result),
        model=receipts[1].result,
    )
    return attach(candidate, record), tuple(receipts)
