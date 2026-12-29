"""Plan and compare already-verified Harbor trials without a second judgment."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

from pydantic import Field

from exp.common.core.artifacts import (
    ArtifactId,
    ContractModel,
    Sha256,
    canonical_json_bytes,
    canonical_jsonl_bytes,
    sha256_bytes,
    sha256_json,
)
from exp.eval.evidence import MAX_RECORDS, Identifier, Money, RecordedRollout, decode_json
from exp.eval.storage import publish, verified_bytes, workspace
from exp.runtime.harbor.contracts import Trial, TrialExecutor
from exp.runtime.harbor.runner import HARNESS_REVISION, HarborExecutor
from exp.runtime.harbor.tasks import Dataset, TaskIdentity, TaskSnapshot, load_dataset
from exp.runtime.models.budget import RequestBudget
from exp.runtime.models.gateway import GatewaySession, GatewaySettings
from exp.runtime.transport.contracts import JsonHttpTransport


class HarborPlan(ContractModel):
    """Frozen, credential-free quote for an ordered comparison.

    Attributes:
        source: Local dataset location to revalidate before execution.
        dataset_sha256: Digest of verified membership and package bytes.
        tasks: Selected task versions in execution order.
        models: Candidate aliases, or nop and oracle for external baselines.
        repeats: Independent repetitions for each combination.
        concurrency: Maximum concurrent trials.
        max_turns: Upper bound for each actor.
        timeout_seconds: Sandbox wall time allowance per trial.
        harness_revision: Runner implementation and settings identity.
        gateway: Alias revision pins and price ceilings, never raw keys.
        trials: All independently addressable dispatches.
        estimated_cost_usd: Upper bound for all new model work, unknown without pins.
        identity: Stable plan digest independent of input location.
    """

    source: Path
    dataset_sha256: Sha256
    tasks: tuple[TaskIdentity, ...]
    models: tuple[ArtifactId, ...]
    repeats: int
    concurrency: int
    max_turns: int
    timeout_seconds: int
    harness_revision: Identifier
    gateway: GatewaySettings | None
    trials: tuple[Trial, ...] = Field(repr=False)
    estimated_cost_usd: Money | None
    identity: Sha256


class CandidateSummary(ContractModel):
    """Comparative reward on shared scored task and repeat pairs.

    Attributes:
        model: Candidate alias.
        attempted: Number of recorded attempts.
        scored: Number of attempts with a reward, including zero.
        errors: Number of infrastructure or execution failures.
        unscored: Number missing a verifier decision.
        compared: Count scored by all candidates.
        mean_reward: Average scalar credit over the common cohort.
        pass_rate: Fraction passing over the same cohort.
        cost_usd: Whole trial cost when measured for every attempt.
    """

    model: ArtifactId
    attempted: int
    scored: int
    errors: int
    unscored: int
    compared: int
    mean_reward: float | None
    pass_rate: float | None
    cost_usd: Money | None


class HarborReport(ContractModel):
    """Content-free summary of an immutable trial collection.

    Attributes:
        plan_sha256: Approved trial matrix identity.
        dataset_sha256: Source collection identity.
        rollouts_sha256: Digest of the exact private JSONL export.
        models: Summaries in caller order.
        harness_revision: Runtime and harness policy.
        cost_usd: Combined model charges if all were observed.
    """

    plan_sha256: Sha256
    dataset_sha256: Sha256
    rollouts_sha256: Sha256
    models: tuple[CandidateSummary, ...]
    harness_revision: Identifier
    cost_usd: Money | None


def _trials(
    tasks: tuple[TaskIdentity, ...],
    models: tuple[str, ...],
    repeats: int,
    max_turns: int,
    timeout_seconds: int,
    identity: str,
    gateway: GatewaySettings | None,
) -> tuple[Trial, ...]:
    """Bind every cost to the task's own interaction limits before spending."""
    trials = []
    for task in tasks:
        for model in models:
            agent = (
                "portable"
                if task.simulator
                else model
                if model in ("oracle", "nop")
                else "terminus-2"
            )
            turns = min(task.turns, max_turns) if task.simulator else max_turns
            cost = 0.0
            if task.simulator and model in ("nop", "oracle"):
                raise ValueError("Choose an actor alias for a simulation task.")
            if gateway and agent not in ("oracle", "nop"):
                cost = gateway.require(model, "chat").bound_usd() * turns
                if task.simulator:
                    sim = gateway.require(task.simulator, "chat")
                    if task.simulator_revision and task.simulator_revision != sim.identity:
                        raise ValueError(
                            "Simulator revision changed. Select the frozen deployment."
                        )
                    cost += sim.bound_usd() * (task.actions + 1)
            for repeat in range(repeats):
                trials.append(
                    Trial.model_validate(
                        {
                            "attempt_id": sha256_json([identity, task.task_id, model, repeat]),
                            "task": task,
                            "model": model,
                            "repeat": repeat,
                            "agent": agent,
                            "max_turns": turns,
                            "timeout_seconds": timeout_seconds,
                            "maximum_cost_usd": cost
                            if gateway or agent in ("nop", "oracle")
                            else None,
                            "gateway_revision": gateway.fingerprint if gateway else None,
                        }
                    )
                )
    return tuple(trials)


def plan_harbor(
    source: Path,
    models: Sequence[str],
    *,
    repeats: int = 1,
    concurrency: int = 1,
    max_turns: int = 100,
    timeout_seconds: int = 1800,
    gateway: GatewaySettings | None = None,
    harness_revision: str = HARNESS_REVISION,
) -> HarborPlan:
    """Inspect a Harbor collection without starting Docker, Harbor or model clients.

    Args:
        source: Local task, directory or ZIP.
        models: Distinct candidate aliases. External tasks also support nop or oracle.
        repeats: Independent trials per task and candidate.
        concurrency: Maximum active trials, between one and 32.
        max_turns: Upper bound on actor dispatches.
        timeout_seconds: Upper bound on sandbox time.
        gateway: Optional pinned alias settings. A missing tariff yields an unknown quote.
        harness_revision: Override only for an injected executor with its own identity.

    Raises:
        ValueError: Invalid tasks, limits, model names, pins or trial count.
        OSError: Local input cannot be read.
    """
    return _bind(
        source,
        load_dataset(source),
        models,
        repeats,
        concurrency,
        max_turns,
        timeout_seconds,
        gateway,
        harness_revision,
    )


def _bind(
    source: Path,
    dataset: Dataset,
    models: Sequence[str],
    repeats: int,
    concurrency: int,
    max_turns: int,
    timeout_seconds: int,
    gateway: GatewaySettings | None,
    harness_revision: str,
) -> HarborPlan:
    """Bind a quote to the exact in-memory bytes used for dispatch."""
    if isinstance(models, str) or not models or len(set(models)) != len(models):
        raise ValueError("Supply a sequence of distinct candidate aliases.")
    if any(
        type(v) is not int or not 1 <= v <= maximum
        for v, maximum in (
            (repeats, MAX_RECORDS),
            (concurrency, 32),
            (max_turns, 10000),
            (timeout_seconds, 86400),
        )
    ):
        raise ValueError("Use positive trial limits and concurrency up to 32.")
    tasks = tuple(snapshot.identity for snapshot in dataset.tasks)
    if len(tasks) * len(models) * repeats > MAX_RECORDS:
        raise ValueError("Reduce the comparison to at most 10000 trials.")
    aliases = tuple(models)
    identity = sha256_json(
        [
            "harbor-v1",
            dataset.revision,
            list(aliases),
            repeats,
            max_turns,
            timeout_seconds,
            harness_revision,
            gateway.fingerprint if gateway else None,
        ]
    )
    trials = _trials(tasks, aliases, repeats, max_turns, timeout_seconds, identity, gateway)
    costs = [t.maximum_cost_usd for t in trials if t.maximum_cost_usd is not None]
    return HarborPlan(
        source=source,
        dataset_sha256=dataset.revision,
        tasks=tasks,
        models=aliases,
        repeats=repeats,
        concurrency=concurrency,
        max_turns=max_turns,
        timeout_seconds=timeout_seconds,
        gateway=gateway,
        harness_revision=harness_revision,
        trials=trials,
        estimated_cost_usd=math.fsum(costs) if len(costs) == len(trials) else None,
        identity=identity,
    )


def execute_trial(trial: Trial, task: TaskSnapshot, executor: TrialExecutor) -> RecordedRollout:
    """Run one independently authorized trial under an existing host scheduler.

    Args:
        trial: Host-admitted task, model, repeat and cost limits.
        task: Exact verified snapshot.
        executor: Trusted implementation owning sandbox lifetime and physical dispatches.

    Returns:
        A normalized receipt without running another grader.

    Raises:
        ValueError: Task identity, measured costs or evidence do not match the trial.
    """
    if trial.task != task.identity:
        raise ValueError("The selected task changed. Restore the approved package.")
    result = executor.run(trial, task)
    if trial.maximum_cost_usd is not None and (
        result.cost_usd is None or result.cost_usd > trial.maximum_cost_usd + 1e-9
    ):
        raise ValueError("Missing or excessive trial cost. Reconcile before resuming.")
    return RecordedRollout(
        rollout_id=trial.attempt_id,
        task_id=trial.task.task_id,
        task_revision=trial.task.revision,
        model=trial.model,
        repeat=trial.repeat,
        status="completed" if result.status == "scored" else result.status,
        error_code=result.error_code,
        reward=result.reward,
        passed=result.passed,
        latency_seconds=result.latency_seconds,
        cost_usd=result.cost_usd,
        usage=result.usage,
        messages=result.messages,
        final_answer=result.final_answer,
        unavailable=result.unavailable,
        stop_reason=result.stop_reason,
    )


def _sum(values: Sequence[float | None]) -> float | None:
    """Keep unmeasured cost distinct from a measured zero."""
    return None if None in values else math.fsum(v for v in values if v is not None)


def _report(plan: HarborPlan, rows: Sequence[RecordedRollout], digest: Sha256) -> HarborReport:
    """Compare only task/repeat pairs that every candidate scored."""
    shared = {(row.task_id, row.repeat) for row in rows}
    shared.difference_update((row.task_id, row.repeat) for row in rows if row.reward is None)
    models = []
    for model in plan.models:
        selected = [r for r in rows if r.model == model]
        compared = [r for r in selected if (r.task_id, r.repeat) in shared]
        rewards = [r.reward for r in compared if r.reward is not None]
        models.append(
            CandidateSummary(
                model=model,
                attempted=len(selected),
                scored=sum(r.reward is not None for r in selected),
                errors=sum(r.status == "error" for r in selected),
                unscored=sum(r.status == "unscored" for r in selected),
                compared=len(compared),
                mean_reward=math.fsum(rewards) / len(rewards) if rewards else None,
                pass_rate=sum(r.passed if r.passed is not None else r.reward == 1 for r in compared)
                / len(compared)
                if compared
                else None,
                cost_usd=_sum([r.cost_usd for r in selected]),
            )
        )
    return HarborReport(
        plan_sha256=plan.identity,
        dataset_sha256=plan.dataset_sha256,
        rollouts_sha256=digest,
        models=tuple(models),
        harness_revision=plan.harness_revision,
        cost_usd=_sum([m.cost_usd for m in models]),
    )


def execute_harbor(
    plan: HarborPlan,
    *,
    out: Path,
    approved: bool = False,
    max_usd: float | None = None,
    executor: TrialExecutor | None = None,
    transport: JsonHttpTransport | None = None,
    should_stop: Callable[[], bool] | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> HarborReport:
    """Run or resume an approved comparison, settling each receipt before reporting progress.

    Args:
        plan: Exact result of plan_harbor.
        out: Empty or matching private output directory.
        approved: Authorization to launch the reviewed tasks and incur their costs.
        max_usd: Optional aggregate hard cap, including previous attempts.
        executor: Host-selected implementation matching the frozen harness revision.
        transport: Caller-owned gateway transport for built-in model trials.
        should_stop: Check before dispatching each new attempt.
        progress: Receive settled and planned counts in order.

    Raises:
        ValueError: Unapproved, mismatched or unpriced operation, or changed evidence.
        InterruptedError: Stopped between attempts. Resume with the same directory.
    """
    if not approved:
        raise ValueError("Review and authorize Harbor execution first.")
    if (executor.revision if executor else HARNESS_REVISION) != plan.harness_revision:
        raise ValueError("Runner revision changed. Restore the approved harness.")
    dataset = load_dataset(plan.source)
    if dataset.revision != plan.dataset_sha256 or plan != _bind(
        plan.source,
        dataset,
        plan.models,
        repeats=plan.repeats,
        concurrency=plan.concurrency,
        max_turns=plan.max_turns,
        timeout_seconds=plan.timeout_seconds,
        gateway=plan.gateway,
        harness_revision=plan.harness_revision,
    ):
        raise ValueError("Dataset or settings changed. Review a new plan.")
    if plan.estimated_cost_usd is None and (executor is None or max_usd is not None):
        raise ValueError("Pin gateway model prices and revisions before running this evaluation.")
    cap = plan.estimated_cost_usd if max_usd is None else max_usd
    if cap is not None and (
        not math.isfinite(cap) or cap < 0 or (cap == 0 and plan.estimated_cost_usd)
    ):
        raise ValueError("Supply a finite positive allowance for paid trials.")
    snapshots = {s.identity.task_id: s for s in dataset.tasks}
    with workspace(out, plan.identity) as store, ExitStack() as stack:
        if (out / "digests.json").exists():
            previous = read_comparison(out)
            if previous.plan_sha256 != plan.identity:
                raise ValueError("The comparison belongs to another plan.")
            return previous
        if executor is None:
            session = None
            if plan.gateway and any(t.agent not in ("oracle", "nop") for t in plan.trials):
                session = stack.enter_context(
                    GatewaySession(
                        plan.gateway,
                        ledger=store.paths.root / "trials.sqlite",
                        max_usd=cap or 0,
                        artifacts=store.artifacts,
                        transport=transport,
                    )
                )
            executor = HarborExecutor(session=session, settings=plan.gateway)
        runner = executor
        budget = RequestBudget(store, identity=plan.identity, maximum_cost_usd=cap or None)

        def run(trial: Trial) -> RecordedRollout:
            """Persist a single attempt before making its outcome visible."""
            if should_stop and should_stop():
                raise InterruptedError("Stopped before dispatch. Resume using the same output.")
            with budget.scope(trial.attempt_id):
                return budget.call(
                    role="trial",
                    fingerprint=sha256_json(trial),
                    maximum_cost_usd=trial.maximum_cost_usd or 0,
                    cost_is_upper_bound=trial.maximum_cost_usd is not None,
                    operation=lambda: execute_trial(trial, snapshots[trial.task.task_id], runner),
                    encode=RecordedRollout.model_dump_json,
                    decode=RecordedRollout.model_validate_json,
                    charge=lambda result: result.cost_usd,
                )

        rows = []
        with ThreadPoolExecutor(max_workers=plan.concurrency) as pool:
            for i in range(0, len(plan.trials), plan.concurrency):
                for row in pool.map(run, plan.trials[i : i + plan.concurrency]):
                    rows.append(row)
                    if progress:
                        progress(len(rows), len(plan.trials))
        data = canonical_jsonl_bytes(rows)
        report = _report(plan, rows, sha256_bytes(data))
        publish(
            out,
            {
                "plan.json": canonical_json_bytes(plan.model_dump(mode="json", exclude={"source"})),
                "report.json": canonical_json_bytes(report),
                "rollouts.jsonl": data,
            },
        )
        return report


def read_comparison(directory: Path) -> HarborReport:
    """Read a complete Harbor comparison after verifying its evidence digests."""
    files = verified_bytes(directory, ("plan.json", "report.json", "rollouts.jsonl"))
    report = HarborReport.model_validate(decode_json(files["report.json"]))
    if sha256_bytes(files["rollouts.jsonl"]) != report.rollouts_sha256:
        raise ValueError("The report and rollout file differ. Restore the original evidence.")
    return report
