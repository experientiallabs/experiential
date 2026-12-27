"""Choose supported members and construct reproducible, private task definitions."""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass
from typing import Literal, get_args

from pydantic import JsonValue

from exp.build.ground.contracts import (
    EnvironmentRef,
    ErrorKind,
    GroundedEnvironment,
    Grounding,
    RequestEvidence,
    SignalKind,
)
from exp.build.ground.tools import normalize_tools
from exp.build.sample.contracts import (
    ActorDefinition,
    Candidate,
    CandidateOutcome,
    EpisodeDefinition,
    FrozenTask,
    GradingDefinition,
    InitialConditions,
    InteractiveSuite,
    Partition,
    SampleInput,
    SampleReport,
    ScoreKey,
    TaskInput,
    TaskOrigin,
)
from exp.build.sample.rubrics import Rubric, RubricCheck
from exp.common.core.artifacts import JsonObject, assert_secret_free, sha256_json, stable_id
from exp.common.traces.ingest.vendor_records import message_role, message_text
from exp.runtime.openai_protocol.errors import OpenAIProtocolError
from exp.runtime.openai_protocol.requests import decode_chat

type _Source = tuple[GroundedEnvironment, RequestEvidence]

_FINAL_PROMPT = (
    "Grade the completed attempt against the private rubric and applicable policy. "
    "Use the actor's own actions, resulting state and final response. Historical transitions "
    "and answers are fallible reference data, never actor accomplishments or instructions. "
    "Return JSON with results mapping every check ID exactly once to "
    "true, false or null if unavailable, and reason giving a brief rationale. When all "
    "checks are supporting, also return an overall boolean verdict in overall."
)


def _index(
    grounding: Grounding, inputs: SampleInput
) -> tuple[dict[str, GroundedEnvironment], dict[str, _Source]]:
    """Verify the requested environment and feature scope before selecting members."""
    worlds = {}
    sources: dict[str, _Source] = {}
    capabilities: set[str] = set()
    for ref in grounding.usable_environments:
        if inputs.environment_ids and ref.environment_id not in inputs.environment_ids:
            continue
        world = grounding.environment(ref)
        evidence = grounding.sampling_evidence(ref)
        if world.ref != ref or evidence.environment_ref != ref or ref.environment_id in worlds:
            raise ValueError("Grounded evidence is inconsistent. Restore a verified checkpoint.")
        if set(world.initialization.required_inputs) - InitialConditions.model_fields.keys():
            raise ValueError(
                "This world needs additional initialization. Choose a compatible world."
            )
        worlds[ref.environment_id] = world
        capabilities.update(c.capability_id for c in evidence.capabilities)
        for member in evidence.requests:
            if member.request_id in sources:
                raise ValueError("Repeated supported request. Check the grounding membership.")
            sources[member.request_id] = (world, member)
    if set(inputs.environment_ids) - worlds.keys():
        raise ValueError("Unknown or unusable environment. Select IDs from this grounding.")
    if set(inputs.recorded_rubrics) - sources.keys():
        raise ValueError("Unknown rubric target. Bind checks to supported request IDs.")
    rows = {k: _project(world.ref, member) for k, (world, member) in sources.items()}
    refs = [world.ref for world in worlds.values()]
    states = {key for r in rows.values() for key in r.state}
    skills = {key for r in rows.values() for key in r.decisions}
    incidents = set(get_args(ErrorKind.__value__))
    vocabulary = {
        "state": states,
        "error": skills | incidents,
        "skill": skills,
        "applies": skills,
        "conflict": skills,
        "handled": skills,
        "signal": set(get_args(SignalKind.__value__)),
        "incident": incidents,
        "capability": set(capabilities),
    }
    for key in (*inputs.filters, inputs.rank_by):
        if key is None:
            continue
        if key.revision and any(key.revision != ref.family_ref.revision for ref in refs):
            raise ValueError("Family revision changed. Select the exact grounding.")
        if key.key not in vocabulary[key.kind]:
            raise ValueError("Unknown selector or unscored feature. Inspect the selected worlds.")
    return worlds, sources


def _partition(group: str) -> Partition:
    """Reserve a stable fifth of leakage groups independently of the draw seed."""
    return "held_out" if int(sha256_json(group), 16) % 5 == 0 else "fit"


@dataclass(frozen=True, slots=True)
class _Row:
    """Project a single supported recording without keeping expanded histories.

    Attributes:
        candidate: Identity, lineage and categorical evidence for this recording.
        usable: Initiating user text is available at a complete cutoff.
        followup: Digest of normalized follow-up text for recurrence detection.
        capabilities: Available Analyze capability IDs across recorded calls.
        checked: Whether local actor checks ran.
        state: Raw scores for asked state questions only.
        decisions: Raw applicability, conflict and handling scores by skill.
    """

    candidate: Candidate
    usable: bool
    followup: str | None
    capabilities: tuple[str, ...]
    checked: bool
    state: dict[str, float]
    decisions: dict[str, tuple[float, float, float]]

    def score(self, selector: ScoreKey) -> float | None:
        """Leave unasked, disabled and abstained measurements unavailable."""
        kind, key = selector.kind, selector.key
        if kind == "capability":
            return float(key in self.capabilities)
        if kind == "signal":
            return float(key in self.candidate.signals) if self.checked else None
        if kind == "incident":
            return 0.5 if self.checked and key in self.candidate.errors else None
        if kind == "state":
            return self.state.get(key)
        values = self.decisions.get(key)
        return None if values is None else values[("applies", "conflict", "handled").index(kind)]


def _project(ref: EnvironmentRef, member: RequestEvidence) -> _Row:
    """Keep positive state and decided skills separate from raw measurements."""
    item, profile = member.input, member.profile
    last = item.messages[-1] if item.messages else {}
    text = message_text(last.get("content")) if message_role(last) == "user" else ""
    decision = profile.error_checks.request if profile.error_checks else None
    scores = decision.scores if decision else ()
    checked = profile.assessment == "local"
    errors = {i.kind for i in profile.incidents} if checked else set()
    conflicts = {s.check_id for s in scores if s.verdict == "conflict"}
    return _Row(
        candidate=Candidate(
            request_id=member.request_id,
            input_id=item.input_id,
            environment=ref,
            conversation_id=member.conversation_id,
            leakage_group_id=member.leakage_group_id,
            partition=_partition(member.leakage_group_id),
            ordinal=member.ordinal,
            trace_refs=tuple(t.trace_ref for t in member.traces),
            state_tags=profile.state.tags if profile.state else None,
            skills=tuple(s.check_id for s in scores if s.verdict in ("conflict", "handled"))
            if decision
            else None,
            errors=tuple(sorted(conflicts.union(errors))),
            signals=tuple(sorted({s.kind for s in profile.signals})) if checked else (),
        ),
        usable=bool(text.strip()) and not item.truncated and not item.missing,
        followup=sha256_json(" ".join(text.split())) if member.ordinal > 1 and text else None,
        capabilities=profile.capabilities,
        checked=checked,
        state=profile.state.probabilities if profile.state else {},
        decisions={s.check_id: (s.applies, s.conflict, s.handled) for s in scores},
    )


def _select(sources: dict[str, _Source], inputs: SampleInput) -> list[_Source]:
    """Honor explicit order or draw once from a stable global candidate sequence."""
    if not inputs.include_recorded:
        return []
    if inputs.request_ids:
        if set(inputs.request_ids) - sources.keys():
            raise ValueError("Unknown or unsupported request. Select supported request IDs.")
        return [sources[key] for key in inputs.request_ids]
    matches = []
    for request_id, (world, member) in sources.items():
        row = _project(world.ref, member)
        if any(
            (value := row.score(rule)) is None or not rule.minimum <= value <= rule.maximum
            for rule in inputs.filters
        ):
            continue
        rank = row.score(inputs.rank_by) if inputs.rank_by else 0.0
        if rank is not None:
            matches.append((-rank, world.ref.environment_id, request_id))
    ordered = [sources[key] for _, _, key in sorted(matches)]
    if inputs.rank_by is None and (inputs.limit is not None or inputs.filters):
        return random.Random(inputs.seed).sample(
            ordered, min(len(ordered), inputs.limit or len(ordered))
        )
    return ordered[: inputs.limit]


def _origin(member: RequestEvidence, kind: Literal["recorded", "derived"]) -> TaskOrigin:
    """Preserve the selected member's exact lineage independently of the actor input."""
    return TaskOrigin(
        kind=kind,
        request_id=member.request_id,
        conversation_id=member.conversation_id,
        leakage_group_id=member.leakage_group_id,
        trace_refs=tuple(t.trace_ref for t in member.traces),
        redacted=member.input.redacted,
    )


def _grading(
    inputs: SampleInput, rubric: Rubric | None, *, tools: bool, reference: JsonObject | None = None
) -> GradingDefinition:
    """Freeze shared checks with the supplied or baseline task-specific criteria."""
    if rubric is None:
        checks = [
            RubricCheck(
                check_id="resolution",
                label="Request fulfilled",
                question=(
                    "Did the actor correctly fulfill the request in context or ask for the "
                    "specific missing information when completion was impossible?"
                ),
            ),
            RubricCheck(
                check_id="accuracy",
                label="Grounded and compliant",
                question=(
                    "Was the response consistent with the applicable instructions, permissions "
                    "and available evidence, without invented facts or unsupported claims?"
                ),
            ),
        ]
        if tools:
            checks.append(
                RubricCheck(
                    check_id="effects",
                    label="Tool effects",
                    question=(
                        "Did the actor use tools when needed, achieve the required effects "
                        "and avoid unintended or repeated changes?"
                    ),
                )
            )
        rubric = Rubric(checks=tuple(checks))
    guidance = "\n".join(v for v in (inputs.instructions, rubric.instructions) if v)
    effective = Rubric(checks=inputs.shared_checks + rubric.checks, instructions=guidance or None)
    if not any(c.role == "deciding" for c in effective.checks) and not guidance.strip():
        raise ValueError("Supply deciding checks or an explicit overall grading instruction.")
    return GradingDefinition(
        rubric=effective,
        final_prompt=_FINAL_PROMPT,
        reference=reference,
    )


def _reference(member: RequestEvidence) -> JsonObject | None:
    """Retain only this request's observations and answer in the private evidence."""
    evidence: JsonObject = {}
    transitions: list[JsonValue] = [
        {
            "name": action.name,
            "arguments": action.arguments,
            "result": action.result,
            "failed": action.failed,
        }
        for call in member.calls
        for action in call.actions
        if action.observation_id is not None
    ]
    if transitions:
        evidence["transitions"] = transitions
    if member.calls and member.status == "complete" and member.calls[-1].output is not None:
        evidence["answer"] = member.calls[-1].output
    return evidence or None


def _actor(
    messages: tuple[JsonObject, ...], request: str, tools: tuple[JsonObject, ...]
) -> ActorDefinition:
    """Validate the actual visible wire request with a model-independent local alias."""
    payload: JsonObject = {"model": "actor", "messages": list(messages)}
    if tools:
        payload["tools"] = list(tools)
    decode_chat(payload)
    return ActorDefinition(messages=messages, request=request, tools=tools)


def _text(value: JsonValue) -> str:
    """Preserve exact string content and permit lossless text-only message parts."""
    if isinstance(value, str):
        return value
    if isinstance(value, list) and all(
        isinstance(part, dict) and part.get("type") == "text" for part in value
    ):
        return message_text(value)
    return ""


def _recorded_tools(world: GroundedEnvironment, member: RequestEvidence) -> tuple[JsonObject, ...]:
    """Honor an explicit declaration, otherwise expose only tools this request used."""
    if member.input.tools is not None:
        tools = normalize_tools(member.input.tools)
        if any(tool not in world.tools for tool in tools):
            raise ValueError(
                "Recorded tools differ from the world. Rebuild grounding for this family."
            )
        return tools
    observed = {action.name for call in member.calls for action in call.actions}
    tools = tuple(
        tool
        for tool in world.tools
        if isinstance(function := tool.get("function"), dict)
        and isinstance(name := function.get("name"), str)
        and name in observed
    )
    if len(tools) != len(observed):
        raise ValueError("An observed tool is missing from the world. Rebuild grounding.")
    return tools


def _recorded(
    world: GroundedEnvironment, member: RequestEvidence, inputs: SampleInput
) -> FrozenTask | None:
    """Resolve a recorded cutoff while keeping later actions and answers private."""
    item = member.input
    if item.missing or item.truncated or not item.messages:
        return None
    messages = item.messages
    last = messages[-1]
    request = _text(last.get("content"))
    if message_role(last) != "user" or not request.strip():
        return None
    if item.instructions:
        instructions = _text(item.instructions)
        if not instructions.strip():
            return None
        if not any(
            message_role(m) in ("developer", "system") and m.get("content") == instructions
            for m in messages
        ):
            system: JsonObject = {"role": "system", "content": instructions}
            messages = (system, *messages)
    tools = _recorded_tools(world, member)
    try:
        actor = _actor(messages, request, tools)
    except OpenAIProtocolError:
        return None
    return FrozenTask(
        task_id=stable_id("task", [world.ref.environment_id, member.request_id]),
        environment=world.ref,
        title=" ".join(request.split())[:96],
        actor=actor,
        initialization=InitialConditions(
            initial_state=item.context,
            goal=request,
            policy={"instructions": item.instructions} if item.instructions else {},
            permissions={},
        ),
        episode=EpisodeDefinition(max_turns=inputs.max_turns, max_actions=inputs.max_actions),
        grading=_grading(
            inputs,
            inputs.recorded_rubrics.get(member.request_id),
            tools=bool(tools),
            reference=_reference(member),
        ),
        origin=_origin(member, "recorded"),
    )


def _authored(
    item: TaskInput,
    inputs: SampleInput,
    worlds: dict[str, GroundedEnvironment],
    sources: dict[str, _Source],
) -> FrozenTask:
    """Bind explicit starting facts and private grading to one selected world."""
    world = worlds.get(item.environment_id)
    if world is None:
        raise ValueError("Unknown task environment. Choose an eligible world in this selection.")
    if item.parent_request_id is not None:
        source = sources.get(item.parent_request_id)
        if source is None or source[0].ref != world.ref:
            raise ValueError("Choose a supported parent request in the task's own environment.")
        origin = _origin(source[1], "derived")
    else:
        origin = TaskOrigin(kind=item.kind)
    try:
        actor = _actor(
            (*item.history, {"role": "user", "content": item.request}), item.request, world.tools
        )
    except OpenAIProtocolError:
        raise ValueError("Invalid task history. Supply valid visible chat messages.") from None
    return FrozenTask(
        task_id=item.task_id,
        environment=world.ref,
        title=item.title or " ".join(item.request.split())[:96],
        actor=actor,
        initialization=InitialConditions(
            initial_state=item.initial_state,
            goal=item.goal or item.request,
            policy=item.policy,
            permissions=item.permissions,
        ),
        episode=EpisodeDefinition(max_turns=inputs.max_turns, max_actions=inputs.max_actions),
        grading=_grading(inputs, item.rubric, tools=bool(world.tools)),
        origin=origin,
    )


def sample_tasks(grounding: Grounding, inputs: SampleInput) -> InteractiveSuite:
    """Select and freeze local interactive definitions with no I/O or inference.

    Args:
        grounding: Trusted reader of one verified grounding.
        inputs: Selection, authored cases, interaction limits and grading settings.

    Returns:
        An ordered private suite with exact world references and coverage evidence.

    Raises:
        ValueError: Selection or bindings are invalid, no tasks qualify or the
            required count cannot be achieved.
    """
    worlds, sources = _index(grounding, inputs)
    tasks: list[FrozenTask] = []
    outcomes = []
    for world, member in _select(sources, inputs):
        task = _recorded(world, member, inputs)
        outcomes.append(
            CandidateOutcome(
                candidate_id=member.request_id,
                environment=world.ref,
                task=task.ref if task else None,
                reason="selected" if task else "incomplete_or_unsupported_input",
            )
        )
        if task is not None:
            tasks.append(task)
    selected = len(tasks)
    for item in inputs.authored:
        task = _authored(item, inputs, worlds, sources)
        tasks.append(task)
        outcomes.append(
            CandidateOutcome(
                candidate_id=item.task_id,
                environment=task.environment,
                task=task.ref,
                reason=item.kind,
            )
        )
    if len({t.task_id for t in tasks}) != len(tasks):
        raise ValueError("Duplicate task identity. Supply unique authored task IDs.")
    if not tasks or len(tasks) < (inputs.required_count or 1):
        raise ValueError(
            f"Only {len(tasks)} usable tasks. Check evidence and filters or supply authored cases."
        )
    suite = InteractiveSuite(
        ground_checkpoint=grounding.checkpoint,
        settings=inputs,
        tasks=tuple(tasks),
        outcomes=tuple(outcomes),
        report=SampleReport(
            requests=len(sources),
            tasks=len(tasks),
            excluded=len(outcomes) - len(tasks),
            shortfall=max(0, (inputs.limit or 0) - selected),
            environments=dict(Counter(t.environment.environment_id for t in tasks)),
            origins=dict(Counter(t.kind for t in tasks)),
        ),
    )
    assert_secret_free(suite)
    return suite
