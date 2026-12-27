"""Index one Ground family at a time and select local candidate references."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from typing import get_args

from exp.build.ground.contracts import (
    EnvironmentRef,
    ErrorKind,
    GroundedEnvironment,
    Grounding,
    RecordedInput,
    RequestEvidence,
    SignalKind,
)
from exp.build.ground.tools import normalize_tools
from exp.build.sample.contracts import (
    ActorDefinition,
    Candidate,
    Partition,
    Recording,
    SampleInput,
    SampleReport,
    Scenario,
    ScoreKey,
    Selection,
)
from exp.build.sample.ordering import ordered
from exp.common.core.artifacts import (
    SECRET_REDACTION_PLACEHOLDER,
    ArtifactInput,
    JsonObject,
    JsonValue,
    sha256_json,
    stable_id,
)
from exp.common.traces.ingest.vendor_records import message_role, message_text
from exp.runtime.openai_protocol.errors import OpenAIProtocolError
from exp.runtime.openai_protocol.requests import decode_chat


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


def _project(world: GroundedEnvironment, member: RequestEvidence) -> _Row:
    """Keep positive state and decided skills separate from raw measurements."""
    ref = world.ref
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
        usable=actor_input(item, world, has_actions=any(c.actions for c in member.calls))
        is not None,
        followup=sha256_json(" ".join(text.split())) if member.ordinal > 1 and text else None,
        capabilities=profile.capabilities,
        checked=checked,
        state=profile.state.probabilities if profile.state else {},
        decisions={s.check_id: (s.applies, s.conflict, s.handled) for s in scores},
    )


def _labels(candidate: Candidate, inputs: SampleInput) -> tuple[str, ...]:
    """Return only targets supported by this representative's own evidence."""
    if inputs.strategy == "balanced":
        return (candidate.environment.environment_id,)
    if inputs.strategy == "state":
        tags = candidate.state_tags or ()
    elif inputs.strategy == "error":
        tags = candidate.errors
    elif inputs.strategy == "skill":
        tags = candidate.skills or ()
    else:
        return ()
    return tuple(tag for tag in tags if not inputs.focus or tag in inputs.focus)


def _recording(member: Candidate) -> Recording:
    """Retain a pointer to another recording without borrowing any of its labels."""
    return Recording(
        request_id=member.request_id,
        environment=member.environment,
        conversation_id=member.conversation_id,
        trace_refs=member.trace_refs,
    )


def _draw(
    rows: dict[str, _Row],
    inputs: SampleInput,
    repeats: dict[str, set[str]],
    skipped: Counter[str],
) -> tuple[Iterator[Candidate], int]:
    """Count exclusions once per source and produce the ordered admission stream."""
    if inputs.request_ids:
        exact = [rows[key].candidate for key in inputs.request_ids]
        if any(inputs.partition not in ("all", c.partition) for c in exact):
            raise ValueError("Explicit request outside partition. Select IDs from that split.")
        if len(rows) > len(exact):
            skipped["not_requested"] = len(rows) - len(exact)
        return iter(exact), len(exact)

    labels: dict[str, tuple[str, ...]] = {}
    ranks: dict[str, float] = {}
    matches = []
    unusable = set()
    for key, row in rows.items():
        member = row.candidate
        if inputs.partition not in ("all", member.partition):
            skipped["partition"] += 1
            continue
        if (inputs.turns == "opening" and member.ordinal != 1) or (
            inputs.turns == "followup" and member.ordinal == 1
        ):
            skipped["turn"] += 1
            continue
        if inputs.turns == "auto" and row.followup and len(repeats[row.followup]) >= 3:
            skipped["recurring_followup"] += 1
            continue
        if any(
            (value := row.score(rule)) is None or not rule.minimum <= value <= rule.maximum
            for rule in inputs.filters
        ):
            skipped["filter"] += 1
            continue
        if inputs.rank_by:
            rank = row.score(inputs.rank_by)
            if rank is None:
                skipped["unranked"] += 1
                continue
            ranks[key] = rank
        if inputs.strategy != "representative":
            targets = _labels(member, inputs)
            if not targets:
                skipped["no_target"] += 1
                continue
            labels[key] = targets
        if not row.usable:
            unusable.add(key)
        matches.append(member)
    eligible = len({c.input_id for c in matches})
    if eligible < len(matches):
        skipped["duplicate_input"] = len(matches) - eligible
    return ordered(
        matches, seed=inputs.seed, labels=labels, ranks=ranks, unusable=unusable, limit=inputs.limit
    ), eligible


@dataclass(frozen=True)
class CandidatePool:
    """Reusable, model-free measurements from a single Ground checkpoint.

    Attributes:
        checkpoint: Exact Ground predecessor.
        environments: Usable worlds included in this projection.
        capabilities: Known tool capability IDs.
        rows: Compact supported recordings without prompt or observation payloads.
    """

    checkpoint: ArtifactInput
    environments: tuple[EnvironmentRef, ...]
    capabilities: frozenset[str]
    rows: tuple[_Row, ...]

    @classmethod
    def collect(cls, grounding: Grounding, environment_ids: tuple[str, ...] = ()) -> CandidatePool:
        """Read only selected usable environments, releasing each family before the next."""
        refs = tuple(
            ref
            for ref in grounding.usable_environments
            if not environment_ids or ref.environment_id in environment_ids
        )
        ids = {r.environment_id for r in refs}
        if not refs or len(ids) != len(refs) or set(environment_ids) - ids:
            raise ValueError("Unknown or unusable environment. Select IDs from this grounding.")
        rows: list[_Row] = []
        capabilities: set[str] = set()
        for ref in refs:
            evidence = grounding.sampling_evidence(ref)
            if evidence.environment_ref != ref:
                raise ValueError(
                    "Grounded evidence is inconsistent. Restore a verified checkpoint."
                )
            capabilities.update(c.capability_id for c in evidence.capabilities)
            world = grounding.environment(ref)
            rows.extend(_project(world, r) for r in evidence.requests)
            del evidence
        if len({r.candidate.request_id for r in rows}) != len(rows):
            raise ValueError("Repeated supported request. Check the grounding membership.")
        return cls(grounding.checkpoint, refs, frozenset(capabilities), tuple(rows))

    def _scope(self, inputs: SampleInput) -> dict[str, _Row]:
        """Check selectors against available evidence before drawing candidates."""
        ids = set(inputs.environment_ids) or {r.environment_id for r in self.environments}
        refs = [r for r in self.environments if r.environment_id in ids]
        if len(refs) != len(ids):
            raise ValueError("Unknown or unusable environment. Select IDs from this grounding.")
        rows = {
            r.candidate.request_id: r
            for r in self.rows
            if r.candidate.environment.environment_id in ids
        }
        if set(inputs.request_ids) - rows.keys():
            raise ValueError("Unknown or unsupported request. Select supported request IDs.")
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
            "capability": set(self.capabilities),
        }
        if inputs.focus and set(inputs.focus) - vocabulary[inputs.strategy]:
            raise ValueError(
                "Unknown or unscored focus. Choose IDs measured in these environments."
            )
        for key in (*inputs.filters, inputs.rank_by):
            if key is None:
                continue
            if key.revision and any(key.revision != ref.family_ref.revision for ref in refs):
                raise ValueError("Family revision changed. Select the exact grounding.")
            if key.key not in vocabulary[key.kind]:
                raise ValueError(
                    "Unknown selector or unscored feature. Inspect the selected worlds."
                )
        return rows

    def select(self, inputs: SampleInput) -> Selection:
        """Filter recordings, order distinct inputs and admit through the configured budget."""
        if not inputs.include_recorded:
            return supplied_selection(self.checkpoint, inputs)
        rows = self._scope(inputs)
        skipped: Counter[str] = Counter()
        related: dict[tuple[str, str], list[str]] = defaultdict(list)
        repeats: dict[str, set[str]] = defaultdict(set)
        for key, row in rows.items():
            member = row.candidate
            if inputs.partition not in ("all", member.partition):
                continue
            related[member.leakage_group_id, member.input_id].append(key)
            if row.followup and inputs.turns == "auto":
                repeats[row.followup].add(member.leakage_group_id)
        sequence, eligible = _draw(rows, inputs, repeats, skipped)
        families = {
            ref.family_id
            for ref in self.environments
            if not inputs.environment_ids or ref.environment_id in inputs.environment_ids
        }
        target = len(families) * inputs.limit if inputs.limit else None
        selected: list[Candidate] = []
        rejected = []
        coverage: Counter[str] = Counter()
        for c in sequence:
            if not rows[c.request_id].usable:
                rejected.append(c.request_id)
            else:
                peers = related[c.leakage_group_id, c.input_id]
                others = tuple(
                    _recording(rows[key].candidate) for key in sorted(peers) if key != c.request_id
                )
                selected.append(c.model_copy(update={"other_recordings": others}))
                if inputs.strategy not in ("representative", "balanced"):
                    coverage.update(_labels(c, inputs))
            if len(selected) == target or len(selected) + len(rejected) == inputs.max_attempts:
                break
        if inputs.request_ids and rejected:
            raise ValueError("Explicit request lacks usable user text. Select a complete cutoff.")
        return Selection(
            ground_checkpoint=self.checkpoint,
            settings=inputs,
            candidates=tuple(selected),
            rejected_ids=tuple(rejected),
            report=SampleReport(
                strategy=inputs.strategy,
                requests=len(rows),
                skipped=dict(skipped),
                eligible=eligible,
                attempted=len(selected) + len(rejected),
                rejected=len(rejected),
                selected=len(selected),
                shortfall=target - len(selected) if target else 0,
                environments=dict(Counter(c.environment.environment_id for c in selected)),
                partitions=dict(Counter(c.partition for c in selected)),
                coverage=dict(coverage),
            ),
        )

    def replacements(self, selection: Selection) -> tuple[Candidate, ...]:
        """Reserve only distinct spare cutoffs within an explicit global attempt budget.

        The family-limited draw has first claim on every slot. Replay the same
        ordering without the cap to fill the remaining budget only when requested.
        These candidates are private to authoring and cannot enlarge the initial draw.
        """
        inputs = selection.settings
        if not inputs.authoring or not inputs.limit or not inputs.max_attempts:
            return ()
        remaining = inputs.max_attempts - selection.report.attempted
        if remaining <= 0 or selection.report.eligible <= selection.report.attempted:
            return ()
        primary = {c.input_id for c in selection.candidates}
        pool = self.select(inputs.model_copy(update={"limit": None, "max_attempts": None}))
        # Rejections are unknown at planning time. Preserve an alternative for each family
        # and enforce the global attempt budget only when drawing authoring rounds.
        spares: list[Candidate] = []
        counts: Counter[str] = Counter()
        for candidate in pool.candidates:
            family = candidate.environment.family_id
            if candidate.input_id not in primary and counts[family] < remaining:
                spares.append(candidate)
                counts[family] += 1
        return tuple(spares)


def supplied_selection(checkpoint: ArtifactInput, inputs: SampleInput) -> Selection:
    """Represent zero recorded candidates without inventing recorded provenance."""
    return Selection(
        ground_checkpoint=checkpoint,
        settings=inputs,
        candidates=(),
        rejected_ids=(),
        report=SampleReport(
            strategy=inputs.strategy,
            requests=0,
            skipped={},
            eligible=0,
            attempted=0,
            rejected=0,
            selected=0,
            shortfall=0,
            environments={},
            partitions={},
            coverage={},
        ),
    )


def select_candidates(grounding: Grounding, inputs: SampleInput) -> Selection:
    """Select exact recorded references from a verified reader, without inference."""
    if not inputs.include_recorded:
        return supplied_selection(grounding.checkpoint, inputs)
    return CandidatePool.collect(grounding, inputs.environment_ids).select(inputs)


def recorded_id(candidate: Candidate) -> str:
    """Derive the stable ID before paying for any recorded task."""
    return stable_id(
        "task", [candidate.environment.environment_id, candidate.input_id, candidate.request_id]
    )


@dataclass(frozen=True)
class BoundScenario:
    """One immutable caller input and its validated actor projection.

    Attributes:
        case: Caller-owned facts, reference and any task-specific grading policy.
        actor: Only the exact request and normalized granted tools.
        environment: Exact Ground world selected by the caller or a unique tool match.
    """

    case: Scenario
    actor: ActorDefinition
    environment: EnvironmentRef


def _scenario_tools(case: Scenario) -> tuple[JsonObject, ...]:
    """Canonicalize complete function declarations without losing tool restrictions."""
    for tool in case.tools:
        if "function" in tool:
            if tool.get("type") != "function" or tool.keys() - {"type", "function"}:
                raise ValueError("Use function tools without extra invocation settings.")
            fn = tool["function"]
        else:
            fn = tool
        if (
            not isinstance(fn, dict)
            or fn.keys() - {"name", "description", "parameters", "input_schema", "schema"}
            or len(fn.keys() & {"parameters", "input_schema", "schema"}) != 1
            or ("description" in fn and not isinstance(fn["description"], str))
        ):
            raise ValueError("Supply a name, optional description and exactly one input schema.")
    return normalize_tools(list(case.tools))


def bind_scenarios(
    ground: Grounding, inputs: SampleInput, candidates: tuple[Candidate, ...]
) -> tuple[BoundScenario, ...]:
    """Validate every case and all possible recorded ID collisions before any generation."""
    if not inputs.scenarios:
        return ()
    selected = set(inputs.environment_ids)
    refs = tuple(
        r for r in ground.usable_environments if not selected or r.environment_id in selected
    )
    if selected - {r.environment_id for r in refs}:
        raise ValueError("Unknown environment. Use a usable Ground environment ID.")
    worlds = {r: ground.environment(r) for r in refs}
    taken = {recorded_id(c) for c in candidates}
    result = []
    for case in inputs.scenarios:
        if case.task_id in taken:
            raise ValueError("Duplicate task ID. Give each supplied scenario a unique task ID.")
        taken.add(case.task_id)
        tools = _scenario_tools(case)
        if len(tools) != len(case.tools):
            raise ValueError("Duplicate scenario tool. Supply each function once.")
        matches = []
        for ref, world in worlds.items():
            if case.environment is not None and ref != case.environment:
                continue
            try:
                world.operations_for(tools)
            except ValueError:
                continue
            matches.append(ref)
        if not matches:
            raise ValueError(
                f"No usable environment matches {case.task_id}. Check its tools and world pin."
            )
        if len(matches) != 1:
            raise ValueError(
                f"Ambiguous environment for {case.task_id}. Supply its exact Ground reference."
            )
        message: JsonObject = {"role": "user", "content": case.request}
        body: JsonObject = {"model": "actor", "messages": [message]}
        if tools:
            body["tools"] = list(tools)
        try:
            decode_chat(body)
        except OpenAIProtocolError:
            raise ValueError(
                "Invalid supplied scenario. Check the request and tool schemas."
            ) from None
        actor = ActorDefinition(messages=(message,), request=case.request, tools=tools)
        result.append(BoundScenario(case, actor, matches[0]))
    return tuple(result)


def _text_content(content: JsonValue) -> bool:
    """Require all supplied parts to be readable by the text-only actor."""
    return isinstance(content, str) or (
        isinstance(content, list)
        and all(
            isinstance(p, dict) and p.get("type") == "text" and isinstance(p.get("text"), str)
            for p in content
        )
    )


def actor_input(
    item: RecordedInput, world: GroundedEnvironment, *, has_actions: bool = False
) -> ActorDefinition | None:
    """Preserve the exact visible text cutoff and its own normalized declarations."""
    if item.missing or item.truncated or not item.messages:
        return None
    messages = item.messages
    last = messages[-1]
    content = last.get("content")
    if not _text_content(content):
        return None
    request = message_text(content)
    if (
        message_role(last) != "user"
        or not request.strip().replace(SECRET_REDACTION_PLACEHOLDER, "").strip()
    ):
        return None
    if item.instructions:
        if not _text_content(item.instructions):
            return None
        instructions = message_text(item.instructions)
        if not instructions or instructions == SECRET_REDACTION_PLACEHOLDER:
            return None
        if not any(
            message_role(m) in ("developer", "system")
            and _text_content(m.get("content"))
            and message_text(m.get("content")) == instructions
            for m in messages
        ):
            system: JsonObject = {"role": "system", "content": instructions}
            messages = (system, *messages)
    tools = normalize_tools(item.tools)
    # Later attempts do not establish a grant at the initiating cutoff.
    if has_actions and not tools:
        return None
    world.operations_for(tools)
    payload: JsonObject = {"model": "actor", "messages": list(messages)}
    if tools:
        payload["tools"] = list(tools)
    try:
        decode_chat(payload)
    except OpenAIProtocolError:
        return None
    return ActorDefinition(messages=messages, request=request, tools=tools)
