"""Reserve independent source groups and build private, answer-free review inputs."""

from collections import Counter, defaultdict

from exp.build.ground.behavior import decode, describe
from exp.build.ground.contracts import OperationSpec, Probe, RequestEvidence
from exp.build.ground.tools import Catalog
from exp.common.core.artifacts import JsonObject, canonical_json_bytes, sha256_json
from exp.runtime.simulation.driver import action_guide


def holdout(members: list[RequestEvidence], catalog: Catalog, seed: int) -> set[str]:
    """Reserve groups covering new operations while retaining training support for each.

    A leakage group is indivisible, even if it exercises multiple tools or
    contains duplicate requests. The seed resolves otherwise equal choices.
    """
    observed: dict[str, set[str]] = defaultdict(set)
    for r in members:
        for call in r.calls:
            for a in call.actions:
                op = catalog.lookup(call.input.input_id, a.name)
                if op and a.observation_id is not None:
                    observed[r.leakage_group_id].add(op.key)
    remaining = Counter(k for keys in observed.values() for k in keys)
    chosen = set()
    covered: set[str] = set()
    for group in sorted(observed, key=lambda g: (-len(observed[g]), sha256_json([seed, g]))):
        keys = observed[group]
        if keys - covered and all(remaining[k] > 1 for k in keys):
            chosen.add(group)
            covered.update(keys)
            remaining.subtract(keys)
    return chosen


def review_cases(
    members: list[RequestEvidence],
    catalog: Catalog,
    specs: tuple[OperationSpec, ...],
    held: set[str],
) -> tuple[Probe, ...]:
    """Select one bounded test of each operation, retaining expected fields only locally."""
    by_key = {op.operation_id: op for op in specs}
    probes: dict[str, Probe] = {}
    for r in members:
        if r.leakage_group_id not in held:
            continue
        for call in r.calls:
            for a in call.actions:
                key = call.input.input_id
                op = catalog.lookup(key, a.name)
                if not op or op.key in probes or a.observation_id is None:
                    continue
                spec = by_key[op.key]
                if not spec.groups:
                    continue
                args = decode(a.arguments)
                payload: JsonObject = {
                    "tool": catalog.declaration(key, a.name),
                    "arguments": a.arguments,
                    "guide": action_guide(spec.guide({}), args if isinstance(args, dict) else {}),
                }
                if len(canonical_json_bytes(payload)) > 16384:
                    continue
                shape = describe(decode(a.result), a.failed)
                probes[op.key] = Probe(
                    request_id=r.request_id,
                    unit_id=a.action_id,
                    group_id=r.leakage_group_id,
                    operation_id=op.key,
                    action=payload,
                    expected={"failed": a.failed, "shape": shape.model_dump(mode="json")},
                )
    return tuple(probes[k] for k in sorted(probes))
