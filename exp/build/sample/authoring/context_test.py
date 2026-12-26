"""Only the actual cutoff and admissible observations reach the author."""

from dataclasses import replace
from pathlib import Path

import pytest

from exp.build.ground.contracts import GroundInput
from exp.build.ground.review_test import _observed_project
from exp.build.ground.service import execute_ground, load_grounding, plan_ground
from exp.build.sample.authoring.batch import prepare, resolve_gateway
from exp.build.sample.authoring.batch_test import project
from exp.build.sample.authoring.context import (
    INSTRUCTIONS,
    REPAIR,
    Packet,
    _fill,
    _tokens,
    author_schema,
    packet,
    response_format,
)
from exp.build.sample.authoring.contracts import Authoring
from exp.build.sample.authoring.evidence import collect, recordings
from exp.build.sample.authoring.evidence_test import action, source
from exp.build.sample.contracts import SampleInput
from exp.build.sample.engine import _project, actor_input, select_candidates
from exp.build.sample.ordering_test import candidate
from exp.common.core.artifacts import JsonObject, canonical_json_bytes
from exp.runtime.gateway.reservation_tokenizer import count_reservation_tokens


@pytest.fixture(scope="module")
def example(tmp_path_factory: pytest.TempPathFactory) -> Packet:
    """Get one real verified packet with a caller-visible tool inventory."""
    store, ref, settings = project(tmp_path_factory.mktemp("project"))
    _, pin = resolve_gateway(store, settings)
    assert pin
    reader = load_grounding(store, ref)
    selection = select_candidates(reader, settings)
    return prepare(reader, selection, pin, "test").packets[0]


def test_source_vocabulary_and_bounds(example: Packet) -> None:
    """Limit schema IDs to declared labels and require every numbered placeholder."""
    assert example.actor
    assert "U" in example.payload and example.exclusion is None
    schema = canonical_json_bytes(response_format(2, ["U", "E1"]))
    assert b'"required":["P1","P2"]' in schema and b'"enum":["U","E1"]' in schema


def test_bindings_match_without_an_index(tmp_path_factory: pytest.TempPathFactory) -> None:
    """A portable restore must derive the same chronological actions from Ground."""
    store, ref = _observed_project(tmp_path_factory.mktemp("calls"))
    config = GroundInput(compiler_model=None)
    pin = execute_ground(store, ref, config, plan_ground(store, ref, config))
    g = load_grounding(store, pin)
    index = g.transition_index()
    assert index
    selection = select_candidates(g, SampleInput(limit=2))
    first = recordings(g, selection)
    assert len(first) == 2 and all(len(r.actions) == 2 for r in first.values())
    index.path.unlink()
    assert recordings(g, selection) == first
    member = next(iter(first.values()))
    masked = member.item.model_copy(
        update={"messages": ({"role": "user", "content": "[REDACTED]"},)}
    )
    assert actor_input(masked, g.environment(g.usable_environments[0])) is None


def test_large_reads_and_arguments_fit_when_the_prompt_has_room() -> None:
    """Attach full files and queries by evidence ID even above a hundred thousand characters."""
    c = candidate(1)
    body = "line with account state\n" * 6000
    args: JsonObject = {"query": "field, " * 1800}
    data = source((1, action(1, "read_file", args, body)))
    inventory = collect(c, {c.request_id: data}, {"read_file"})
    payload: JsonObject = {"U": ["Inspect the account"]}
    _fill(payload, inventory, 131072)
    reads = payload["reads"]
    assert isinstance(reads, dict)
    assert reads["E1"]["value"] == body and reads["E1"]["args"] == args
    small: JsonObject = {"U": ["Inspect the account"]}
    _fill(small, inventory, 8192)
    excerpts = small["reads"]
    assert isinstance(excerpts, dict)
    assert "value" not in excerpts["E1"] and excerpts["E1"]["preview"]
    assert inventory.payloads[inventory.assets["E1"].digest] == body


def test_prompt_counts_the_schema_and_keeps_the_cutoff_intact(
    tmp_path: Path,
) -> None:
    """Include full tool schemas when possible and reject an oversized required cutoff."""
    store, ref, settings = project(tmp_path)
    reader = load_grounding(store, ref)
    selection = select_candidates(reader, settings)
    chosen = selection.candidates[0]
    outcome = next(
        o for o in reader.outcomes if o.environment and o.environment.ref == chosen.environment
    )
    data = recordings(reader, selection)
    record = data[chosen.request_id]
    messages = (
        *record.item.messages[:-1],
        {"role": "user", "content": "Inspect order status. " * 6000},
    )
    data[chosen.request_id] = replace(
        record, item=record.item.model_copy(update={"messages": messages})
    )
    config = Authoring()
    full = packet(chosen, data, outcome, config)
    assert full.exclusion is None and full.actor
    assert full.payload["T"] == list(full.actor.tools)
    assert full.payload["U"] == list(messages)
    assert _tokens(full.payload) > 16384
    prompt = count_reservation_tokens(INSTRUCTIONS + REPAIR) + _tokens(full.payload)
    schema = author_schema(full.slots, full.payload)
    assert prompt + _tokens(schema) < config.max_input_tokens
    short = packet(chosen, data, outcome, Authoring(max_input_tokens=16384))
    assert short.exclusion and short.exclusion.rejection == "context_limit"
    assert short.payload["U"] == full.payload["U"]


def test_undeclared_actions_cannot_grant_actor_tools(tmp_path: Path) -> None:
    """Decline a tool-dependent cutoff without grants and keep genuinely text-only inputs."""
    store, ref = _observed_project(tmp_path)
    config = GroundInput(compiler_model=None, index_transitions=False)
    checkpoint = execute_ground(store, ref, config, plan_ground(store, ref, config))
    ground = load_grounding(store, checkpoint)
    (env,) = ground.usable_environments
    world = ground.environment(env)
    member = ground.sampling_evidence(env).requests[0]
    assert any(call.actions for call in member.calls)
    empty = member.input.model_copy(update={"tools": None})
    assert not _project(world, member.model_copy(update={"input": empty})).usable
    actor = actor_input(empty, world)
    assert actor and not actor.tools
