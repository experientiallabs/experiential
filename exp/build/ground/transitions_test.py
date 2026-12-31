"""Exercise private transition storage and the exact Ground checkpoint boundary."""

import os
import sqlite3
from pathlib import Path

import pytest

from exp.build.analyze.artifacts import load_analysis
from exp.build.analyze.service import execute_analyze, plan_analyze
from exp.build.analyze.tests.support import KEY_ENV, StateGateway, analyzed_project, state_input
from exp.build.analyze.tests.support import settings as gateway_settings
from exp.build.ground.behavior_test import _trace
from exp.build.ground.construction import construct_family
from exp.build.ground.contracts import FamilyRef, GroundBinding, GroundInput
from exp.build.ground.review_test import _observed_project, _response
from exp.build.ground.service import execute_ground, load_transition_index, plan_ground
from exp.build.ground.transitions import stage_index
from exp.build.prepare.service_test import execute, source_file
from exp.common.core.artifacts import ArtifactInput
from exp.common.project import StoredArtifact
from exp.common.sqlite.connection import read_database_snapshot
from exp.runtime.models.gateway import GatewayCallError
from exp.runtime.transport.contracts import JsonHttpResponse
from exp.runtime.transport.scripted import ScriptedJsonTransport


def test_complete_checkpoint_indexes_every_attempt_and_preserves_state(tmp_path: Path) -> None:
    """Retain failed and repeated actions in order without borrowing future observations."""
    store, ref = _observed_project(tmp_path)
    options = GroundInput(compiler_model=None)
    plan = plan_ground(store, ref, options)
    directory = store.paths.runtime_directory / "build-ground" / plan.output_id
    assert not (directory / "transitions.db").exists()
    marker = execute_ground(store, ref, options, plan)
    path = directory / "transitions.db"
    assert path.is_file()
    if os.name != "nt":
        assert not path.stat().st_mode & 0o077
    index = load_transition_index(store, marker)
    assert index.path == path
    rows = list(index.find())
    assert len(rows) == 4 and len({t.action.action_id for t in rows}) == 4
    assert all(t.action.failed and t.action.result == "failed lookup" for t in rows)
    first, second, *_ = rows
    assert first.operation_id and first.action.name == "lookup"
    assert list(index.find(family_id=first.family_id)) == rows
    assert list(index.find(request_id=first.request_id)) == [first, second]
    assert list(index.find(conversation_id=first.conversation_id)) == [first, second]
    assert not list(
        index.find(request_id=first.request_id, conversation_id=rows[-1].conversation_id)
    )
    assert not list(index.find(family_id="unknown"))
    assert first.call_index == 0 and second.call_index == 1
    assert "failed lookup" not in str(index.state(first.state_id).messages)
    assert "failed lookup" in str(index.state(second.state_id).messages)
    with pytest.raises(ValueError, match="state"):
        index.state("missing")
    with read_database_snapshot(path) as db:
        assert db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert not db.execute("PRAGMA foreign_key_check").fetchall()
        assert db.execute("SELECT count(*) FROM calls").fetchone()[0] == 6
        for column in ("family_id", "request_id", "conversation_id"):
            steps = db.execute(
                f"EXPLAIN QUERY PLAN SELECT * FROM transitions WHERE {column}=?",
                (getattr(first, column),),
            )
            assert all("SCAN " not in step["detail"] for step in steps)
        with pytest.raises(sqlite3.OperationalError):
            db.execute("DROP TABLE calls")
    stamp = path.stat().st_mtime_ns
    assert execute_ground(store, ref, options, plan_ground(store, ref, options)) == marker
    assert path.stat().st_mtime_ns == stamp


def test_actionless_requests_remain_discoverable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Do not invent transitions for a text reply or an unanswered request."""
    store, ref = analyzed_project(tmp_path)
    monkeypatch.delenv(KEY_ENV, raising=False)
    settings = GroundInput(compiler_model=None)
    ref = execute_ground(store, ref, settings, plan_ground(store, ref, settings))
    index = load_transition_index(store, ref)
    assert not list(index.find())
    with read_database_snapshot(index.path) as db:
        assert db.execute("SELECT count(*) FROM requests").fetchone()[0] == 2
        assert db.execute("SELECT count(*) FROM calls").fetchone()[0] == 1
    index.path.unlink()
    assert load_transition_index(store, ref).path.is_file()
    with pytest.raises(ValueError, match="digest"):
        load_transition_index(store, ref.model_copy(update={"sha256": "0" * 64}))
    sidecar = index.path.with_name("transitions.db-wal")
    sidecar.touch()
    with pytest.raises(ValueError, match="journal"):
        list(index.find())
    sidecar.unlink()
    with index.path.open("ab") as stream:
        stream.write(b"unexpected")
    with pytest.raises(ValueError, match="digest"):
        load_transition_index(store, ref)


def test_parallel_inputs_and_conversation_order_round_trip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Read sibling actions and later turns through the same conversation index."""
    first = _trace(1, parallel=True)
    messages = first["messages"]
    assert isinstance(messages, list)
    following = _trace(2)["messages"]
    assert isinstance(following, list)
    messages.extend(following)
    store, ref = execute(tmp_path / "root", source_file(tmp_path, [first]))
    options = state_input()
    monkeypatch.setenv(KEY_ENV, "fixture")
    upstream = execute_analyze(
        store, ref, options, plan_analyze(store, ref, options), transport=StateGateway()
    )
    settings = GroundInput(compiler_model=None)
    marker = execute_ground(store, upstream, settings, plan_ground(store, upstream, settings))
    index = load_transition_index(store, marker)
    left, right, third, fourth = index.find()
    assert left.call_id == right.call_id and left.state_id == right.state_id
    assert (left.action_index, right.action_index) == (0, 1)
    assert third.request_id != left.request_id
    assert [t.request_ordinal for t in index.find(conversation_id=left.conversation_id)] == [
        1,
        1,
        2,
        2,
    ]
    # Different state assignments split these two turns into separate families.
    assert left.family_id != third.family_id
    assert third.support == "uncertain" and third.operation_id is None
    assert left.operation_id and list(index.find(operation_id=left.operation_id)) == [left]
    assert list(index.find(tool_name="lookup")) == [left, third]
    assert list(index.find(family_id=third.family_id, conversation_id=left.conversation_id)) == [
        third,
        fourth,
    ]
    assert list(index.find(tool_name="status", request_id=third.request_id)) == [fourth]
    assert third.state_id != fourth.state_id
    assert "private-1" not in str(index.state(right.state_id).messages)
    assert "private-1" in str(index.state(third.state_id).messages)
    assert "private-2" not in str(index.state(third.state_id).messages)
    assert "private-2" in str(index.state(fourth.state_id).messages)
    with read_database_snapshot(index.path) as db:
        assert db.execute("SELECT count(DISTINCT tools) FROM states").fetchone()[0] == 1
        assert db.execute("SELECT count(state_profile_json) FROM requests").fetchone()[0] == 2
        assert db.execute("SELECT vocabulary_json FROM provenance").fetchone()[0]
    analysis = load_analysis(store, upstream)
    expected = [
        request
        for family in analysis.approved_families
        for request in analysis.family_evidence(family.family_id).requests
    ]
    assert len(expected) == 2
    for req in expected:
        actual = list(index.find(request_id=req.request_id))
        for step in actual:
            call = req.calls[step.call_index]
            assert index.state(step.initial_state_id) == req.input
            assert index.state(step.state_id) == call.input
            assert step.action == call.actions[step.action_index]


def test_incomplete_histories_and_unpaired_actions_are_retained(tmp_path: Path) -> None:
    """Keep missing observations distinct from observed JSON null in a diagnostic family."""
    store, ref = _observed_project(tmp_path)
    analysis = load_analysis(store, ref)
    (family,) = analysis.approved_families
    source = analysis.family_evidence(family.family_id)
    request = source.requests[0]
    call = request.calls[0]
    (action,) = call.actions
    null = action.model_copy(update={"result": None, "failed": False})
    unpaired = action.model_copy(
        update={
            "action_id": "action-missing",
            "observation_id": None,
            "result_span_id": None,
            "result": None,
            "name": "other",
            "failed": False,
        }
    )
    call = call.model_copy(update={"actions": (null, unpaired)})
    request = request.model_copy(update={"ordinal": 2, "calls": (call,)})
    family = family.model_copy(update={"members": (request.request_id,)})
    source = source.model_copy(update={"family": family, "requests": (request,)})
    options = GroundBinding(
        families=(FamilyRef(family_id=family.family_id, revision=family.revision),),
        simulator_model="general",
        model_revision=None,
        seed=0,
        review_mode="disabled",
        gateway_sha256=None,
    )
    with stage_index(store, "diagnostic") as writer:
        candidate = construct_family(source, options, index=writer)
        assert candidate.world is None
        index = writer.publish(
            store, ArtifactInput(artifact_id="ground", sha256="a" * 64), ref, None
        )
    first, second = index.find()
    assert first.support == second.support == "uncertain"
    assert first.operation_id is None and second.operation_id is None
    assert first.action.result is None and second.action.result is None
    assert first.action.observation_id and second.action.observation_id is None
    with read_database_snapshot(index.path) as db:
        assert [
            r[0] for r in db.execute("SELECT observation_json FROM actions ORDER BY action_index")
        ] == ["null", None]


def test_review_holdout_and_failed_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Failed review dispatch publishes no cache. Successful review preserves held-out rows."""
    store, ref = _observed_project(tmp_path)
    settings = GroundInput(compiler_model=None, review_mode="blocking", gateway=gateway_settings())
    plan = plan_ground(store, ref, settings)
    folder = store.paths.runtime_directory / "build-ground" / plan.output_id
    monkeypatch.setenv(KEY_ENV, "fixture")
    failure = ScriptedJsonTransport(
        [JsonHttpResponse(status_code=400, body={}, known_unbilled=True), _response()]
    )
    with pytest.raises(GatewayCallError):
        execute_ground(store, ref, settings, plan, transport=failure)
    assert not (folder / "transitions.db").exists()
    marker = execute_ground(
        store,
        ref,
        settings,
        plan_ground(store, ref, settings),
        transport=ScriptedJsonTransport([_response(), _response()]),
    )
    rows = list(load_transition_index(store, marker).find())
    assert len(rows) == 4
    assert len({r.leakage_group_id for r in rows if r.held_out}) == 1
    assert sum(r.held_out for r in rows) == 2


def test_index_reopens_without_rescanning_the_corpus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A verified database must be usable without loading every upstream artifact again."""
    store, ref = _observed_project(tmp_path)
    options = GroundInput(compiler_model=None)
    marker = execute_ground(store, ref, options, plan_ground(store, ref, options))
    read = store.artifacts.read

    def only_marker(artifact_id: str) -> StoredArtifact:
        """Check the exact handoff but reject redundant reads of its dependencies."""
        assert artifact_id == marker.artifact_id
        return read(artifact_id)

    monkeypatch.setattr(store.artifacts, "read", only_marker)
    assert len(list(load_transition_index(store, marker).find())) == 4
