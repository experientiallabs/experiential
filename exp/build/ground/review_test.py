"""Exercise metered, resumable, exact-case simulator review with local gateway replies."""

import json
from collections.abc import Mapping
from pathlib import Path
from threading import Barrier

import pytest

from exp.build.analyze.service import execute_analyze, plan_analyze
from exp.build.analyze.tests.support import KEY_ENV, FixtureGateway, fixed_input, settings, tool
from exp.build.base.contracts import DEFAULT_CHAT_MODEL
from exp.build.ground.contracts import GroundInput, ReplayFailure
from exp.build.ground.service import (
    execute_ground,
    load_ground_diagnostics,
    load_grounding,
    plan_ground,
)
from exp.build.prepare.service_test import conversation, execute, source_file
from exp.common.core.artifacts import ArtifactInput, JsonObject
from exp.common.project import ProjectStore
from exp.runtime.models.gateway import GatewayCallError, GatewayOutcomeUnknown
from exp.runtime.transport.contracts import JsonHttpResponse, ProviderTransportError
from exp.runtime.transport.scripted import ScriptedJsonTransport


def _observed_project(path: Path) -> tuple[ProjectStore, ArtifactInput]:
    """Provide complete replay coverage of a declared tool with two recorded calls."""
    rows = []
    for n in range(2):
        row = conversation(str(n))
        messages = row["messages"]
        assert isinstance(messages, list)
        messages[0] = {"role": "user", "content": f"Inspect order {n}"}
        row["tools"] = [tool()]
        rows.append(row)
    store, ref = execute(path / "root", source_file(path, rows))
    config = fixed_input()
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv(KEY_ENV, "fixture")
        return store, execute_analyze(
            store, ref, config, plan_analyze(store, ref, config), transport=FixtureGateway()
        )


def _response(text: str = "failed lookup") -> JsonHttpResponse:
    """Produce one bounded independent replay of the fixture's completed exchange."""
    content = json.dumps(
        {
            "observations": [{"result": text, "failed": True}],
        }
    )
    return JsonHttpResponse(
        status_code=200,
        body={
            "model": DEFAULT_CHAT_MODEL,
            "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 400, "completion_tokens": 35},
        },
    )


def test_exact_repeated_probe_and_reuse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Charge two actual requests, respect pins and reuse reviewed evidence across policies."""
    store, ref = _observed_project(tmp_path)
    options = GroundInput(compiler_model=None, review_mode="blocking", gateway=settings(), seed=11)
    monkeypatch.delenv(KEY_ENV, raising=False)
    preview = plan_ground(store, ref, options)
    assert preview.estimated_cost_usd > 0
    assert 0 < preview.expected_cost_usd < preview.upper_bound_usd == preview.estimated_cost_usd
    limited = plan_ground(store, ref, options.model_copy(update={"max_usd": 0.000001}))
    assert limited.upper_bound_usd == preview.upper_bound_usd
    assert limited.expected_cost_usd == preview.expected_cost_usd
    assert limited.estimated_cost_usd == limited.ceiling_usd == 0.000001
    assert preview.selection[0].calls == 2
    monkeypatch.setenv(KEY_ENV, "fixture")
    http = ScriptedJsonTransport([_response(), _response()])
    checkpoint = execute_ground(store, ref, options, preview, transport=http)
    assert len(http.requests) == 2
    assert "failed lookup" not in str(http.requests[0].payload)
    assert http.requests[0].payload == http.requests[1].payload
    assert http.requests[0].payload["seed"] == 11
    assert http.requests[0].payload["reasoning_effort"] == "low"
    assert "temperature" not in http.requests[0].payload
    assert http.requests[0].payload["max_completion_tokens"] == 8192
    reader = load_grounding(store, checkpoint)
    (world,) = reader.usable_environments
    review = reader.review(world.family_ref)
    assert review.status == "pass"
    (probe,) = review.probes
    (op,) = reader.environment(world).operations
    assert probe.group_id != op.patterns[0].example.group_id
    assert 0 < reader.report.spent_usd <= preview.ceiling_usd
    assert reader.report.family_spend_usd[world.family_id] == pytest.approx(reader.report.spent_usd)
    assert reader.report.other_spend_usd == 0
    assert reader.environment(world).simulator.model_revision == "chat-rev"
    monkeypatch.delenv(KEY_ENV)
    other = options.model_copy(update={"review_mode": "advisory"})
    reused = plan_ground(store, ref, other)
    assert reused.estimated_cost_usd == 0
    assert reused.expected_cost_usd == reused.upper_bound_usd == 0
    clone = load_grounding(store, execute_ground(store, ref, other, reused))
    assert clone.usable_environments == reader.usable_environments
    assert clone.set_ref != reader.set_ref and clone.report.reused_calls == 2


def test_replay_probes_overlap_and_keep_individual_charges(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run both independent fidelity probes together and attribute each receipt."""
    store, ref = _observed_project(tmp_path)
    options = GroundInput(compiler_model=None, review_mode="blocking", gateway=settings())
    monkeypatch.setenv(KEY_ENV, "fixture")
    barrier = Barrier(2)

    class ConcurrentTransport(ScriptedJsonTransport):
        """Require two requests to arrive before either returns."""

        def post(
            self,
            url: str,
            *,
            headers: Mapping[str, str],
            payload: JsonObject,
            timeout_seconds: float,
        ) -> JsonHttpResponse:
            """Hold each wire until the other probe is in flight."""
            barrier.wait(timeout=5)
            return super().post(
                url, headers=headers, payload=payload, timeout_seconds=timeout_seconds
            )

    transport = ConcurrentTransport([_response(), _response()])
    result = execute_ground(
        store, ref, options, plan_ground(store, ref, options), transport=transport
    )
    report = load_grounding(store, result).report
    assert report.spent_usd > 0
    assert sum(report.family_spend_usd.values()) == pytest.approx(report.spent_usd)


def test_advisory_preserves_warnings_but_blocking_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A nondeterministic reply excludes a world only in blocking mode."""
    store, ref = _observed_project(tmp_path)
    monkeypatch.setenv(KEY_ENV, "fixture")
    options = GroundInput(compiler_model=None, review_mode="advisory", gateway=settings())
    http = ScriptedJsonTransport([_response(), _response("Try later")])
    checkpoint = execute_ground(
        store, ref, options, plan_ground(store, ref, options), transport=http
    )
    snapshot = load_grounding(store, checkpoint)
    (family,) = snapshot.outcomes
    assert family.reason == "repeatability_mismatch" and family.review_status == "fail"
    assert family.status == "usable"
    forced = options.model_copy(update={"review_mode": "blocking"})
    before = store.artifacts.list_ids()
    plan = plan_ground(store, ref, forced)
    with pytest.raises(ValueError, match="No usable grounded"):
        execute_ground(store, ref, forced, plan)
    report = load_ground_diagnostics(store, plan.output_id)
    assert report.usable == 0 and report.excluded == 1
    assert report.spent_usd == 0 and report.reused_calls == 2
    assert store.artifacts.list_ids() == before


def test_resume_only_unpaid_probe_and_block_unknown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Preserve prior receipts and the original budget after a known unbilled refusal."""
    store, ref = _observed_project(tmp_path)
    monkeypatch.setenv(KEY_ENV, "fixture")
    options = GroundInput(compiler_model=None, review_mode="advisory", gateway=settings())
    preview = plan_ground(store, ref, options)
    refused = JsonHttpResponse(status_code=400, body={}, known_unbilled=True)
    http = ScriptedJsonTransport([_response(), refused])
    with pytest.raises(GatewayCallError):
        execute_ground(store, ref, options, preview, transport=http)
    resume = plan_ground(store, ref, options)
    assert resume.selection[0].calls == 1
    assert resume.expected_cost_usd == pytest.approx(preview.expected_cost_usd / 2)
    assert resume.accounted_usd > 0 and resume.ceiling_usd <= preview.ceiling_usd
    uncertain = ScriptedJsonTransport([ProviderTransportError("ambiguous")])
    with pytest.raises(GatewayOutcomeUnknown):
        execute_ground(store, ref, options, resume, transport=uncertain)
    assert len(uncertain.requests) == 1
    with pytest.raises(ValueError, match="Reconcile"):
        plan_ground(store, ref, options)


@pytest.mark.parametrize(
    ("kind", "reason"),
    [
        ("length", "completion_limit"),
        ("missing", "invalid_response"),
        ("malformed", "invalid_response"),
        ("rejected", "response_rejected"),
    ],
)
def test_settled_probe_failure_is_inconclusive_and_never_repurchased(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, reason: str
) -> None:
    """Retain metered diagnostics, keep advisory worlds and exclude them in strict mode."""
    store, ref = _observed_project(tmp_path)
    monkeypatch.setenv(KEY_ENV, "fixture")
    options = GroundInput(compiler_model=None, review_mode="advisory", gateway=settings())
    bad = _response()
    if kind == "length":
        bad.body["choices"] = [{"message": {"content": ""}, "finish_reason": "length"}]
        bad.body["usage"] = {
            "prompt_tokens": 400,
            "completion_tokens": 8192,
            "completion_tokens_details": {"reasoning_tokens": 8192},
        }
    elif kind == "missing":
        bad.body["choices"] = []
    elif kind == "malformed":
        bad.body["choices"] = [{"message": {"content": "invalid-canary"}, "finish_reason": "stop"}]
    else:
        bad.body["api_key"] = "rejected-canary"
    wire = ScriptedJsonTransport([bad, _response()])
    plan = plan_ground(store, ref, options)
    checkpoint = execute_ground(store, ref, options, plan, transport=wire)
    snapshot = load_grounding(store, checkpoint)
    (outcome,) = snapshot.outcomes
    assert outcome.status == "usable" and outcome.review_status == "inconclusive"
    assert outcome.reason == f"replay_{reason}"
    (failure,) = (r for r in outcome.review.replays if isinstance(r, ReplayFailure))
    assert failure.failure == reason and failure.count == 1
    assert "canary" not in outcome.review.model_dump_json()
    assert snapshot.report.spent_usd == pytest.approx(
        (800 + 2 * (35 + (8192 if kind == "length" else 35))) / 1e6
    )
    assert snapshot.report.other_spend_usd == 0
    assert len(wire.requests) == 2
    monkeypatch.delenv(KEY_ENV)
    blocking = options.model_copy(update={"review_mode": "blocking"})
    reused = plan_ground(store, ref, blocking)
    assert not reused.selection[0].calls
    with pytest.raises(ValueError, match="No usable grounded"):
        execute_ground(store, ref, blocking, reused)
    report = load_ground_diagnostics(store, reused.output_id)
    assert report.excluded == 1 and report.reused_calls == 2 and report.spent_usd == 0


def test_custom_alias_keeps_its_sampling_and_answer_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Non-default aliases need no reasoning controls to review an observation."""
    store, ref = _observed_project(tmp_path)
    gateway = settings()
    gateway.models["custom"] = gateway.models.pop(DEFAULT_CHAT_MODEL)
    options = GroundInput(
        compiler_model=None, simulator_model="custom", review_mode="advisory", gateway=gateway
    )
    monkeypatch.setenv(KEY_ENV, "fixture")
    reply = _response()
    reply.body["model"] = "custom"
    wire = ScriptedJsonTransport([reply, reply])
    execute_ground(store, ref, options, plan_ground(store, ref, options), transport=wire)
    for request in wire.requests:
        assert request.payload["temperature"] == 0
        assert "reasoning_effort" not in request.payload
        assert request.payload["max_completion_tokens"] == 512
