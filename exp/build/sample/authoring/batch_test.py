"""Verify paid authoring through the public stages, including recovery and transfer."""

from dataclasses import replace
from pathlib import Path

import pytest

from exp.build.analyze.service import execute_analyze, plan_analyze
from exp.build.analyze.tests.support import (
    KEY_ENV,
    FixtureGateway,
    analyzed_project,
    fixed_input,
    settings,
    tool,
)
from exp.build.base.contracts import DEFAULT_CHAT_MODEL, BuildStage
from exp.build.bundle import read_build_bundle, write_build_bundle
from exp.build.ground.contracts import GroundInput
from exp.build.ground.service import execute_ground, plan_ground
from exp.build.prepare.service_test import execute, source_file
from exp.build.sample.authoring.batch import estimate
from exp.build.sample.authoring.contracts import Authoring, Decision
from exp.build.sample.authoring.contracts_test import proposal
from exp.build.sample.contracts import SampleInput
from exp.build.sample.service import _prepare, execute_sample, load_sample, load_suite, plan_sample
from exp.common.core.artifacts import ArtifactInput, JsonObject
from exp.common.project import ProjectStore
from exp.runtime.models.gateway import GatewayCallError
from exp.runtime.transport.contracts import JsonHttpResponse
from exp.runtime.transport.scripted import ScriptedJsonTransport


def response(value: Decision | str) -> JsonHttpResponse:
    """Return a completed metered response from the configured alias."""
    return JsonHttpResponse(
        status_code=200,
        body={
            "model": DEFAULT_CHAT_MODEL,
            "choices": [
                {
                    "message": {
                        "content": value if isinstance(value, str) else value.model_dump_json()
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20},
        },
    )


def project(tmp_path: Path) -> tuple[ProjectStore, ArtifactInput, SampleInput]:
    """Build a verified two-member world with a private transition index."""
    store, ref = analyzed_project(tmp_path)
    config = GroundInput(compiler_model=None)
    ground = execute_ground(store, ref, config, plan_ground(store, ref, config))
    return (
        store,
        ground,
        SampleInput(
            limit=1,
            max_attempts=2,
            gateway=settings(),
            authoring=Authoring(max_output_tokens=2048),
        ),
    )


def test_backfill_repair_and_offline_transfer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reuse private receipts, count repairs and refuse a stale preview before dispatch."""
    store, ref, inputs = project(tmp_path)
    monkeypatch.delenv(KEY_ENV, raising=False)
    before = store.artifacts.list_ids()
    plan = plan_sample(store, ref, inputs)
    assert plan.calls == 4 and plan.estimated_cost_usd > 0 and store.artifacts.list_ids() == before
    rejection = Decision(rejection="ungradable", reason="Cannot establish policy.", task=None)
    http = ScriptedJsonTransport(
        [response(rejection), response("bad untrusted output"), response(proposal())]
    )
    monkeypatch.setenv(KEY_ENV, "fixture")
    with pytest.raises(ValueError, match="preview changed"):
        execute_sample(
            store, ref, inputs.model_copy(update={"max_usd": 0.01}), plan, transport=http
        )
    assert not http.requests
    pin = execute_sample(store, ref, inputs, plan, transport=http)
    assert len(http.requests) == 3
    final = str(http.requests[-1].payload)
    assert "json_schema" in final and "bad untrusted output" not in final
    monkeypatch.delenv(KEY_ENV)
    output = load_sample(store, pin)
    assert output.authored and len(output.authored.tasks) == 1
    report = output.authored.report
    assert report.calls == 3 and report.rejected == {"ungradable": 1}
    assert report.spent_usd == pytest.approx(0.00042)
    suite = load_suite(store, pin)
    task = suite.resolve(suite.task_refs[0])
    (first,) = output.selection.candidates
    rejected, replacement = output.authored.receipts
    assert rejected.request_id == first.request_id
    assert task.origin.request_id == replacement.request_id != first.request_id
    assert output.authored.tasks[0].environment.family_id == first.environment.family_id
    assert task.actor.request == task.simulation.goal
    assert "unrelated orders" not in task.actor.model_dump_json()
    task.actor.messages[0].clear()
    assert suite.resolve(task.ref).actor.messages[0]
    again = plan_sample(store, ref, inputs)
    assert not again.calls and not again.estimated_cost_usd
    assert execute_sample(store, ref, inputs, again) == pin
    bundle = tmp_path / "private.json"
    write_build_bundle(store, BuildStage.SAMPLE, pin, bundle)
    other = ProjectStore(tmp_path / "other", "restored")
    read_build_bundle(bundle, BuildStage.SAMPLE, destination=other)
    assert load_sample(other, pin) == output
    assert not list(other.paths.runtime_directory.rglob("transitions.db"))


def test_refusal_resumes_only_missing_candidate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Partial failures keep paid decisions, including terminal semantic rejections."""
    store, ref, inputs = project(tmp_path)
    monkeypatch.setenv(KEY_ENV, "fixture")
    http = ScriptedJsonTransport(
        [
            response(
                Decision(
                    rejection="ambiguous_objective",
                    reason="No supported interpretation.",
                    task=None,
                )
            ),
            JsonHttpResponse(status_code=400, body={}, known_unbilled=True),
        ]
    )
    with pytest.raises(GatewayCallError):
        execute_sample(store, ref, inputs, plan_sample(store, ref, inputs), transport=http)
    plan = plan_sample(store, ref, inputs)
    assert plan.calls == 2 and plan.accounted_usd > 0
    next_http = ScriptedJsonTransport([response(proposal())])
    saved = execute_sample(store, ref, inputs, plan, transport=next_http)
    assert len(next_http.requests) == 1 and len(load_suite(store, saved).task_refs) == 1


@pytest.mark.parametrize("maximum", [3, 4])
def test_replacements_respect_family_slots_and_cached_successes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, maximum: int
) -> None:
    """One rejected task must not trigger another call in a family that already succeeded."""
    rows: list[JsonObject] = [
        {
            "id": f"{name}-{i}",
            "tools": [tool(name)],
            "messages": [{"role": "user", "content": f"Please {name} order {i}."}],
        }
        for name in ("lookup", "refund")
        for i in range(2)
    ]
    store, prep = execute(tmp_path / "root", source_file(tmp_path, rows))
    monkeypatch.setenv(KEY_ENV, "fixture")
    analysis = fixed_input()
    source = execute_analyze(
        store, prep, analysis, plan_analyze(store, prep, analysis), transport=FixtureGateway()
    )
    ground = GroundInput(compiler_model=None)
    ref = execute_ground(store, source, ground, plan_ground(store, source, ground))
    inputs = SampleInput(gateway=settings(), max_attempts=maximum, required_count=2)
    work = _prepare(store, ref, inputs)
    plan = work.preview
    assert plan.report.selected == 2 and plan.report.shortfall == 0
    assert plan.calls == 2 * maximum
    if maximum == 3:
        # The two initial exclusions consume two of three attempts. Only one
        # replacement can be attempted, even with two families needing one.
        batch = work.generation
        assert batch and len(batch.packets) == 4
        exclusion = Decision(rejection="context_limit", reason="Does not fit.", task=None)
        first, second, third, fourth = batch.packets
        preview = estimate(
            store,
            inputs,
            replace(
                batch,
                packets=(
                    replace(first, exclusion=exclusion),
                    replace(second, exclusion=exclusion),
                    third,
                    fourth,
                ),
            ),
            plan,
        )
        assert preview.calls == 2
        assert preview.estimated_cost_usd == pytest.approx(plan.estimated_cost_usd / 3)
        # Conversely a success in the first family may skip a free third
        # packet and expose a paid fourth one in the other family.
        possible = estimate(
            store,
            inputs,
            replace(batch, packets=(first, second, replace(third, exclusion=exclusion), fourth)),
            plan,
        )
        assert possible.calls == 6
    rejection = Decision(rejection="ungradable", reason="Missing order details.", task=None)
    http = ScriptedJsonTransport([response(rejection), response(proposal()), response(proposal())])
    saved = execute_sample(store, ref, inputs, plan, transport=http)
    result = load_sample(store, saved)
    assert len(http.requests) == 3
    assert result.authored and len(result.authored.receipts) == 3
    assert len({t.environment.family_id for t in result.authored.tasks}) == 2
    assert len(result.selection.candidates) == 2
    assert result.authored.report.rejected == {"ungradable": 1}
    monkeypatch.delenv(KEY_ENV)
    changed = inputs.model_copy(update={"required_count": None})
    reuse = plan_sample(store, ref, changed)
    assert not reuse.checkpoint and reuse.calls == 0 and reuse.estimated_cost_usd == 0
    cached = load_sample(store, execute_sample(store, ref, changed, reuse))
    assert cached.authored and cached.authored.tasks == result.authored.tasks
    assert cached.authored.report.reused == 3


def test_large_author_ceiling_matches_billing_and_wire_on_repair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Meter the full reasoning budget on each attempt and expose persistent truncation."""
    store, ref, _ = project(tmp_path)
    gateway = settings()
    model = gateway.models[DEFAULT_CHAT_MODEL].model_copy(
        update={"context_tokens": 1048576, "max_output_tokens": 393216}
    )
    gateway.models[DEFAULT_CHAT_MODEL] = model
    inputs = SampleInput(gateway=gateway, max_attempts=2)
    plan = plan_sample(store, ref, inputs)
    assert plan.author_input_tokens == 524288 and plan.author_completion_tokens == 327680
    assert plan.author_reasoning_effort == "high" and plan.calls == 4
    assert plan.ceiling_usd == pytest.approx(4 * model.bound_usd(max_tokens=327680))
    cut = JsonHttpResponse(
        200,
        {
            "model": DEFAULT_CHAT_MODEL,
            "choices": [
                {"finish_reason": "length", "message": {"content": "incomplete private JSON"}}
            ],
            "usage": {"prompt_tokens": 100, "completion_tokens": 327680},
        },
    )
    http = ScriptedJsonTransport([cut, cut, response(proposal())])
    monkeypatch.setenv(KEY_ENV, "fixture")
    result = load_sample(store, execute_sample(store, ref, inputs, plan, transport=http))
    assert result.authored and result.authored.report.rejected == {"completion_limit": 1}
    assert result.authored.report.calls == 3 and len(http.requests) == 3
    assert all(req.payload["max_completion_tokens"] == 327680 for req in http.requests)
    assert all(req.payload["reasoning_effort"] == "high" for req in http.requests)
    assert all(t > 1700 for t in http.timeouts)
    assert all("temperature" not in req.payload for req in http.requests)
    assert all("json_schema" in str(req.payload["response_format"]) for req in http.requests)
    assert "completion limit" in str(http.requests[1].payload["messages"])
    assert "incomplete private JSON" not in str(http.requests[1].payload)


def test_explicit_authoring_settings_survive_gateway_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep a smaller cap, explicit timeout and a request to turn reasoning off."""
    store, ref, _ = project(tmp_path)
    gateway = settings().model_copy(update={"timeout_seconds": 60.0})
    inputs = SampleInput(
        gateway=gateway,
        authoring=Authoring(
            max_input_tokens=10000, max_output_tokens=3000, reasoning_effort="none", max_repairs=0
        ),
    )
    plan = plan_sample(store, ref, inputs)
    assert (plan.author_input_tokens, plan.author_completion_tokens) == (10000, 3000)
    http = ScriptedJsonTransport([response(proposal())])
    monkeypatch.setenv(KEY_ENV, "fixture")
    execute_sample(store, ref, inputs, plan, transport=http)
    (request,) = http.requests
    assert request.payload["temperature"] == 0
    assert request.payload["reasoning_effort"] == "none"
    assert request.payload["max_completion_tokens"] == 3000
    assert 0 < http.timeouts[0] <= 60


def test_reasoning_only_exhaustion_does_not_pay_for_a_second_long_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Record a distinct cutoff and only attempt the authorized replacement."""
    store, ref, _ = project(tmp_path)
    gateway = settings()
    gateway.models[DEFAULT_CHAT_MODEL] = gateway.models[DEFAULT_CHAT_MODEL].model_copy(
        update={"context_tokens": 1048576, "max_output_tokens": 393216}
    )
    inputs = SampleInput(gateway=gateway, max_attempts=2)
    plan = plan_sample(store, ref, inputs)
    limit = plan.author_completion_tokens
    cut = JsonHttpResponse(
        200,
        {
            "model": DEFAULT_CHAT_MODEL,
            "choices": [{"finish_reason": "length", "message": {"content": None}}],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": limit,
                "completion_tokens_details": {"reasoning_tokens": limit},
            },
        },
    )
    http = ScriptedJsonTransport([cut, response(proposal())])
    monkeypatch.setenv(KEY_ENV, "fixture")
    result = load_sample(store, execute_sample(store, ref, inputs, plan, transport=http))
    assert result.authored and result.authored.report.calls == 2
    assert result.authored.report.rejected == {"completion_limit": 1}
    assert result.authored.receipts[0].calls == 1
    assert result.authored.receipts[0].charged_usd == pytest.approx(0.65546)
    assert isinstance(result.authored.receipts[1].decision, Decision)
    assert result.authored.receipts[1].decision.task


def test_refused_repair_does_not_restart_paid_attempts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A refused repair retries the same prompt and leaves the next candidate its budget."""
    store, ref, inputs = project(tmp_path)
    monkeypatch.setenv(KEY_ENV, "fixture")
    refusal = JsonHttpResponse(status_code=429, body={}, known_unbilled=True)
    http = ScriptedJsonTransport([response("bad"), refusal, response("bad"), response(proposal())])
    result = load_sample(
        store, execute_sample(store, ref, inputs, plan_sample(store, ref, inputs), transport=http)
    )
    assert http.requests[1].payload == http.requests[2].payload
    assert result.authored and result.authored.report.calls == 3
    assert [r.calls for r in result.authored.receipts] == [2, 1]
    assert sum(r.charged_usd for r in result.authored.receipts) == pytest.approx(
        result.authored.report.spent_usd
    )


def test_paid_unusable_completion_consumes_attempt_before_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A paid filtered response counts once even if its repair is refused and resumed."""
    store, ref, inputs = project(tmp_path)
    monkeypatch.setenv(KEY_ENV, "fixture")
    filtered = JsonHttpResponse(
        status_code=200,
        body={
            **response("discard").body,
            "choices": [{"finish_reason": "content_filter", "message": {"content": None}}],
        },
    )
    refused = JsonHttpResponse(status_code=429, body={}, known_unbilled=True)
    http = ScriptedJsonTransport([filtered, refused, response(proposal())])
    pin = execute_sample(store, ref, inputs, plan_sample(store, ref, inputs), transport=http)
    assert len(http.requests) == 3 and http.requests[1].payload == http.requests[2].payload
    assert http.requests[0].payload != http.requests[1].payload
    result = load_sample(store, pin)
    assert result.authored
    (receipt,) = result.authored.receipts
    assert receipt.calls == 2 and receipt.charged_usd == pytest.approx(
        result.authored.report.spent_usd
    )
    assert plan_sample(store, ref, inputs).calls == 0
