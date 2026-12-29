"""End-to-end paid compiler behavior, review integration and checkpoint verification."""

import json
from pathlib import Path

import pytest

from exp.build.analyze.artifacts import load_analysis
from exp.build.analyze.service import execute_analyze, plan_analyze
from exp.build.analyze.tests.support import (
    KEY_ENV,
    StateGateway,
    analyzed_project,
    prepared_project,
    settings,
    state_input,
)
from exp.build.base.contracts import DEFAULT_CHAT_MODEL, BuildStage
from exp.build.base.publication import load_result
from exp.build.bundle import read_build_bundle, write_build_bundle
from exp.build.ground.contracts import EnvironmentSet, GroundInput
from exp.build.ground.reader import GroundingSnapshot, set_reference
from exp.build.ground.review_test import _observed_project, _response
from exp.build.ground.service import (
    execute_ground,
    load_ground_diagnostics,
    load_grounding,
    plan_ground,
)
from exp.build.ground.world.context import instructions
from exp.build.ground.world.contracts_test import proposal
from exp.common.project import ProjectStore
from exp.common.project.records import ProjectRecordError, ProjectRecords
from exp.runtime.models.gateway import GatewayCallError, GatewayOutcomeUnknown
from exp.runtime.transport.contracts import JsonHttpResponse, ProviderTransportError
from exp.runtime.transport.scripted import ScriptedJsonTransport


def response(*, revised: bool = False, malformed: bool = False) -> JsonHttpResponse:
    """Supply a complete generation with a distinct revision and explicit usage."""
    data = proposal()
    if malformed:
        components = data["components"]
        assert isinstance(components, list) and isinstance(components[0], dict)
        del components[0]["basis"], components[0]["ops"]
        components[0]["when"] = "Rejected condition that must never reach a repair."
    if revised:
        data["scope"] = "Account access with private session state."
    return JsonHttpResponse(
        status_code=200,
        body={
            "model": DEFAULT_CHAT_MODEL,
            "choices": [
                {
                    "message": {"content": json.dumps(data)},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 150, "completion_tokens": 200},
        },
    )


def test_paid_model_is_in_private_prompt_and_reused_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify forecasting, phase separation, repair metering and credential-free publication."""
    store, ref = analyzed_project(tmp_path)
    gateway = settings()
    gateway.models[DEFAULT_CHAT_MODEL] = gateway.models[DEFAULT_CHAT_MODEL].model_copy(
        update={"context_tokens": 1048576, "max_output_tokens": 393216}
    )
    options = GroundInput(gateway=gateway, compiler_reasoning_effort="high")
    monkeypatch.delenv(KEY_ENV, raising=False)
    preview = plan_ground(store, ref, options)
    assert preview.selection[0].compiler_calls == preview.selection[0].calls == 2
    assert 0 < preview.expected_cost_usd < preview.upper_bound_usd
    http = ScriptedJsonTransport([response(malformed=True), response(), response(revised=True)])
    monkeypatch.setenv(KEY_ENV, "test")
    result = execute_ground(store, ref, options, preview, transport=http)
    assert len(http.requests) == 3
    assert all(req.payload["reasoning_effort"] == "high" for req in http.requests)
    assert all(req.payload["max_completion_tokens"] == 327680 for req in http.requests)
    repair = str(http.requests[1].payload)
    assert "Check components" in repair
    assert "exactly these keys: text, basis, ops, name, kind" in repair
    assert "Rejected condition" not in repair
    assert "Refund my order" not in str(http.requests) and "Provide the number" not in str(
        http.requests
    )
    messages = http.requests[0].payload["messages"]
    assert isinstance(messages, list) and isinstance(messages[-1], dict)
    assert set(json.loads(str(messages[-1]["content"]))) == {"catalog"}
    assert "Customer accounts" in str(http.requests[-1].payload)
    monkeypatch.delenv(KEY_ENV)
    reader = load_grounding(store, result)
    (outcome,) = reader.outcomes
    assert outcome.compilation and outcome.environment
    assert outcome.compilation.model.scope in outcome.environment.simulator.system_prompt
    assert "Customer accounts" not in outcome.environment.simulator.system_prompt
    assert outcome.review.status == "skipped"
    assert reader.report.spent_usd == pytest.approx(0.00165)
    assert reader.report.other_spend_usd == pytest.approx(0.0)
    again = plan_ground(store, ref, options)
    assert again.checkpoint == result and not again.estimated_cost_usd
    assert execute_ground(store, ref, options, again) == result
    changed = plan_ground(
        store, ref, options.model_copy(update={"compiler_reasoning_effort": "low"})
    )
    assert changed.output_id != preview.output_id and changed.selection[0].compiler_calls == 2


def test_partial_compilation_resumes_and_reviews_the_revised_world(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed second pass leaves the first paid receipt reusable before held-out review."""
    store, ref = _observed_project(tmp_path)
    options = GroundInput(
        compiler_model=DEFAULT_CHAT_MODEL, review_mode="blocking", gateway=settings()
    )
    monkeypatch.setenv(KEY_ENV, "test")
    plan = plan_ground(store, ref, options)
    assert plan.selection[0].calls == 4 and plan.selection[0].compiler_calls == 2
    first = ScriptedJsonTransport(
        [response(), JsonHttpResponse(status_code=400, body={}, known_unbilled=True)]
    )
    with pytest.raises(GatewayCallError):
        execute_ground(store, ref, options, plan, transport=first)
    resume = plan_ground(store, ref, options)
    assert resume.selection[0].compiler_calls == 1 and resume.selection[0].calls == 3
    http = ScriptedJsonTransport([response(revised=True), _response(), _response()])
    completed = execute_ground(store, ref, options, resume, transport=http)
    messages = http.requests[0].payload["messages"]
    assert isinstance(messages, list) and len(messages) == 2
    assert plan.compiler_completion_tokens == 8192
    assert messages[0] == {
        "role": "system",
        "content": instructions(revision=True, target=8192 * 4 // 5),
    }
    assert http.requests[0].payload["max_completion_tokens"] == 8192
    assert "failed lookup" not in str(messages[1])
    assert "Inspect order" not in str(messages[1])
    assert all("Account access with private session" in str(r.payload) for r in http.requests[1:])
    reader = load_grounding(store, completed)
    assert reader.report.usable == 1 and reader.outcomes[0].review.status == "pass"
    monkeypatch.delenv(KEY_ENV)
    advisory = options.model_copy(update={"review_mode": "advisory"})
    next_plan = plan_ground(store, ref, advisory)
    assert next_plan.estimated_cost_usd == 0
    other = execute_ground(store, ref, advisory, next_plan)
    assert load_grounding(store, other).report.reused_calls == 4


def test_unknown_attempt_blocks_future_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Never claim a complete environment or auto-redial after an unknown charge."""
    store, ref = analyzed_project(tmp_path)
    options = GroundInput(gateway=settings())
    monkeypatch.setenv(KEY_ENV, "test")
    http = ScriptedJsonTransport([ProviderTransportError("outcome unknown")])
    with pytest.raises(GatewayOutcomeUnknown):
        execute_ground(store, ref, options, plan_ground(store, ref, options), transport=http)
    with pytest.raises(ValueError, match="Reconcile"):
        plan_ground(store, ref, options)
    assert len(http.requests) == 1


def test_compiled_context_survives_transfer_and_rejects_detached_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rebuild from the exact compiler input and checked result without a live gateway."""
    store, ref = analyzed_project(tmp_path)
    options = GroundInput(gateway=settings())
    monkeypatch.setenv(KEY_ENV, "test")
    http = ScriptedJsonTransport([response(), response(revised=True)])
    saved = execute_ground(store, ref, options, plan_ground(store, ref, options), transport=http)
    monkeypatch.delenv(KEY_ENV)
    output = load_result(store, saved, BuildStage.GROUND, EnvironmentSet)
    (family,) = output.outcomes
    assert family.compilation
    wrong = family.compilation.model_copy(update={"evidence_sha256": "0" * 64})
    analysis = load_analysis(store, ref)
    for comp in (None, wrong):
        outcomes = (family.model_copy(update={"compilation": comp}),)
        changed = output.model_copy(
            update={"outcomes": outcomes, "set_ref": set_reference(ref, output.binding, outcomes)}
        )
        with pytest.raises(ValueError, match="compiler evidence"):
            GroundingSnapshot(saved, changed, analysis)
    path = tmp_path / "ground.json"
    write_build_bundle(store, BuildStage.GROUND, saved, path)
    store.paths.root.rename(tmp_path / "offline")
    destination = ProjectStore(tmp_path / "restore", "demo")
    assert (
        read_build_bundle(path, BuildStage.GROUND, destination=destination, expected=saved) == saved
    )
    assert load_grounding(destination, saved).outcomes == output.outcomes


@pytest.mark.parametrize("revision", [False, True])
def test_compiler_rejects_invalid_outputs_without_publishing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, revision: bool
) -> None:
    """Charge failed passes once and retain diagnostics if no usable family remains."""
    store, ref = analyzed_project(tmp_path)
    options = GroundInput(gateway=settings())
    monkeypatch.setenv(KEY_ENV, "test")
    initial = [response()] if revision else []
    http = ScriptedJsonTransport([*initial, response(malformed=True), response(malformed=True)])
    plan = plan_ground(store, ref, options)
    with pytest.raises(ValueError, match="No usable grounded environments"):
        execute_ground(store, ref, options, plan, transport=http)
    assert len(http.requests) == 2 + int(revision)
    assert not store.artifacts.list_ids(artifact_type="build-ground-result")
    report = load_ground_diagnostics(store, plan.output_id)
    assert report.excluded == 1 and report.usable == 0
    assert report.reviews == {plan.selection[0].family_ref.family_id: "compiler_failed"}
    expected = pytest.approx(0.00055 * len(http.requests))
    assert report.spent_usd == expected
    assert report.family_spend_usd[plan.selection[0].family_ref.family_id] == expected
    assert report.other_spend_usd == pytest.approx(0.0)
    monkeypatch.delenv(KEY_ENV)
    resume = plan_ground(store, ref, options)
    assert resume.accounted_usd == expected
    assert resume.selection[0].calls == resume.estimated_cost_usd == 0
    with pytest.raises(ValueError, match="No usable grounded environments"):
        execute_ground(store, ref, options, resume, transport=http)
    assert load_ground_diagnostics(store, plan.output_id) == report
    assert len(http.requests) == 2 + int(revision)
    assert plan_ground(store, ref, options.model_copy(update={"seed": 42})).selection[0].calls == 2
    ledger = store.paths.runtime_directory / "build-ground" / plan.output_id
    ledger.rename(tmp_path / "detached")
    with pytest.raises(ValueError, match="Missing grounding spend ledger"):
        plan_ground(store, ref, options)


def test_transient_revision_refusal_does_not_redraft(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Retry the second pass under the same authorization and charge the draft once."""
    store, ref = analyzed_project(tmp_path)
    options = GroundInput(gateway=settings())
    monkeypatch.setenv(KEY_ENV, "test")
    http = ScriptedJsonTransport(
        [
            response(),
            JsonHttpResponse(status_code=429, body={}, known_unbilled=True),
            response(revised=True),
        ]
    )
    result = execute_ground(store, ref, options, plan_ground(store, ref, options), transport=http)
    assert len(http.requests) == 3
    assert http.requests[1].payload == http.requests[2].payload
    assert "Customer accounts" in str(http.requests[2].payload)
    reader = load_grounding(store, result)
    assert reader.report.spent_usd == pytest.approx(0.0011)
    assert reader.report.other_spend_usd == pytest.approx(0)


def test_state_vocabulary_guides_both_passes_without_becoming_runtime_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Consume frozen profiles with an uncertainty band and keep their metadata private."""
    store, upstream = prepared_project(tmp_path)
    monkeypatch.setenv(KEY_ENV, "fixture")
    inputs = state_input().model_copy(update={"state_ambiguity": (0.4, 0.6)})
    ref = execute_analyze(
        store, upstream, inputs, plan_analyze(store, upstream, inputs), transport=StateGateway()
    )
    reader = load_analysis(store, ref)
    bank = reader.state_vocabulary
    assert bank
    (family,) = reader.approved_families
    summary = reader.family_state(family.family_id)
    assert summary and summary.scored == 2
    options = GroundInput(gateway=settings())
    http = ScriptedJsonTransport([response(), response(revised=True)])
    result = execute_ground(store, ref, options, plan_ground(store, ref, options), transport=http)
    assert len(http.requests) == 2
    for request in http.requests:
        messages = request.payload["messages"]
        assert isinstance(messages, list) and isinstance(messages[-1], dict)
        data = json.loads(str(messages[-1]["content"]))
        assert data["state"] == {
            "scored": 2,
            "missing": 0,
            "components": [
                [q.component_id, q.definition, row.positive, row.negative, row.unknown]
                for q, row in zip(bank.components, summary.components, strict=True)
            ],
        }
    output = load_grounding(store, result)
    (env,) = output.usable_environments
    world = output.environment(env)
    assert world.state == ("Accounts", "Sessions")
    assert all(q.definition not in world.simulator.system_prompt for q in bank.components)
    assert len(output.sampling_evidence(env).requests) == 2


def test_truncated_compilation_gets_one_metered_repair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An explicitly truncated completion gets one shorter repair without leaking its text."""
    store, ref = analyzed_project(tmp_path)
    gateway = settings()
    model = gateway.models[DEFAULT_CHAT_MODEL].model_copy(
        update={"context_tokens": 1048576, "max_output_tokens": 393216}
    )
    gateway.models[DEFAULT_CHAT_MODEL] = model
    options = GroundInput(gateway=gateway)
    monkeypatch.setenv(KEY_ENV, "test")
    plan = plan_ground(store, ref, options)
    assert plan.compiler_reasoning_effort == "low" and plan.compiler_completion_tokens == 32768
    assert plan.ceiling_usd == pytest.approx(4 * model.bound_usd(max_tokens=32768))
    cutoff = JsonHttpResponse(
        200,
        {
            "model": DEFAULT_CHAT_MODEL,
            "choices": [{"finish_reason": "length", "message": {"content": "do not repeat me"}}],
            "usage": {"prompt_tokens": 150, "completion_tokens": 200},
        },
    )
    http = ScriptedJsonTransport([cutoff, response(), response(revised=True)])
    completed = execute_ground(store, ref, options, plan, transport=http)
    assert len(http.requests) == 3
    assert "do not repeat me" not in str(http.requests[1].payload)
    assert "6000 tokens" in str(http.requests[1].payload)
    other = options.model_copy(
        update={"seed": 89, "gateway": gateway.model_copy(update={"timeout_seconds": 60.0})}
    )
    retry = ScriptedJsonTransport([cutoff, cutoff, response()])
    with pytest.raises(ValueError, match="No usable grounded environments"):
        execute_ground(store, ref, other, plan_ground(store, ref, other), transport=retry)
    assert len(retry.requests) == 2
    assert all(0 < timeout <= 60 for timeout in retry.timeouts)
    assert plan_ground(store, ref, other).accounted_usd == pytest.approx(0.0011)
    assert all(r.payload["reasoning_effort"] == "low" for r in http.requests)
    assert all(r.payload["max_completion_tokens"] == 32768 for r in http.requests)
    assert all("temperature" not in r.payload for r in http.requests)
    assert all(timeout > 1700 for timeout in http.timeouts)
    assert gateway.models[DEFAULT_CHAT_MODEL].max_output_tokens == 393216
    assert load_grounding(store, completed).report.spent_usd == pytest.approx(0.00165)


def test_paid_discard_repairs_once_without_replaying_sensitive_content(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only a settled, durably rejected completion may spend the reserved repair."""
    store, ref = analyzed_project(tmp_path)
    options = GroundInput(gateway=settings(), compiler_reasoning_effort="high")
    monkeypatch.setenv(KEY_ENV, "test")
    blocked = JsonHttpResponse(
        200,
        {
            "model": DEFAULT_CHAT_MODEL,
            "choices": [
                {"message": {"content": "password = do-not-retain"}, "finish_reason": "stop"}
            ],
            "usage": {"prompt_tokens": 150, "completion_tokens": 200},
        },
    )
    transport = ScriptedJsonTransport([blocked, response(), response(revised=True)])
    out = execute_ground(store, ref, options, plan_ground(store, ref, options), transport=transport)
    assert load_grounding(store, out).report.spent_usd == pytest.approx(0.00165)
    assert len(transport.requests) == 3
    repair = transport.requests[1].payload
    assert "sensitive labels" in str(repair) and "do-not-retain" not in str(repair)
    assert all(
        r.payload["reasoning_effort"] == "high" and "temperature" not in r.payload
        for r in transport.requests
    )
    (identifier,) = (k for k in store.artifacts.list_ids() if k.endswith("-rejected"))
    receipt = store.artifacts.read_bytes(identifier, "receipt.json")
    assert b"do-not-retain" not in receipt and json.loads(receipt)["billing"] == "settled"
    later = options.model_copy(update={"seed": 42})
    twice = ScriptedJsonTransport([blocked, blocked, response()])
    with pytest.raises(ValueError, match="No usable grounded environments"):
        execute_ground(store, ref, later, plan_ground(store, ref, later), transport=twice)
    assert len(twice.requests) == 2
    failed = plan_ground(store, ref, later)
    assert failed.selection[0].calls == 0
    assert failed.accounted_usd == pytest.approx(0.0011)
    assert load_ground_diagnostics(store, failed.output_id).spent_usd == pytest.approx(0.0011)


def test_exhausted_reasoning_budget_does_not_double_spend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A response with only reasoning at the large cap must not trigger another generation."""
    store, ref = analyzed_project(tmp_path)
    gateway = settings()
    gateway.models[DEFAULT_CHAT_MODEL] = gateway.models[DEFAULT_CHAT_MODEL].model_copy(
        update={"context_tokens": 1048576, "max_output_tokens": 393216}
    )
    options = GroundInput(gateway=gateway, compiler_reasoning_effort="high")
    plan = plan_ground(store, ref, options)
    limit = plan.compiler_completion_tokens
    assert limit == 327680
    cutoff = JsonHttpResponse(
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
    transport = ScriptedJsonTransport([cutoff, response()])
    monkeypatch.setenv(KEY_ENV, "test")
    with pytest.raises(ValueError, match="No usable grounded environments"):
        execute_ground(store, ref, options, plan, transport=transport)
    assert len(transport.requests) == 1
    resume = plan_ground(store, ref, options)
    assert resume.accounted_usd == pytest.approx(0.65546)
    assert resume.selection[0].calls == 0


def test_invalid_paid_message_excludes_one_family_without_repeating_the_purchase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject a settled completion with no usable message and skip all its planned reviews."""
    store, ref = _observed_project(tmp_path)
    options = GroundInput(gateway=settings(), review_mode="advisory")
    monkeypatch.setenv(KEY_ENV, "test")
    malformed = response()
    malformed.body["choices"] = []
    plan = plan_ground(store, ref, options)
    assert plan.selection[0].calls > plan.selection[0].compiler_calls
    transport = ScriptedJsonTransport([malformed])
    with pytest.raises(ValueError, match="No usable grounded environments"):
        execute_ground(store, ref, options, plan, transport=transport)
    assert len(transport.requests) == 1
    resume = plan_ground(store, ref, options)
    assert resume.selection[0].calls == 0
    assert resume.accounted_usd == pytest.approx(0.00055)


def test_refused_repair_resumes_without_buying_another_draft(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Save the paid rejection across a long cooldown and resume at the repair prompt."""
    store, ref = analyzed_project(tmp_path)
    options = GroundInput(gateway=settings())
    monkeypatch.setenv(KEY_ENV, "test")
    unsafe = response()
    unsafe.body["api_key"] = "rejection-canary"
    refused = JsonHttpResponse(429, {}, known_unbilled=True, retry_after_seconds=3600)
    http = ScriptedJsonTransport([unsafe, refused])
    with pytest.raises(GatewayCallError, match="429"):
        execute_ground(store, ref, options, plan_ground(store, ref, options), transport=http)
    assert len(http.requests) == 2
    resume = plan_ground(store, ref, options)
    assert resume.accounted_usd == pytest.approx(0.00055)
    resumed = ScriptedJsonTransport([response(), response(revised=True)])
    result = execute_ground(store, ref, options, resume, transport=resumed)
    assert resumed.requests[0].payload == http.requests[1].payload
    assert len(resumed.requests) == 2
    assert load_grounding(store, result).report.spent_usd == pytest.approx(0.00165)


@pytest.mark.parametrize("terminal", [False, True])
def test_compiler_progress_storage_failure_preserves_claim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, terminal: bool
) -> None:
    """Storage faults before or after a paid repair leave the pass pending for reconciliation."""
    store, ref = analyzed_project(tmp_path)
    options = GroundInput(gateway=settings())
    monkeypatch.setenv(KEY_ENV, "test")
    plan = plan_ground(store, ref, options)
    original = ProjectRecords.write

    def refuse_progress(
        self: ProjectRecords, record_id: str, payload: bytes, *, exclusive: bool = False
    ) -> None:
        """Fail only at the requested progress write."""
        if (
            self.namespace == "ground-compiler"
            and b'"feedback"' in payload
            and json.loads(payload)["exhausted"] == terminal
        ):
            raise ProjectRecordError("Could not save progress.")
        original(self, record_id, payload, exclusive=exclusive)

    monkeypatch.setattr(ProjectRecords, "write", refuse_progress)
    http = ScriptedJsonTransport([response(malformed=True), response(malformed=True)])
    with pytest.raises(ProjectRecordError, match="Could not save progress"):
        execute_ground(store, ref, options, plan, transport=http)
    assert len(http.requests) == 1 + int(terminal)
    with pytest.raises(ValueError, match="Reconcile"):
        plan_ground(store, ref, options)


def test_compiler_spend_refusal_is_resumable_without_excluding_the_family(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A local budget refusal leaves both passes available under a larger allowance."""
    store, ref = analyzed_project(tmp_path)
    options = GroundInput(gateway=settings(), max_usd=0.000001)
    monkeypatch.setenv(KEY_ENV, "test")
    transport = ScriptedJsonTransport([response(), response(revised=True)])
    with pytest.raises(GatewayCallError, match="before dispatch"):
        execute_ground(store, ref, options, plan_ground(store, ref, options), transport=transport)
    assert not transport.requests
    authorized = options.model_copy(update={"max_usd": 1.0})
    plan = plan_ground(store, ref, authorized)
    assert plan.accounted_usd == 0 and plan.selection[0].compiler_calls == 2
    result = execute_ground(store, ref, authorized, plan, transport=transport)
    assert len(transport.requests) == 2
    assert load_grounding(store, result).report.usable == 1
