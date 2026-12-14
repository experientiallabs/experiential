"""Tests for finalized manual judge protocol execution."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from exp.common.core.artifacts import sha256_json
from exp.common.judging import RawDimensionJudgment, RawJudgment, Rubric
from exp.common.judging.lm import PORTABLE_RATIONALE_JSON_SCHEMA
from exp.common.judging.lm_test import _axis_schema
from exp.common.judging.provenance import read_artifact_json
from exp.common.models import (
    AssistantAction,
    BillingSource,
    ModelCapabilities,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ModelSnapshot,
    OperationEconomics,
    Usage,
    completion_cost_reservation,
)
from exp.common.models.token_cost_test import prices
from exp.common.project import artifact_input
from exp.common.rollouts import RolloutArtifact
from exp.optimize.evaluation.errors import JudgePricingError, JudgeTranscriptAdmissionError
from exp.optimize.evaluation.judging.artifacts import write_production_rollout
from exp.optimize.evaluation.judging.contracts import ManualJudgeError, judge_feedback_schema
from exp.optimize.evaluation.judging.protocol import (
    TemplateJudgeClient,
    _BooleanResponse,
    _bounded_judge_request,
    _CategoricalResponse,
    _combine_rationales,
    _PairwiseResponse,
    _raw_response,
)
from exp.optimize.evaluation.judging.runtime import ReservedJudgeClient
from exp.optimize.evaluation.judging.service import (
    commit_manual_judge_setup,
    prepare_manual_judge_calibration,
    prepare_manual_judge_setup,
)
from exp.optimize.evaluation.judging.service_test import _TIME, _built_store, _catalog, _template
from exp.runtime.models.providers.openai_compatible import openai_compatible_request
from exp.simulation.engines.text.tokens import Utf8UpperBoundTokenCounter


def _response(content: str) -> ModelResponse:
    """Wrap one visible judge text body in a provider response.

    Args:
        content: Visible assistant text returned by the judge.

    Returns:
        Response carrying the text under a fixed configured model identity.
    """
    return ModelResponse(
        output=AssistantAction(content=content),
        model=ModelSnapshot(
            billing_source=BillingSource.CUSTOMER_MANAGED,
            provider="bedrock",
            model_id="judge-model",
            capabilities_sha256=sha256_json(ModelCapabilities()),
            connection_sha256=sha256_json({"provider": "bedrock"}),
        ),
        economics=OperationEconomics(),
    )


def test_fenced_judge_json_is_accepted_and_unfenced_prose_is_rejected() -> None:
    """Providers that fence schema-valid judge JSON remain usable for calibration."""
    fenced = '```json\n{"dimensions": [{"dimension_id": "task-success"}]}\n```'
    explained = 'The agent failed the task.\n\n```json\n{"dimensions": []}\n```'

    assert _raw_response(_response(fenced)) == {"dimensions": [{"dimension_id": "task-success"}]}
    assert _raw_response(_response(explained)) == {"dimensions": []}
    with pytest.raises(ManualJudgeError, match="malformed structured JSON"):
        _raw_response(_response('My verdict is {"dimensions": []} overall.'))
    with pytest.raises(ManualJudgeError, match="must be a JSON object"):
        _raw_response(_response("[1, 2]"))


class _NullRationaleClient:
    """Return one score with an explicit null rationale and record requests."""

    def __init__(self, model: ModelSnapshot) -> None:
        """Bind the configured judge identity.

        Args:
            model: Frozen configured judge snapshot.
        """
        self.model = model
        self.requests: list[ModelRequest] = []

    def complete(self, request: ModelRequest) -> ModelResponse:
        """Return a schema-valid score whose rationale is JSON null.

        Args:
            request: Structured LM judge request.

        Returns:
            Deterministic model response with a null rationale.
        """
        self.requests.append(request)
        return ModelResponse(
            output=AssistantAction(
                content=json.dumps(
                    {
                        "dimensions": [
                            {
                                "dimension_id": "task-success",
                                "raw_score": 1,
                                "rationale": None,
                            }
                        ]
                    }
                )
            ),
            model=self.model,
            economics=OperationEconomics(),
        )


def _scalar_request(system_text: str) -> ModelRequest:
    """Build the scalar LMJudge request shape used by the protocol adapter.

    Args:
        system_text: Finalized prompt text that must match the saved template.

    Returns:
        Temperature-zero request accepted by ``TemplateJudgeClient.complete``.
    """
    return ModelRequest(
        messages=(
            ModelMessage(role="system", content=system_text),
            ModelMessage(role="user", content="unused"),
        ),
        temperature=0.0,
        maximum_output_tokens=16_384,
    )


def test_feedback_schemas_are_portable_and_omit_citations() -> None:
    """Every response shape requires a score and allows an unbounded nullable rationale."""
    for shape, extra_required in (
        ("scalar", ("raw_score",)),
        ("boolean", ("passed",)),
        ("categorical", ("category",)),
        ("pairwise", ("winner",)),
    ):
        schema = judge_feedback_schema(
            shape,
            categories=("bad", "good") if shape == "categorical" else (),
        )
        properties, required = _axis_schema(schema)
        rationale = properties["rationale"]
        assert isinstance(rationale, dict)
        assert rationale == PORTABLE_RATIONALE_JSON_SCHEMA
        assert "minLength" not in rationale
        assert "maxLength" not in rationale
        assert "evidence_span_ids" not in properties
        assert "evidence_span_ids_a" not in properties
        assert "evidence_span_ids_b" not in properties
        assert "feedback" not in properties
        assert required == ["dimension_id", *extra_required]


def test_structured_shapes_parse_missing_and_null_rationale() -> None:
    """Boolean, categorical, pairwise, and scalar axes accept omitted or null rationale."""
    boolean = _BooleanResponse.model_validate(
        {"dimensions": [{"dimension_id": "task-success", "passed": True}]}
    )
    categorical = _CategoricalResponse.model_validate(
        {"dimensions": [{"dimension_id": "task-success", "category": "good", "rationale": None}]}
    )
    pairwise = _PairwiseResponse.model_validate(
        {"dimensions": [{"dimension_id": "task-success", "winner": "tie"}]}
    )
    scalar = RawJudgment.model_validate(
        {"dimensions": [{"dimension_id": "task-success", "raw_score": 2, "rationale": None}]}
    )

    assert boolean.dimensions[0].rationale is None
    assert categorical.dimensions[0].rationale is None
    assert pairwise.dimensions[0].rationale is None
    assert scalar.dimensions[0].rationale is None
    assert (
        RawDimensionJudgment.model_validate(
            {"dimension_id": "task-success", "raw_score": 5, "rationale": "x" * 8_192}
        ).rationale
        == "x" * 8_192
    )


def test_pairwise_rationale_combination_preserves_nulls() -> None:
    """Counterbalanced probes keep a null rationale when both sides omit one."""
    assert _combine_rationales(None, None) is None
    assert _combine_rationales("left", None) == "forward: left"
    assert _combine_rationales(None, "right") == "reverse: right"
    assert _combine_rationales("left", "right") == "forward: left reverse: right"


def test_null_rationale_probe_persists_and_replays(tmp_path: Path) -> None:
    """A saved probe with rationale null normalizes once and replays without a second call."""
    store = _built_store(tmp_path)
    setup = commit_manual_judge_setup(
        store,
        prepare_manual_judge_setup(
            store,
            _catalog(),
            prompt_template=_template("scalar"),
            created_at=_TIME,
            code_revision="test-revision",
        ),
        confirmed=True,
    )
    plan = prepare_manual_judge_calibration(store, sample_size=1)
    rollout_input = write_production_rollout(
        store,
        setup,
        plan.tasks[0],
        plan.traces[0],
        _TIME,
        "test-revision",
    )
    rollout, _loaded = read_artifact_json(
        store,
        artifact_id=rollout_input.artifact_id,
        expected_artifact_type="rollout",
        relative_path="rollout.json",
        model_type=RolloutArtifact,
    )
    rubric, _rubric_input = read_artifact_json(
        store,
        artifact_id=setup.rubric.artifact_id,
        expected_artifact_type="rubric",
        relative_path="rubric.json",
        model_type=Rubric,
    )
    setup_input = artifact_input(store.artifacts.read(setup.setup_id).manifest)
    request = _scalar_request(setup.prompt_template.prompt.text)
    client = _NullRationaleClient(setup.judge_model)
    first = TemplateJudgeClient(
        client,
        setup.prompt_template,
        rollout,
        rubric,
        store=store,
        setup_input=setup_input,
        rollout_input=rollout_input,
        reference_input=None,
        created_at=_TIME,
        code_revision="test-revision",
        maximum_output_tokens=16_384,
    ).complete(request)
    replay_client = _NullRationaleClient(setup.judge_model)
    replay = TemplateJudgeClient(
        replay_client,
        setup.prompt_template,
        rollout,
        rubric,
        store=store,
        setup_input=setup_input,
        rollout_input=rollout_input,
        reference_input=None,
        created_at=datetime(2026, 8, 13, 1, tzinfo=UTC),
        code_revision="test-revision",
        maximum_output_tokens=16_384,
    )
    second = replay.complete(request)

    parsed = RawJudgment.model_validate_json(first.output.content or "")
    assert parsed.dimensions[0].rationale is None
    assert json.loads(second.output.content or "") == json.loads(first.output.content or "")
    assert len(client.requests) == 1
    assert replay_client.requests == []
    assert replay.provider_calls_made == 0


def test_paid_unpriceable_judge_probe_persists_and_replays_without_dispatch(tmp_path: Path) -> None:
    """A real full-schedule client error retains its response before the protocol rejects it."""
    store = _built_store(tmp_path)
    setup = commit_manual_judge_setup(
        store,
        prepare_manual_judge_setup(
            store,
            _catalog(),
            prompt_template=_template("scalar"),
            created_at=_TIME,
            code_revision="test-revision",
        ),
        confirmed=True,
    )
    plan = prepare_manual_judge_calibration(store, sample_size=1)
    rollout_input = write_production_rollout(
        store, setup, plan.tasks[0], plan.traces[0], _TIME, "test-revision"
    )
    rollout, _ = read_artifact_json(
        store,
        artifact_id=rollout_input.artifact_id,
        expected_artifact_type="rollout",
        relative_path="rollout.json",
        model_type=RolloutArtifact,
    )
    rubric, _ = read_artifact_json(
        store,
        artifact_id=setup.rubric.artifact_id,
        expected_artifact_type="rubric",
        relative_path="rubric.json",
        model_type=Rubric,
    )

    class Client(_NullRationaleClient):
        """Return paid output whose cache meters were genuinely not observed."""

        def complete(self, request: ModelRequest) -> ModelResponse:
            """Keep actual output and usage for the frozen card's strict valuation."""
            return (
                super()
                .complete(request)
                .model_copy(
                    update={
                        "economics": OperationEconomics(
                            usage=Usage(input_tokens=100, output_tokens=20), provider_attempts=1
                        )
                    }
                )
            )

    client = Client(setup.judge_model)
    card = prices()
    reservation = completion_cost_reservation(
        model=setup.judge_model,
        input_usd_per_million_tokens=1,
        output_usd_per_million_tokens=4,
        cached_input_usd_per_million_tokens=0.1,
        cache_write_usd_per_million_tokens=2,
        maximum_attempts=1,
        maximum_input_tokens=100_000,
        maximum_output_tokens=16_384,
        token_prices=card,
    )
    reserved = ReservedJudgeClient(
        client,
        reservation=reservation,
        model=setup.judge_model,
        capabilities=ModelCapabilities(
            supports_completions=True,
            context_window_tokens=200_000,
            maximum_output_tokens=16_384,
            input_cost_per_million_tokens_usd=1,
            output_cost_per_million_tokens_usd=4,
            cached_input_cost_per_million_tokens_usd=0.1,
            cache_write_cost_per_million_tokens_usd=2,
        ),
        maximum_attempts=1,
        maximum_provider_calls=2,
        token_prices=card,
    )
    retained = None
    for _ in range(2):
        adapter = TemplateJudgeClient(
            reserved,
            setup.prompt_template,
            rollout,
            rubric,
            store=store,
            setup_input=artifact_input(store.artifacts.read(setup.setup_id).manifest),
            rollout_input=rollout_input,
            reference_input=None,
            created_at=_TIME,
            code_revision="test-revision",
            maximum_output_tokens=16_384,
        )
        with pytest.raises(JudgePricingError) as error:
            adapter.complete(_scalar_request(setup.prompt_template.prompt.text))
        assert error.value.response.economics.cost_usd is None
        if retained is None:
            retained = error.value.response
        else:
            assert error.value.response == retained
    assert len(client.requests) == 1
    assert reserved.calls == 1
    assert len(reserved.economics) == 1


def _oversized_rollout(rollout: RolloutArtifact) -> RolloutArtifact:
    """Return a copy of one rollout whose first span payload is far above 32k tokens.

    Args:
        rollout: Verified fixture rollout.

    Returns:
        Rollout copy carrying one deterministic oversized span payload.
    """
    first = rollout.spans[0].model_copy(
        update={"payload": {"observation": "x" * 200_000, "step": 1}}
    )
    return rollout.model_copy(update={"spans": (first, *rollout.spans[1:])})


def test_long_transcript_keeps_full_evidence_within_model_capacity(
    tmp_path: Path,
) -> None:
    """Long transcripts retain tool evidence and work with reasoning-only sampling constraints.

    Args:
        tmp_path: Isolated project root.
    """
    store = _built_store(tmp_path)
    setup = commit_manual_judge_setup(
        store,
        prepare_manual_judge_setup(
            store,
            _catalog(),
            prompt_template=_template("scalar"),
            created_at=_TIME,
            code_revision="test-revision",
        ),
        confirmed=True,
    )
    plan = prepare_manual_judge_calibration(store, sample_size=1)
    rollout_input = write_production_rollout(
        store,
        setup,
        plan.tasks[0],
        plan.traces[0],
        _TIME,
        "test-revision",
    )
    rollout, _loaded = read_artifact_json(
        store,
        artifact_id=rollout_input.artifact_id,
        expected_artifact_type="rollout",
        relative_path="rollout.json",
        model_type=RolloutArtifact,
    )
    rubric, _rubric_input = read_artifact_json(
        store,
        artifact_id=setup.rubric.artifact_id,
        expected_artifact_type="rubric",
        relative_path="rubric.json",
        model_type=Rubric,
    )
    oversized = _oversized_rollout(rollout)
    counter = Utf8UpperBoundTokenCounter()
    unbounded = _bounded_judge_request(
        setup.prompt_template,
        rubric,
        oversized,
        None,
        maximum_input_tokens=None,
        maximum_output_tokens=16_384,
    )
    assert counter.count(unbounded) > 32_768

    bounded = _bounded_judge_request(
        setup.prompt_template,
        rubric,
        oversized,
        None,
        maximum_input_tokens=1_000_000,
        maximum_output_tokens=16_384,
    )
    assert bounded == unbounded
    assert "x" * 200_000 in (bounded.messages[1].content or "")
    assert "payload_elided" not in (bounded.messages[1].content or "")
    payload = openai_compatible_request(
        "gpt-6-luna",
        bounded,
        supports_reasoning=True,
        reasoning_effort="high",
        sampling_requires_reasoning_none=True,
    )
    assert "temperature" not in payload
    assert payload["reasoning_effort"] == "high"
    with pytest.raises(JudgeTranscriptAdmissionError, match="full.*evidence"):
        _bounded_judge_request(
            setup.prompt_template,
            rubric,
            oversized,
            None,
            maximum_input_tokens=32_768,
            maximum_output_tokens=16_384,
        )


def test_template_client_dispatch_respects_the_reserved_input_ceiling(
    tmp_path: Path,
) -> None:
    """The adapter's dispatched provider request stays within the configured reservation.

    Args:
        tmp_path: Isolated project root.
    """
    store = _built_store(tmp_path)
    setup = commit_manual_judge_setup(
        store,
        prepare_manual_judge_setup(
            store,
            _catalog(),
            prompt_template=_template("scalar"),
            created_at=_TIME,
            code_revision="test-revision",
        ),
        confirmed=True,
    )
    plan = prepare_manual_judge_calibration(store, sample_size=1)
    rollout_input = write_production_rollout(
        store,
        setup,
        plan.tasks[0],
        plan.traces[0],
        _TIME,
        "test-revision",
    )
    rollout, _loaded = read_artifact_json(
        store,
        artifact_id=rollout_input.artifact_id,
        expected_artifact_type="rollout",
        relative_path="rollout.json",
        model_type=RolloutArtifact,
    )
    rubric, _rubric_input = read_artifact_json(
        store,
        artifact_id=setup.rubric.artifact_id,
        expected_artifact_type="rubric",
        relative_path="rubric.json",
        model_type=Rubric,
    )
    setup_input = artifact_input(store.artifacts.read(setup.setup_id).manifest)
    client = _NullRationaleClient(setup.judge_model)
    TemplateJudgeClient(
        client,
        setup.prompt_template,
        _oversized_rollout(rollout),
        rubric,
        store=store,
        setup_input=setup_input,
        rollout_input=rollout_input,
        reference_input=None,
        created_at=_TIME,
        code_revision="test-revision",
        maximum_input_tokens=1_000_000,
        maximum_output_tokens=16_384,
    ).complete(_scalar_request(setup.prompt_template.prompt.text))

    assert len(client.requests) == 1
    assert Utf8UpperBoundTokenCounter().count(client.requests[0]) <= 1_000_000
