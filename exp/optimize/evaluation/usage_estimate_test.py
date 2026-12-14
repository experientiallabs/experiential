"""Captured request identities and measured usage determine expected workload."""

import pytest

from exp.common.models import Usage
from exp.common.tasks import TaskCase
from exp.common.traces import Trace
from exp.common.traces.ingest.chat_json_test import _inline_history, _two_request_trace
from exp.optimize.evaluation.tests.build_fixtures_test import _trace
from exp.optimize.evaluation.tests.simulation_fixtures_test import _completion_reservation
from exp.optimize.evaluation.usage_estimate import (
    AUTHORED_ANSWER_TOKENS,
    AUTHORED_TOOL_TURN_TOKENS,
    ExpectedUsage,
    model_turns,
    task_usage,
    token_estimate,
)
from exp.simulation.retrieval.tests.retrieval_test import _tool_trace


def test_parallel_tool_spans_count_one_original_request() -> None:
    """Normalization may emit multiple tool-action spans for a single billed assistant turn."""
    trace = _trace(1, _completion_reservation("candidate").model)
    first, second = trace.spans
    first = first.model_copy(
        update={
            "usage": Usage(input_tokens=400, output_tokens=50),
            "attributes": {**first.attributes, "exp.source.span.id": "request-1"},
        }
    )
    duplicate = first.model_copy(update={"span_id": "parallel-tool-2"})
    second = second.model_copy(update={"usage": Usage(input_tokens=600, output_tokens=100)})
    trace = trace.model_copy(update={"spans": (first, duplicate, second)})
    task = TaskCase(
        task_id="case",
        lineage_group_id="lineage",
        partition="fit",
        instruction=trace.task,
        source_trace_ids=(trace.trace_id,),
        workload_weight=1,
    )
    assert len(model_turns(trace)) == 2
    usage = task_usage(task, (trace,), (), top_k=2, maximum_steps=100, maximum_query_tokens=32_768)
    assert usage.assistant_input == 1_000
    assert usage.assistant_output == 150
    assert usage.turns == usage.measured_turns == 2
    enlarged = task_usage(
        task, (trace,), (), top_k=2, maximum_steps=1_000, maximum_query_tokens=32_768
    )
    assert enlarged == usage
    shorter = task_usage(task, (trace,), (), top_k=2, maximum_steps=1, maximum_query_tokens=32_768)
    assert shorter.assistant_input == 400


def test_identical_messages_without_source_identity_are_distinct_requests() -> None:
    """Identical retry or repeated turns are not deduplicated merely because their text matches."""
    trace = _trace(1, _completion_reservation("candidate").model)
    span = trace.spans[0]
    trace = trace.model_copy(
        update={
            "spans": (
                span,
                span.model_copy(update={"span_id": "another-request"}),
            )
        }
    )
    assert len(model_turns(trace)) == 2


def test_source_episode_means_retain_individual_worker_world_and_judge_requests() -> None:
    """Different episode lengths and parallel normalization do not erase pricing coordinates."""
    trace = _trace(1, _completion_reservation("candidate").model)
    first, second = trace.spans
    first = first.model_copy(
        update={
            "usage": Usage(input_tokens=1, output_tokens=10),
            "attributes": {**first.attributes, "exp.source.span.id": "first-request"},
        }
    )
    second = second.model_copy(update={"usage": Usage(input_tokens=101, output_tokens=20)})
    first_episode = trace.model_copy(
        update={
            "spans": (
                first,
                first.model_copy(update={"span_id": "parallel-copy"}),
                second,
            )
        }
    )
    second_episode = trace.model_copy(
        update={
            "trace_id": "second-episode",
            "spans": (first.model_copy(update={"usage": Usage(input_tokens=50, output_tokens=5)}),),
        }
    )
    task = TaskCase(
        task_id="case",
        lineage_group_id="lineage",
        partition="fit",
        instruction=trace.task,
        source_trace_ids=(trace.trace_id, "second-episode"),
        workload_weight=1,
    )
    usage = task_usage(
        task,
        (first_episode, second_episode),
        (),
        top_k=2,
        maximum_steps=100,
        maximum_query_tokens=32_768,
    )
    assert usage.episode_count == 2
    assert [(call.input_tokens, call.output_tokens) for call in usage.assistant_requests] == [
        (1, 10),
        (101, 20),
        (50, 5),
    ]
    assert usage.assistant_input == 76 and usage.assistant_output == 17.5
    assert len(usage.world_requests) == 3 and len(usage.judge_inputs) == 2
    assert sum(call.input_tokens for call in usage.world_requests) / 2 == usage.world_input
    assert sum(call.output_tokens for call in usage.world_requests) / 2 == usage.world_output
    assert sum(usage.judge_inputs) / 2 == usage.judge_input


def test_vendor_tool_arguments_count_without_full_output_messages() -> None:
    """Grouped normalized tool output contributes to assistant, world and judge estimates."""
    trace = _trace(1, _completion_reservation("candidate").model)
    first = trace.spans[0].model_copy(
        update={
            "usage": None,
            "attributes": {
                "exp.source.span.id": "request-1",
                "gen_ai.tool.call.id": "search",
                "gen_ai.tool.name": "search",
                "gen_ai.tool.call.arguments": {"query": "x" * 8_000},
            },
        }
    )
    second = first.model_copy(
        update={
            "span_id": "other-call",
            "attributes": {
                **first.attributes,
                "gen_ai.tool.call.id": "extract",
                "gen_ai.tool.name": "extract",
                "gen_ai.tool.call.arguments": '{"url":"https://example.com"}',
            },
        }
    )
    trace = trace.model_copy(update={"spans": (first, second)})
    task = TaskCase(
        task_id="case",
        lineage_group_id="lineage",
        partition="fit",
        instruction=trace.task,
        source_trace_ids=(trace.trace_id,),
        workload_weight=1,
    )
    usage = task_usage(task, (trace,), (), top_k=2, maximum_steps=100, maximum_query_tokens=32_768)
    assert usage.assistant_output == token_estimate(
        {
            "content": None,
            "tool_calls": [
                {"name": "search", "arguments": {"query": "x" * 8_000}},
                {"name": "extract", "arguments": {"url": "https://example.com"}},
            ],
        }
    )
    assert usage.assistant_output > 2_000
    assert usage.world_input > usage.assistant_output
    assert usage.judge_input > usage.assistant_output
    assert usage.turns == 1
    assert usage.measured_turns == 0


@pytest.mark.parametrize("call_ids", [True, False])
def test_otlp_observations_use_canonical_pairing_for_arbitrary_span_names(call_ids: bool) -> None:
    """Distinct results pair once by ID or tool-name order and enter later request estimates."""
    first, second = (_tool_trace(with_result=True, index=index) for index in (1, 2))
    spans = first.spans + second.spans
    if not call_ids:
        spans = tuple(
            span.model_copy(
                update={
                    "attributes": {
                        key: value
                        for key, value in span.attributes.items()
                        if key != "gen_ai.tool.call.id"
                    }
                }
            )
            for span in spans
        )
    trace = first.model_copy(update={"spans": spans})
    task = TaskCase(
        task_id="case",
        lineage_group_id="lineage",
        partition="fit",
        instruction=trace.task,
        source_trace_ids=(trace.trace_id,),
        workload_weight=1,
    )
    baseline = task_usage(
        task, (trace,), (), top_k=2, maximum_steps=100, maximum_query_tokens=32_768
    )
    spans = tuple(
        span.model_copy(
            update={
                "attributes": {
                    **span.attributes,
                    "gen_ai.tool.message": "x" * (8_000 if index == 1 else 4_000),
                }
            }
        )
        if index in (1, 3)
        else span
        for index, span in enumerate(spans)
    )
    trace = trace.model_copy(update={"spans": spans})
    usage = task_usage(task, (trace,), (), top_k=2, maximum_steps=100, maximum_query_tokens=32_768)
    first_increase = 2_000 - token_estimate("account found")
    total_increase = 3_000 - 2 * token_estimate("account found")
    assert usage.turns == 2
    assert usage.world_output - baseline.world_output == total_increase
    assert usage.judge_input - baseline.judge_input == total_increase
    assert usage.assistant_input - baseline.assistant_input == first_increase


def test_authored_scenarios_are_sized_from_declared_inputs() -> None:
    """Authored scenarios need no source traces; tools add one call and a reference sizes output."""
    shared = {
        "task_id": "authored",
        "lineage_group_id": "authored-lineage",
        "partition": "fit",
        "instruction": "Refund order 42.",
        "workload_weight": 1,
        "origin": "authored",
    }
    plain = task_usage(
        TaskCase.model_validate(shared),
        (),
        (),
        top_k=2,
        maximum_steps=100,
        maximum_query_tokens=32_768,
    )
    assert plain.episode_count == 1 and plain.turns == plain.measured_turns == 0
    assert len(plain.assistant_requests) == 1
    assert [call.output_tokens for call in plain.assistant_requests] == [AUTHORED_ANSWER_TOKENS]
    referenced = task_usage(
        TaskCase.model_validate({**shared, "reference_answer": "x" * 40}),
        (),
        (),
        top_k=2,
        maximum_steps=100,
        maximum_query_tokens=32_768,
    )
    assert [call.output_tokens for call in referenced.assistant_requests] == [10]
    assert referenced.judge_input == plain.judge_input - AUTHORED_ANSWER_TOKENS + 10 + 10
    tool = {"name": "lookup", "description": "Find an order.", "input_schema": {}}
    with_tools = task_usage(
        TaskCase.model_validate({**shared, "tools": [tool]}),
        (),
        (),
        top_k=2,
        maximum_steps=100,
        maximum_query_tokens=32_768,
    )
    assert len(with_tools.assistant_requests) == len(with_tools.world_requests) == 2
    assert with_tools.assistant_requests[0].output_tokens == AUTHORED_TOOL_TURN_TOKENS
    one_step = task_usage(
        TaskCase.model_validate({**shared, "tools": [tool]}),
        (),
        (),
        top_k=2,
        maximum_steps=1,
        maximum_query_tokens=32_768,
    )
    assert len(one_step.assistant_requests) == 1


def test_shared_history_is_sized_like_inline_history() -> None:
    """A model call's referenced history counts toward its input exactly as an inline copy."""
    trace = _two_request_trace()
    task = TaskCase(
        task_id="case",
        lineage_group_id="lineage",
        partition="fit",
        instruction=trace.task,
        source_trace_ids=(trace.trace_id,),
        workload_weight=1,
    )

    def usage(source: Trace) -> ExpectedUsage:
        """Estimate one task's workload from one form of the trace."""
        return task_usage(
            task, (source,), (), top_k=2, maximum_steps=100, maximum_query_tokens=32_768
        )

    assert usage(trace) == usage(_inline_history(trace))
    assert usage(trace).assistant_input > token_estimate(list(trace.message_history))
