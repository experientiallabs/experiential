"""In-memory inputs for recorded and caller-supplied simulation tasks.

Given a ProjectStore, its verified Ground checkpoint and a usable EnvironmentRef,
a caller can supply an exact task and scoring policy without an authoring model.

Example:
    from exp.build.sample import Rubric, RubricCheck, SampleInput, Scenario
    from exp.build.sample.service import execute_sample, plan_sample, load_suite

    case = Scenario(
        task_id="scenario-42",
        request="Look up order 42 and report its status.",
        initial_state={"orders": {"42": {"status": "open"}}},
        environment=world.ref,
        tools=tuple(t for t in world.tools if t["function"]["name"] == "lookup"),
        expected_answer="Order 42 is open.",
    )
    policy = Rubric(checks=(
        RubricCheck(check_id="status", label="Status", question="Is the status correct?"),
    ))
    inputs = SampleInput(scenarios=(case,), rubric=policy)
    preview = plan_sample(store, ground_checkpoint, inputs)
    checkpoint = execute_sample(store, ground_checkpoint, inputs, preview)
    suite = load_suite(store, checkpoint)

Omitting scenarios keeps automatic selection. Supplying them selects only those
cases unless include_recorded=True. Recorded quotas apply only to recorded tasks.
Pass exact tools to match one usable world or pin the environment explicitly.
A pin by itself grants no tools. For a text-only scenario, pin its usable world
and omit tools. Case-specific rubrics are also accepted via Scenario.rubric.
Complete rubrics replace every generated criterion. To extend generated rubrics,
pass extra_checks and instructions. The 32-check generation limit applies only
to model-authored criteria. Supplied checks stay private and are preserved in
order. Recorded tasks and missing rubrics require authoring. Review the preview
before execution.
"""

from exp.build.sample.contracts import EpisodeDefinition, SampleInput, Scenario
from exp.build.sample.rubrics import Rubric, RubricCheck

__all__ = ["EpisodeDefinition", "Rubric", "RubricCheck", "SampleInput", "Scenario"]
