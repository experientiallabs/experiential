"""Check custom questions at the boundary between local files and pinned decisions."""

from collections.abc import Mapping
from pathlib import Path

import pytest

from exp.build.analyze.artifacts import load_analyzed_corpus
from exp.build.analyze.errors.vocabulary import vocabulary as errors
from exp.build.analyze.regroup import SavedFeatures
from exp.build.analyze.service import AnalyzeStage, execute_analyze, plan_analyze
from exp.build.analyze.state.vocabulary import vocabulary as state
from exp.build.analyze.tests.support import (
    KEY_ENV,
    FixtureGateway,
    fixed_input,
    prepared_project,
    state_input,
)
from exp.common.core.artifacts import JsonObject
from exp.runtime.transport.contracts import JsonHttpResponse

_STATE = """[[levels]]
level = 1
template = "Track {definition}?"
[[levels.questions]]
id = "SITE"
definition = "a garden"

[[levels]]
level = 2
template = "Record {definition}?"
[[levels.questions]]
id = "BEDS"
definition = "seed beds"
parents = ["SITE"]
"""
_ERRORS = """[turn]
instructions = "Read the tool result."
threshold = 0.75
[[turn.questions]]
id = "PLANTED"
category = "Gardening"
question = "Was a seed planted?"

[request]
instructions = "Review the work."
[[request.checks]]
id = "CARE"
skill = "Water seedlings"
applies = "Was watering requested?"
conflict = "Did the gardener omit watering?"
handled = "Were all seedlings watered?"
"""


class _GardeningGateway(FixtureGateway):
    """Verify the active prompts reach the requested gateway roles."""

    def post(
        self, url: str, *, headers: Mapping[str, str], payload: JsonObject, timeout_seconds: float
    ) -> JsonHttpResponse:
        """Answer reached questions affirmatively and verify complete prompt text."""
        if not url.endswith("/systemone"):
            return super().post(
                url, headers=headers, payload=payload, timeout_seconds=timeout_seconds
            )
        questions = payload["questions"]
        assert isinstance(questions, dict)
        first = next(iter(questions))
        expected = {
            "SITE": "Track a garden?",
            "BEDS": "Record seed beds?",
            "CARE_APPLIES": "Review the work. Was watering requested?",
        }
        assert questions[first] == {"type": "noul", "instructions": expected[first]}
        self.history.append(first)
        return JsonHttpResponse(
            200,
            {
                "model": "clef",
                "answers": {k: {"type": "noul", "noul": 1.0} for k in questions},
                "usage": {"input_tokens": 100, "output_tokens": 5},
            },
        )


def test_content_pins_questions_and_replays_without_local_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bind prompts, routes and tags to the approved estimate independently of their paths."""
    store, upstream = prepared_project(tmp_path)
    first, second = tmp_path / "one.toml", tmp_path / "two.toml"
    first.write_text(_STATE)
    second.write_text(_ERRORS)
    inputs = state_input().model_copy(
        update={
            "state_depth": 3,
            "errors": "decision",
            "state_vocabulary": first,
            "error_vocabulary": second,
        }
    )
    preview = plan_analyze(store, upstream, inputs)
    assert preview.state_depth == 2
    assert "garden" not in preview.model_dump_json()
    other = tmp_path / "copy.toml"
    other.write_text(_STATE)
    copied = inputs.model_copy(update={"state_vocabulary": other})
    assert plan_analyze(store, upstream, copied) == preview
    gateway = _GardeningGateway()
    for path, original in ((first, _STATE), (second, _ERRORS)):
        path.write_text(original.replace("?", " today?"))
        with pytest.raises(ValueError, match="preview changed"):
            execute_analyze(store, upstream, inputs, preview, transport=gateway)
        assert not gateway.history
        path.write_text(original)
    monkeypatch.setenv(KEY_ENV, "fixture")
    ref = execute_analyze(store, upstream, inputs, preview, transport=gateway)
    assert {"SITE", "BEDS", "CARE_APPLIES"} <= set(gateway.history)
    first.unlink()
    second.unlink()
    other.unlink()
    out = load_analyzed_corpus(store, ref)
    assert str(tmp_path) not in out.model_dump_json()
    assert out.binding.state_vocabulary
    assert out.binding.state_vocabulary.level_questions(2, {"SITE"}) == {
        "BEDS": "Record seed beds?"
    }
    assert out.binding.error_vocabulary
    assert out.binding.error_vocabulary.turn_questions == {
        "PLANTED": "Read the tool result. Was a seed planted?"
    }
    assert out.binding.error_vocabulary.turn_threshold == 0.75
    offline = SavedFeatures(store, ref)
    assert offline.regroup(offline.policy).result == out.result


def test_pending_preflight_reads_only_enabled_banks(tmp_path: Path) -> None:
    """A missing file blocks enabled collection before Prepare can publish anything."""
    store, _ = prepared_project(tmp_path)
    missing = tmp_path / "missing.toml"
    for field in ("state_vocabulary", "error_vocabulary"):
        active = state_input().model_copy(update={field: missing, "errors": "decision"})
        pending = AnalyzeStage(active).plan(store, predecessor_scheduled=True)
        assert pending.blockers and "vocabulary" in pending.blockers[0]
        disabled = fixed_input().model_copy(update={field: missing})
        assert not AnalyzeStage(disabled).plan(store, predecessor_scheduled=True).blockers
    assert not store.paths.runtime_directory.exists()


@pytest.mark.parametrize(
    "text",
    [
        "template = 'unclosed",
        _STATE.replace("level = 2", "level = 3"),
        _STATE.replace('["SITE"]', '["UNKNOWN"]'),
        _STATE.replace("BEDS", "SITE"),
        _STATE.replace("{definition}", "{definition.__class__}"),
        _STATE.replace("a garden", "   "),
        _STATE.replace("parents", "parent"),
    ],
)
def test_invalid_hierarchy_rejected_even_when_truncated(tmp_path: Path, text: str) -> None:
    """Keep errors actionable without including question text in the diagnostic."""
    path = tmp_path / "state.toml"
    path.write_text(text)
    with pytest.raises(ValueError, match="state vocabulary") as failure:
        state(depth=1, path=path)
    assert "seed beds" not in str(failure.value) and "a garden" not in str(failure.value)


@pytest.mark.parametrize(
    "text",
    [
        _ERRORS.replace("threshold = 0.75", "threshold = 1.5"),
        _ERRORS.replace("handled =", "unknown ="),
        _ERRORS.replace("Was a seed planted?", " "),
        _ERRORS + _ERRORS[_ERRORS.index("[[request.checks]]") :],
    ],
)
def test_invalid_actor_questions_are_private(tmp_path: Path, text: str) -> None:
    """Reject malformed skill triples and turn tags without exposing the prompts."""
    path = tmp_path / "errors.toml"
    path.write_text(text)
    with pytest.raises(ValueError, match="error vocabulary") as failure:
        errors(path=path)
    assert "seedlings" not in str(failure.value)
