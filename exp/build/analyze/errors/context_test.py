"""Exercise full pinned capacity, whole timelines and the secret boundary."""

import pytest

from exp.build.analyze.errors.context import Window
from exp.build.analyze.errors.vocabulary import vocabulary
from exp.build.analyze.tests.support import settings
from exp.common.core.artifacts import JsonObject, canonical_json_bytes
from exp.common.project.request_budget import validate_recorded_request
from exp.runtime.gateway import decisions_contracts
from exp.runtime.gateway.decisions_contracts import DecisionQuestion, DecisionRequest, NoulQuestion
from exp.runtime.gateway.reservation_tokenizer import count_reservation_tokens
from exp.runtime.models.gateway import GatewayModel


@pytest.mark.parametrize("level", ["turn", "request"])
def test_jev_window_includes_questions_and_tokenizer_headroom(level: str) -> None:
    """A 30K excerpt alone fits 32K but the complete provider request needs extra room."""
    pin = (
        settings()
        .models["clef"]
        .model_copy(update={"context_tokens": 32000, "max_output_tokens": 2048})
    )
    bank = vocabulary()
    questions = bank.turn_questions if level == "turn" else bank.questions
    window = Window(pin, "clef", questions)
    short = window.intact({"objective": " task" * 18000})
    assert short and not short.shortened
    if level == "request":
        assert window.intact({"objective": " task" * 30000}) is None
        return
    packet = window.fit_action({"objective": " task" * 30000})
    assert packet and packet.shortened
    wire: dict[str, DecisionQuestion] = {
        k: NoulQuestion(instructions=v) for k, v in questions.items()
    }
    body = DecisionRequest(state=packet.data, questions=wire).provider_body("clef")
    tokens = count_reservation_tokens(canonical_json_bytes(body).decode())
    assert 26000 < tokens <= 27200


def test_use_full_window_before_reducing_large_evidence() -> None:
    """An observation beyond 64K fits the large alias and contracts on smaller ones."""
    bank = vocabulary().turn_questions
    pin = (
        settings()
        .models["clef"]
        .model_copy(update={"context_tokens": 32000, "max_output_tokens": 2048})
    )
    data: JsonObject = {
        "choice": {"tool": "test"},
        "observation": {"result": "start" + " word" * 84000 + " finish"},
    }
    assert count_reservation_tokens(canonical_json_bytes(data).decode()) > 65536
    full = Window(
        pin.model_copy(update={"context_tokens": 131072}), "large-window", bank
    ).fit_action(data)
    assert full and not full.shortened and full.data == data
    short = Window(pin, "clef", bank).fit_action(data)
    assert short and short.shortened and short.digest != full.digest
    assert "start" in str(short.data) and "finish" in str(short.data)
    assert 25000 < count_reservation_tokens(canonical_json_bytes(short.data).decode()) < 32000
    with pytest.raises(ValueError, match="capacity"):
        Window(pin.model_copy(update={"context_tokens": 100}), "tiny", bank)


def test_dense_numeric_observations_reserve_for_single_digit_tokenization() -> None:
    """Long series of numeric readings can exceed the ordinary text margin."""
    pin = (
        settings()
        .models["clef"]
        .model_copy(update={"context_tokens": 32000, "max_output_tokens": 2048})
    )
    window = Window(pin, "clef", vocabulary().turn_questions)
    data: JsonObject = {"observation": {"result": "1234567890 " * 5000}}
    assert count_reservation_tokens(canonical_json_bytes(data).decode()) < 26000
    packet = window.fit_action(data)
    assert packet and packet.shortened and window.fit_action(packet.data)
    assert str(packet.data).count("1234567890") < 3000


def test_long_structured_results_keep_separate_excerpts() -> None:
    """Prevent a clipped JSON suffix from joining fields from unrelated records."""
    pin = (
        settings()
        .models["clef"]
        .model_copy(update={"context_tokens": 32000, "max_output_tokens": 2048})
    )
    window = Window(pin, "clef", vocabulary().turn_questions)
    records: JsonObject = {"result": [{"name": f"row-{i}"} for i in range(3500)]}
    packet = window.fit_action(records)
    assert packet and packet.shortened
    validate_recorded_request(packet.data)
    clipped = packet.data["result"]
    assert isinstance(clipped, dict) and clipped["omitted_characters"]
    assert "row-0" in str(clipped["beginning"])
    assert "row-3499" in str(clipped["end"])


def test_embedded_duplicate_keys_are_declined_before_dispatch() -> None:
    """Reject ambiguous encoded arguments at the same boundary used for dispatch."""
    pin = (
        settings()
        .models["clef"]
        .model_copy(update={"context_tokens": 32000, "max_output_tokens": 2048})
    )
    window = Window(pin, "clef", vocabulary().turn_questions)
    assert window.fit_action({"choice": {"arguments": '{"id":1,"id":2}'}}) is None


def test_oversized_requests_never_drop_actions_or_clip_instructions() -> None:
    """Whole-request sizing must fail explicitly when even the timeline cannot fit."""
    pin = (
        settings()
        .models["clef"]
        .model_copy(update={"context_tokens": 32000, "max_output_tokens": 2048})
        .model_copy(update={"context_tokens": 2400})
    )
    window = Window(pin, "clef", {"Q": "Is this complete?"})
    timeline: JsonObject = {
        "objective": "Do not publish.",
        "trajectory": [{"tool": f"op_{i}"} for i in range(500)],
        "resolution": "Draft saved.",
    }
    original = canonical_json_bytes(timeline)
    assert window.intact(timeline) is None
    assert canonical_json_bytes(timeline) == original
    with pytest.raises(ValueError, match="Unsafe"):
        window.intact({"api_key": "should-never-be-sent"})


def test_decision_byte_limit_includes_spaces_between_elements(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The fitted packet must pass the same byte check as the complete decision body."""
    monkeypatch.setattr(decisions_contracts, "MAX_DECISION_INPUT_BYTES", 9000)
    pin = GatewayModel(
        identity="decision",
        kind="decision",
        context_tokens=100000,
        max_output_tokens=256,
        input_usd_per_million=1,
        output_usd_per_million=0,
    )
    questions = {"Q": "Did it work?"}
    bank: dict[str, DecisionQuestion] = {"Q": NoulQuestion(instructions=questions["Q"])}
    data: JsonObject = {"observation": {"result": [1] * 3000}}
    with pytest.raises(ValueError):
        DecisionRequest(state=data, questions=bank)
    window = Window(pin, "clef", questions)
    packet = window.fit_action(data)
    assert packet and packet.shortened
    DecisionRequest(state=packet.data, questions=bank)
