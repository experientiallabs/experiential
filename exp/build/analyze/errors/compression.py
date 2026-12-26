"""Select observations for compression before making any model calls."""

from dataclasses import dataclass

from exp.build.analyze.errors.context import Packet, Window, reference_excerpt
from exp.build.analyze.errors.evidence import Turn, linked_values, references
from exp.common.core.artifacts import JsonObject, canonical_json_bytes
from exp.runtime.gateway.reservation_tokenizer import count_reservation_tokens


@dataclass(frozen=True, slots=True)
class Review:
    """An admissible request and the action batches required to complete it.

    Attributes:
        request: Full request or a provisional request reserving every possible tag.
        selected: Original action index, action and fitted model input for each substitution.
            The action steps belong to this request only and remain in chronological order.
    """

    request: Packet
    selected: tuple[tuple[int, Turn, Packet], ...] = ()


def _tokens(data: JsonObject) -> int:
    """Compare complete JSON fields using the gateway's reservation tokenizer."""
    return count_reservation_tokens(canonical_json_bytes(data).decode())


def plan_review(
    data: JsonObject, actions: list[Turn], request_window: Window, action_window: Window
) -> Review | None:
    """Keep every observation unless the complete request exceeds the selected window.

    Rank observed results by token count with source order breaking ties. Simulate
    replacing each with bounded references and every possible positive tag. Stop
    at the first fitting prefix and fit only those action inputs. Never remove a
    call or pay for a tag when the replacement cannot save space.

    The steps in data are private to this assessment. Invalid evidence raises
    ValueError. Return None if no whole trajectory can be safely accommodated.
    """
    if packet := request_window.intact(data):
        return Review(packet)

    sizes = {
        i: _tokens({"result": turn.action.result})
        for i, turn in enumerate(actions)
        if turn.action.result_span_id is not None
    }
    linked = linked_values(actions)
    selected = []
    reservation: JsonObject = {"tags": list(action_window.questions), "shortened": True}
    minimum = _tokens(reservation)
    for index in sorted(sizes, key=sizes.__getitem__, reverse=True):
        if sizes[index] <= minimum:
            return None
        turn = actions[index]
        projected = reference_excerpt(references(turn.action.result, linked))
        replacement = reservation.copy()
        if projected not in (None, "", [], {}):
            replacement["references"] = projected
        if _tokens(replacement) >= sizes[index]:
            # An excerpt can be almost as large as the original observation.
            replacement = reservation
        del turn.step["result"]
        turn.step.update(replacement)
        selected.append(index)
        if request_window.fits(data):
            break
    else:
        return None

    prepared = []
    for index in selected:
        action = actions[index]
        compressed = action_window.fit_action(action.data)
        if compressed is None:
            raise ValueError("Cannot safely tag a selected observation.")
        if not compressed.shortened:
            del action.step["shortened"]
        prepared.append((index, action, compressed))
    preview = request_window.intact(data, shortened=True)
    return Review(preview, tuple(prepared)) if preview else None
