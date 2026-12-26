"""Exercise independence, overlapping coverage and seeded tie handling."""

from exp.build.ground.contracts import EnvironmentRef, FamilyRef
from exp.build.sample.contracts import Candidate
from exp.build.sample.ordering import ordered


def candidate(i: int, *, group: int | None = None) -> Candidate:
    """Create a compact cutoff with an optional shared conversation."""
    identity = f"item-{i}"
    return Candidate(
        environment=EnvironmentRef(
            environment_id="world",
            revision="0" * 64,
            family_ref=FamilyRef(family_id="family", revision="1" * 64),
        ),
        request_id=identity,
        input_id=identity,
        conversation_id=identity,
        leakage_group_id=identity if group is None else f"item-{group}",
        partition="fit",
        ordinal=1,
        trace_refs=(identity,),
        state_tags=None,
        skills=None,
        errors=(),
        signals=(),
    )


def test_seeded_weighted_draw_and_group_priority() -> None:
    """Sample repeated inputs proportionally, giving independent groups first choice."""
    first = candidate(1)
    rows = [first, candidate(2, group=1), candidate(3)]
    rows.extend(first.model_copy(update={"request_id": f"copy-{i}"}) for i in range(10))
    wins = 0
    for seed in range(50):
        draw = list(ordered(rows, seed=seed, labels={}, ranks={}, unusable=set()))
        assert len(draw) == len({c.input_id for c in draw}) == 3
        assert draw[0].leakage_group_id != draw[1].leakage_group_id
        assert draw == list(ordered(rows[::-1], seed=seed, labels={}, ranks={}, unusable=set()))
        wins += draw[0].input_id == first.input_id
    assert wins > 30


def test_coverage_counts_only_actual_admissions() -> None:
    """One request can cover multiple labels, rejected attempts satisfy none."""
    rows = [candidate(i) for i in range(9)]
    labels = {r.request_id: ("A", "B") if i % 2 else ("C",) for i, r in enumerate(rows)}
    for seed in range(30):
        draw = list(
            ordered(rows, seed=seed, labels=labels, ranks={}, unusable={"item-0", "item-1"})
        )
        valid = [r for r in draw if r.request_id not in {"item-0", "item-1"}]
        assert len(draw) == len(set(draw)) == len(rows)
        assert set(labels[valid[0].request_id] + labels[valid[1].request_id]) == {"A", "B", "C"}


def test_deferred_recording_does_not_claim_another_familys_input() -> None:
    """Defer both recordings until one of their families can actually admit the input."""
    a = candidate(0, group=0)
    shared = candidate(1, group=0)
    last = candidate(2, group=2)
    env = a.environment.model_copy(
        update={
            "environment_id": "z-world",
            "family_ref": a.environment.family_ref.model_copy(update={"family_id": "other"}),
        }
    )
    peer = shared.model_copy(update={"request_id": "peer", "environment": env})
    draw = list(
        ordered([a, shared, last, peer], seed=9, labels={}, ranks={}, unusable=set(), limit=2)
    )
    assert draw == [a, last, peer]


def test_unusable_duplicate_cannot_suppress_a_complete_recording() -> None:
    """Prefer the admissible recording even if an unusable peer ranks first."""
    valid = candidate(1)
    invalid = valid.model_copy(update={"request_id": "invalid"})
    for labels, ranks in [
        ({}, {"invalid": 1.0, valid.request_id: 0.5}),
        ({"invalid": ("a",), valid.request_id: ("b",)}, {}),
        ({}, {}),
    ]:
        for seed in range(5):
            draw = ordered(
                [invalid, valid],
                seed=seed,
                labels=labels,
                ranks=ranks,
                unusable={"invalid"},
                limit=1,
            )
            assert list(draw) == [valid]
    assert list(ordered([invalid], seed=0, labels={}, ranks={}, unusable={"invalid"})) == [invalid]
