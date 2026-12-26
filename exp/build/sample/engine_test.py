"""Check selection keys, duplicate lineage, exclusion budgets and independent splits."""

from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from exp.build.analyze.tests.support import analyzed_project
from exp.build.ground.contracts import GroundInput
from exp.build.ground.service import execute_ground, load_grounding, plan_ground
from exp.build.sample.contracts import SampleInput, ScoreFilter, ScoreKey
from exp.build.sample.engine import CandidatePool, _partition, select_candidates
from exp.common.core.artifacts import SECRET_REDACTION_PLACEHOLDER


@pytest.fixture(scope="module")
def pool(tmp_path_factory: pytest.TempPathFactory) -> CandidatePool:
    """Project real supported requests without a persistent index or live models."""
    store, ref = analyzed_project(tmp_path_factory.mktemp("pool"))
    inputs = GroundInput(compiler_model=None, index_transitions=False)
    result = execute_ground(store, ref, inputs, plan_ground(store, ref, inputs))
    grounding = load_grounding(store, result)
    store.paths.root.rename(store.paths.root.with_name("offline"))
    data = CandidatePool.collect(grounding)
    assert data.select(SampleInput()) == select_candidates(grounding, SampleInput())
    return data


def test_exact_and_ranked_selection(pool: CandidatePool) -> None:
    """Respect exact IDs, unknown diagnostic values and family revision pins."""
    (ref,) = pool.environments
    ids = tuple(r.candidate.request_id for r in pool.rows)
    exact = pool.select(SampleInput(request_ids=ids[::-1]))
    assert tuple(c.request_id for c in exact.candidates) == ids[::-1]
    key = next(iter(pool.capabilities))
    ranked = pool.select(
        SampleInput(
            rank_by=ScoreKey(kind="capability", key=key, revision=ref.family_ref.revision),
            filters=(ScoreFilter(kind="signal", key="failed_tool", maximum=0.1),),
            limit=3,
        )
    )
    assert ranked.report.selected == 2 and ranked.report.shortfall == 1
    assert [c.request_id for c in ranked.candidates] == sorted(ids)
    assert not pool.select(
        SampleInput(filters=(ScoreFilter(kind="incident", key="invalid_arguments"),))
    ).candidates
    with pytest.raises(ValueError, match="revision"):
        pool.select(SampleInput(rank_by=ScoreKey(kind="capability", key=key, revision="f" * 64)))
    with pytest.raises(ValueError, match="Unknown selector"):
        pool.select(SampleInput(rank_by=ScoreKey(kind="incident", key="unsupported_claim")))
    with pytest.raises(ValueError, match="unsupported request"):
        pool.select(SampleInput(request_ids=("unknown",)))
    with pytest.raises(ValueError, match="environment"):
        pool.select(SampleInput(environment_ids=("unknown",)))


def test_duplicate_cutoffs_preserve_recordings_without_pooled_evidence(pool: CandidatePool) -> None:
    """Keep the chosen recording's evidence and attach other exact input IDs separately."""
    source = pool.rows[0]
    one = replace(
        source,
        candidate=source.candidate.model_copy(update={"state_tags": ("LINK",)}),
        state={"LINK": 0.91},
    )
    two = replace(
        source,
        candidate=source.candidate.model_copy(
            update={"request_id": "other", "state_tags": ("ROW",), "conversation_id": "different"}
        ),
        state={"ROW": 0.93},
    )
    second = source.candidate.environment.model_copy(update={"environment_id": "other-env"})
    two = replace(two, candidate=two.candidate.model_copy(update={"environment": second}))
    current = replace(pool, rows=(one, two), environments=(*pool.environments, second))
    target = current.select(SampleInput(strategy="state", focus=("ROW",)))
    (chosen,) = target.candidates
    assert chosen.request_id == "other" and chosen.state_tags == ("ROW",)
    assert tuple(r.request_id for r in chosen.other_recordings) == (one.candidate.request_id,)
    assert chosen.other_recordings[0].environment == one.candidate.environment
    assert chosen.environment == second
    scoped = current.select(SampleInput(environment_ids=(second.environment_id,)))
    assert len(scoped.candidates) == 1 and not scoped.candidates[0].other_recordings
    assert target.report.coverage == {"ROW": 1}
    assert current.select(SampleInput()).report.skipped == {"duplicate_input": 1}
    filtered = current.select(
        SampleInput(filters=(ScoreFilter(kind="state", key="LINK", maximum=0.1),))
    )
    assert not filtered.candidates
    assert not current.select(
        SampleInput(
            filters=(
                ScoreFilter(kind="state", key="LINK"),
                ScoreFilter(kind="state", key="ROW"),
            )
        )
    ).candidates
    exact = current.select(SampleInput(request_ids=(one.candidate.request_id, "other")))
    assert len(exact.candidates) == 2


def test_repeated_followups_and_cross_family_partitions(pool: CandidatePool) -> None:
    """Suppress recurring reminders without discarding unique follow-ups or splitting groups."""
    (ref,) = pool.environments
    second = ref.model_copy(
        update={
            "environment_id": "another",
            "family_ref": ref.family_ref.model_copy(update={"family_id": "another-family"}),
        }
    )
    follow = next(r for r in pool.rows if r.candidate.ordinal == 2)
    rows = []
    for i in range(50):
        item = follow.candidate.model_copy(
            update={
                "request_id": f"request-{i}",
                "input_id": f"input-{i}",
                "ordinal": 2,
                "leakage_group_id": f"group-{i // 2}",
                "environment": ref if i % 2 else second,
                "partition": _partition(f"group-{i // 2}"),
            }
        )
        rows.append(replace(follow, candidate=item, followup="repeated" if i < 48 else str(i)))
    current = replace(pool, environments=(ref, second), rows=tuple(rows))
    assert current.select(SampleInput()).report.skipped == {"recurring_followup": 48}
    assert current.select(SampleInput(turns="opening")).report.selected == 0
    assert current.select(SampleInput(turns="followup", limit=25)).report.selected == 50
    fit = current.select(SampleInput(turns="all", limit=25, partition="fit", seed=31))
    held = current.select(SampleInput(turns="all", limit=25, partition="held_out", seed=99))
    assert fit.candidates and held.candidates and len(fit.candidates) + len(held.candidates) == 50
    assert {c.leakage_group_id for c in fit.candidates}.isdisjoint(
        c.leakage_group_id for c in held.candidates
    )
    with pytest.raises(ValueError, match="partition"):
        current.select(SampleInput(request_ids=(held.candidates[0].request_id,), partition="fit"))
    balanced = current.select(SampleInput(turns="all", strategy="balanced", limit=7))
    assert sorted(balanced.report.environments.values()) == [7, 7]


def test_rejections_backfill_without_widening_scope(pool: CandidatePool) -> None:
    """Exhaust the request budget or replace failed admissions with eligible candidates."""
    first, second = sorted(pool.rows, key=lambda r: r.candidate.request_id)
    current = replace(pool, rows=(replace(first, usable=False), second))
    key = ScoreKey(kind="capability", key=next(iter(pool.capabilities)))
    full = current.select(SampleInput(limit=1, rank_by=key))
    assert full.report.attempted == 2 and full.report.selected == 1
    assert full.rejected_ids == (first.candidate.request_id,)
    capped = current.select(SampleInput(limit=1, rank_by=key, max_attempts=1))
    assert capped.report.shortfall == 1 and capped.report.rejected == 1
    with pytest.raises(ValueError, match="complete cutoff"):
        current.select(SampleInput(request_ids=(first.candidate.request_id,)))


def test_skill_selection_includes_handled_and_conflicting_cases(pool: CandidatePool) -> None:
    """Distinguish raw scores from confirmed errors, missing evidence and mere failures."""
    first, second = pool.rows
    conflict = replace(
        first,
        candidate=first.candidate.model_copy(update={"skills": ("VERIFY",), "errors": ("VERIFY",)}),
        decisions={"VERIFY": (0.9, 0.95, 0.1)},
    )
    handled = replace(
        second,
        candidate=second.candidate.model_copy(
            update={"skills": ("VERIFY",), "signals": ("failed_tool",)}
        ),
        decisions={"VERIFY": (0.95, 0.05, 0.9)},
    )
    current = replace(pool, rows=(conflict, handled))
    assert current.select(
        SampleInput(strategy="skill", focus=("VERIFY",), limit=2)
    ).report.coverage == {"VERIFY": 2}
    errors = current.select(SampleInput(strategy="error"))
    assert errors.candidates == (conflict.candidate,)
    assert current.select(
        SampleInput(filters=(ScoreFilter(kind="handled", key="VERIFY", minimum=0.8),))
    ).candidates == (handled.candidate,)
    with pytest.raises(ValueError, match="unscored"):
        pool.select(SampleInput(strategy="skill", focus=("VERIFY",)))


def test_limit_counts_families_across_environments_and_ranking(pool: CandidatePool) -> None:
    """Exhausting one family's slots must leave other families and duplicate inputs eligible."""
    (ref,) = pool.environments
    alias = ref.model_copy(update={"environment_id": "other-version"})
    other = ref.model_copy(
        update={
            "environment_id": "other",
            "family_ref": ref.family_ref.model_copy(update={"family_id": "another-family"}),
        }
    )
    rows = []
    for i, (world, input_id) in enumerate(
        ((ref, "a"), (alias, "b"), (other, "b"), (ref, "c"), (other, "d"))
    ):
        row = pool.rows[0]
        member = row.candidate.model_copy(
            update={
                "request_id": f"request-{i}",
                "environment": world,
                "input_id": input_id,
                "leakage_group_id": f"group-{i}",
            }
        )
        rows.append(replace(row, candidate=member, state={"ROW": 1 - i / 10}))
    current = replace(pool, rows=tuple(rows), environments=(ref, alias, other))
    rank = ScoreKey(kind="state", key="ROW")
    chosen = current.select(SampleInput(rank_by=rank, required_count=2))
    assert [item.request_id for item in chosen.candidates] == ["request-0", "request-2"]
    assert chosen.report.shortfall == 0
    for seed in range(3):
        draw = current.select(SampleInput(seed=seed, strategy="balanced"))
        assert len(draw.candidates) == 2
        assert len({c.environment.family_id for c in draw.candidates}) == 2
    scoped = current.select(SampleInput(environment_ids=(ref.environment_id, alias.environment_id)))
    assert scoped.report.selected == 1 and scoped.report.shortfall == 0
    expanded = current.select(SampleInput(limit=3, rank_by=rank))
    assert expanded.report.selected == 4 and expanded.report.shortfall == 2
    capped = current.select(SampleInput(rank_by=rank, max_attempts=1))
    assert capped.report.selected == 1 and capped.report.shortfall == 1


def test_replacements_remain_available_in_each_family(pool: CandidatePool) -> None:
    """A surplus in the first family cannot consume a different family's only spare."""
    (a,) = pool.environments
    b = a.model_copy(
        update={
            "environment_id": "other",
            "family_ref": a.family_ref.model_copy(update={"family_id": "other"}),
        }
    )
    rows = []
    for i, world in enumerate([a, a, a, b, b]):
        row = pool.rows[0]
        candidate = row.candidate.model_copy(
            update={
                "request_id": f"r{i}",
                "input_id": f"i{i}",
                "environment": world,
                "leakage_group_id": f"g{i}",
            }
        )
        rows.append(replace(row, candidate=candidate, state={"ROW": 1 - i / 10}))
    scope = replace(pool, rows=tuple(rows), environments=(a, b))
    selection = scope.select(
        SampleInput(rank_by=ScoreKey(kind="state", key="ROW"), limit=1, max_attempts=3)
    )
    assert [r.request_id for r in selection.candidates] == ["r0", "r3"]
    assert [r.request_id for r in scope.replacements(selection)] == ["r1", "r4"]


def test_selection_rejects_a_redacted_only_request(tmp_path: Path) -> None:
    """Use the same actor-input checks before admitting a cutoff for authoring."""
    store, ref = analyzed_project(tmp_path)
    options = GroundInput(compiler_model=None, index_transitions=False)
    checkpoint = execute_ground(store, ref, options, plan_ground(store, ref, options))
    ground = load_grounding(store, checkpoint)
    (env,) = ground.usable_environments
    evidence = ground.sampling_evidence(env)
    member = evidence.requests[0]
    empty = member.input.model_copy(
        update={"messages": ({"role": "user", "content": SECRET_REDACTION_PLACEHOLDER},)}
    )
    fake = Mock(wraps=ground)
    fake.usable_environments = ground.usable_environments
    fake.checkpoint = ground.checkpoint
    fake.sampling_evidence.return_value = evidence.model_copy(
        update={"requests": (member.model_copy(update={"input": empty}), *evidence.requests[1:])}
    )
    selected = CandidatePool.collect(fake).select(SampleInput(limit=2, turns="all"))
    assert selected.rejected_ids == (member.request_id,) and len(selected.candidates) == 1
