"""Check grouped settings and override precedence across standalone and run commands."""

from pathlib import Path

import pytest

from exp.build.analyze.contracts import AnalysisPolicy
from exp.cli.build.analysis_settings import analysis_settings, read_analysis_config
from exp.cli.build.workflow import _configuration
from exp.common.core.artifacts import JsonObject


def test_grouped_settings_shared_by_analyze_and_run(tmp_path: Path) -> None:
    """Use the same section keys in standalone and full-build configuration."""
    text = """max_usd = 2
decision_model="clef"
[tools]
clustering = "complete_link"
model = "embedder"
similarity = 0.7
[families]
clustering = "dbscan"
min_size = 8
min_neighbors = 4
[state]
enabled = true
depth = 2
route_threshold = 0.7
weight = 0.25
ambiguity = [0.40, 0.60]
max_contradictions = 1
[errors]
mode = "off"
"""
    path = tmp_path / "config.toml"
    path.write_text(text)
    document = read_analysis_config(path)
    options = analysis_settings(document, {})
    assert options.tool_clustering == "complete_link" and options.embedding_model == "embedder"
    assert options.min_family_size == 8 and options.family_min_neighbors == 4
    assert options.state_weight == 0.25 and options.state_ambiguity == (0.4, 0.6)
    assert options.state_depth == 2 and options.state_route_threshold == 0.7
    shallow = analysis_settings(document, {"state_depth": 1})
    assert shallow.state_depth == 1 and shallow.state_route_threshold == 0.5
    disabled = analysis_settings(document, {"state_enabled": False})
    assert not disabled.state_enabled and disabled.state_depth == 3
    assert options.errors == "off" and options.max_usd == 2
    path.write_text(
        "[analyze]\n"
        + text.replace("[tools]", "[analyze.tools]")
        .replace("[families]", "[analyze.families]")
        .replace("[state]", "[analyze.state]")
        .replace("[errors]", "[analyze.errors]")
    )
    run = _configuration(
        "run",
        path,
        simulator_model=None,
        compiler_model=None,
        index_transitions=None,
        review_mode=None,
        family_ids=None,
        seed=None,
        limit=None,
        max_usd=None,
    )
    assert run.analyze == options
    strict = analysis_settings(document, {"strict_state": True, "tool_similarity": 0.9})
    assert strict.strict_state and strict.state_weight is None and strict.state_ambiguity is None
    assert strict.max_state_contradictions is None and strict.tool_similarity == 0.9


def test_new_state_defaults_allow_explicit_binary_and_offline_reuse() -> None:
    """Distinguish omitted classification from an explicit binary cutoff of 0.5."""
    fresh = analysis_settings({}, {})
    assert fresh.state_ambiguity == (0.25, 0.75)
    binary = analysis_settings({"state": {"threshold": 0.5}}, {})
    assert binary.state_ambiguity is None
    assert analysis_settings({}, {}, saved=binary.policy) == binary.policy
    assert analysis_settings({}, {"state_threshold": 0.5}, saved=fresh.policy) == binary.policy
    assert analysis_settings({}, {"state_enabled": False}).state_ambiguity is None


def test_offline_override_precedence_and_incompatible_controls() -> None:
    """Allow explicit resets without silently ignoring conflicts within a layer."""
    saved = AnalysisPolicy(
        decision_model="decision",
        state_enabled=True,
        state_weight=0.1,
        state_ambiguity=(0.3, 0.7),
        max_state_contradictions=4,
    )
    options = analysis_settings(
        {"state": {"weight": "pooled", "max_contradictions": "none"}},
        {"state_ambiguity": [0.4, 0.6]},
        saved=saved,
    )
    assert options.state_weight is None and options.state_ambiguity == (0.4, 0.6)
    assert (
        options.max_state_contradictions is None
        and options.state_enabled
        and options.decision_model == "decision"
    )
    invalid: list[JsonObject] = [
        {"state": {"depth": 2}},
        {"state": {"route_threshold": 0.5}},
        {"state": {"strict": True, "weight": "pooled"}},
        {"state": {"threshold": 0.5, "ambiguity": [0.4, 0.6]}},
        {"state": {"ambiguity": [0.7, 0.4]}},
        {"families": {"unsupported": "private-value"}},
        {"tools": {"model": "other"}},
        {"gateway": {"key_env": "private-value"}},
    ]
    for case in invalid:
        with pytest.raises(ValueError) as error:
            analysis_settings(case, {}, saved=saved)
        assert "private-value" not in str(error.value)


def test_only_new_state_collection_can_set_the_depth_and_gate() -> None:
    """Require an enabled hierarchy and a positive threshold on its parent scores."""
    enabled = analysis_settings({}, {"state_enabled": True})
    assert enabled.state_depth == 3 and enabled.state_route_threshold == 0.5
    invalid: list[JsonObject] = [
        {"state_depth": 2, "state_enabled": False},
        {"state_enabled": True, "state_depth": 1, "state_route_threshold": 0.9},
        {"state_enabled": True, "state_depth": 4},
        {"state_enabled": True, "state_depth": True},
        {"state_enabled": True, "state_route_threshold": 0.0},
        {"state_enabled": True, "state_route_threshold": True},
    ]
    for case in invalid:
        with pytest.raises(ValueError):
            analysis_settings({}, case)


def test_vocabulary_paths_follow_their_own_configuration_source(tmp_path: Path) -> None:
    """Resolve nested and standalone TOML beside the config, with CLI paths relative to cwd."""
    config = tmp_path / "build.toml"
    config.write_text(
        '[analyze.state]\nvocabulary="state.toml"\n[analyze.errors]\nvocabulary="actor.toml"\n'
    )
    run = _configuration(
        "run",
        config,
        simulator_model=None,
        compiler_model=None,
        index_transitions=None,
        review_mode=None,
        family_ids=None,
        seed=None,
        limit=None,
        max_usd=None,
    )
    assert run.analyze
    assert run.analyze.state_vocabulary == tmp_path / "state.toml"
    assert run.analyze.error_vocabulary == tmp_path / "actor.toml"
    config.write_text('[state]\nvocabulary="state.toml"\n[errors]\nvocabulary="actor.toml"\n')
    document = read_analysis_config(config)
    assert analysis_settings(document, {}, config_path=config) == run.analyze
    override = analysis_settings(document, {"state_vocabulary": "new.toml"}, config_path=config)
    assert override.state_vocabulary == Path("new.toml")
    assert override.error_vocabulary == tmp_path / "actor.toml"
    with pytest.raises(ValueError, match="saved questions"):
        analysis_settings(document, {}, saved=run.analyze.policy, config_path=config)
