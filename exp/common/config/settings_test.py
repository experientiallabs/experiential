"""Tests for project-local telemetry and command-budget settings under `.exp/settings.toml`."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from exp.common.config.settings import (
    DEFAULT_COMMAND_BUDGET_USD,
    GatewayResourceSettings,
    ensure_telemetry_anonymous_id,
    load_settings,
    resolve_command_budget_usd,
    save_settings,
    set_maximum_command_cost_usd,
    set_telemetry_enabled,
    settings_path,
)


def test_gateway_resource_setting_survives_other_settings_updates(tmp_path: Path) -> None:
    """The single settings file preserves existing fields and the explicit resource budget."""
    settings = load_settings(tmp_path)
    settings.gateway = GatewayResourceSettings(
        budget_snapshot_max_bytes=128 * 1024 * 1024,
        serving_snapshot_max_bytes=256 * 1024 * 1024,
    )
    save_settings(settings, tmp_path)
    set_telemetry_enabled(False, tmp_path)
    set_maximum_command_cost_usd(2.5, tmp_path)
    loaded = load_settings(tmp_path)
    assert loaded.gateway.budget_snapshot_max_bytes == 128 * 1024 * 1024
    assert loaded.gateway.serving_snapshot_max_bytes == 256 * 1024 * 1024
    assert not loaded.telemetry.enabled and loaded.commands.maximum_cost_usd == 2.5


def test_gateway_serving_resource_default_is_separate_from_authoring() -> None:
    """Raising the authoring limit never silently raises the serving resource policy."""
    settings = GatewayResourceSettings(budget_snapshot_max_bytes=128 * 1024 * 1024)
    assert settings.serving_snapshot_max_bytes == 64 * 1024 * 1024


@pytest.mark.parametrize("value", [True, False, 0, -1, 1.5, float("inf"), "123", 2**63])
def test_gateway_serving_resource_limit_is_strict_positive(value: object) -> None:
    """Unsafe resource settings fail before opening a snapshot or doing gateway work."""
    with pytest.raises(ValueError):
        GatewayResourceSettings.model_validate({"serving_snapshot_max_bytes": value})


def test_invalid_serving_resource_file_names_setting_and_repair(tmp_path: Path) -> None:
    """A bad serving policy points to the selected root, not an unrelated user setting."""
    settings_path(tmp_path).write_text("[gateway]\nserving_snapshot_max_bytes = 0\n")
    with pytest.raises(ValueError) as error:
        load_settings(tmp_path)
    assert str(settings_path(tmp_path)) in str(error.value)
    assert "serving_snapshot_max_bytes" in str(error.value)
    assert "fix the file" in str(error.value)


def test_missing_settings_defaults_to_telemetry_enabled(tmp_path: Path) -> None:
    """Enable telemetry by default on a fresh project."""
    settings = load_settings(tmp_path / ".exp")
    assert settings.telemetry.enabled is True
    assert settings.telemetry.anonymous_id is None
    assert settings.commands.maximum_cost_usd is None
    assert resolve_command_budget_usd(tmp_path / ".exp", None) == DEFAULT_COMMAND_BUDGET_USD


def test_set_maximum_command_cost_persists_with_telemetry(tmp_path: Path) -> None:
    """The command ceiling shares the settings owner without replacing telemetry state."""
    root = tmp_path / ".exp"
    set_telemetry_enabled(False, root)

    updated = set_maximum_command_cost_usd(12.5, root)

    assert updated.commands.maximum_cost_usd == 12.5
    reloaded = load_settings(root)
    assert reloaded.commands.maximum_cost_usd == 12.5
    assert reloaded.telemetry.enabled is False
    persisted = settings_path(root).read_text(encoding="utf-8")
    assert "[commands]" in persisted
    assert "maximum_cost_usd = 12.5" in persisted

    set_telemetry_enabled(True, root)
    assert load_settings(root).commands.maximum_cost_usd == 12.5


@pytest.mark.parametrize("value", [-0.01, float("inf"), float("nan")])
def test_set_maximum_command_cost_rejects_unsafe_values(tmp_path: Path, value: float) -> None:
    """Negative and non-finite limits cannot become durable spend authorization."""
    root = tmp_path / ".exp"

    with pytest.raises(ValueError):
        set_maximum_command_cost_usd(value, root)

    assert not settings_path(root).exists()


def test_set_telemetry_enabled_writes_project_settings(tmp_path: Path) -> None:
    """Round-trip the requested telemetry preference through project settings."""
    root = tmp_path / ".exp"
    set_telemetry_enabled(False, root)
    assert load_settings(root).telemetry.enabled is False
    assert "enabled = false" in settings_path(root).read_text(encoding="utf-8")


def test_ensure_telemetry_anonymous_id_persists_value(tmp_path: Path) -> None:
    """Reuse the anonymous identifier on subsequent loads."""
    root = tmp_path / ".exp"
    first = ensure_telemetry_anonymous_id(root)
    second = ensure_telemetry_anonymous_id(root)
    assert first == second
    assert re.fullmatch(r"[0-9a-f]{32}", first)


@pytest.mark.parametrize(
    "anonymous_id",
    [
        "customer@example.com",
        "0123456789ABCDEF0123456789ABCDEF",
        "0123456789abcdef0123456789abcde",
        "0123456789abcdef0123456789abcdef0",
        "01234567-89ab-cdef-0123-456789abcdef",
    ],
)
def test_invalid_or_pii_shaped_anonymous_ids_fail_closed(tmp_path: Path, anonymous_id: str) -> None:
    """Stored telemetry identity is exactly lowercase UUID hex, never arbitrary text."""
    root = tmp_path / ".exp"
    root.mkdir()
    settings_path(root).write_text(
        f'[telemetry]\nenabled = true\nanonymous_id = "{anonymous_id}"\n',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="does not match the current settings schema"):
        load_settings(root)
    with pytest.raises(ValueError, match="does not match the current settings schema"):
        ensure_telemetry_anonymous_id(root)

    assert anonymous_id in settings_path(root).read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ("not = = toml", "not valid TOML"),
        ('[telemetry]\nenabled = "sometimes"', "does not match the current settings schema"),
    ],
)
def test_refused_settings_name_the_path_and_the_repair(
    tmp_path: Path, payload: str, expected: str
) -> None:
    """Identify the invalid settings file and explain how to recover."""
    root = tmp_path / ".exp"
    root.mkdir()
    settings_path(root).write_text(payload, encoding="utf-8")
    with pytest.raises(ValueError) as excinfo:
        load_settings(root)
    message = str(excinfo.value)
    assert expected in message
    assert str(settings_path(root)) in message
    assert "delete it and rerun the command" in message


def test_non_utf8_settings_name_the_path_and_the_repair(tmp_path: Path) -> None:
    """Give a repair instruction for settings that are not valid UTF-8."""
    root = tmp_path / ".exp"
    root.mkdir()
    settings_path(root).write_bytes(b'[telemetry]\nanonymous_id = "\x93anonymous\x94"\n')
    with pytest.raises(ValueError) as excinfo:
        load_settings(root)
    message = str(excinfo.value)
    assert "not valid TOML" in message
    assert str(settings_path(root)) in message
    assert "delete it and rerun the command" in message


def test_telemetry_write_drops_unknown_model_role_settings(tmp_path: Path) -> None:
    """A telemetry write persists the current settings shape only, dropping unknown sections."""
    root = tmp_path / ".exp"
    root.mkdir()
    settings_path(root).write_text(
        """
[telemetry]
enabled = true
anonymous_id = "0123456789abcdef0123456789abcdef"

[models.worker]
provider = "openai"
model = "legacy-model"
""".strip()
        + "\n",
        encoding="utf-8",
    )

    loaded = load_settings(root)
    assert loaded.telemetry.anonymous_id == "0123456789abcdef0123456789abcdef"
    set_telemetry_enabled(False, root)
    rewritten = settings_path(root).read_text(encoding="utf-8")
    assert 'anonymous_id = "0123456789abcdef0123456789abcdef"' in rewritten
    assert "[models.worker]" not in rewritten
    assert "provider" not in rewritten


def test_command_budget_setting_is_used_when_the_flag_is_omitted(tmp_path: Path) -> None:
    """An explicit flag wins, then the shared setting, then the default ceiling."""
    root = tmp_path / ".exp"
    root.mkdir()
    settings_path(root).write_text(
        "[commands]\nmaximum_cost_usd = 2.5\n",
        encoding="utf-8",
    )

    assert load_settings(root).commands.maximum_cost_usd == 2.5
    assert resolve_command_budget_usd(root, None) == 2.5
    assert resolve_command_budget_usd(root, 7.0) == 7.0


def test_telemetry_write_preserves_command_budget(tmp_path: Path) -> None:
    """A telemetry write keeps the shared command-budget ceiling."""
    root = tmp_path / ".exp"
    root.mkdir()
    settings_path(root).write_text(
        "[telemetry]\nenabled = true\n\n[commands]\nmaximum_cost_usd = 4.5\n",
        encoding="utf-8",
    )

    set_telemetry_enabled(False, root)

    loaded = load_settings(root)
    assert loaded.telemetry.enabled is False
    assert loaded.commands.maximum_cost_usd == 4.5


def test_nonfinite_command_budget_fails_closed(tmp_path: Path) -> None:
    """A shared command-budget ceiling must stay a finite positive number."""
    root = tmp_path / ".exp"
    root.mkdir()
    settings_path(root).write_text(
        "[commands]\nmaximum_cost_usd = inf\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="does not match the current settings schema"):
        load_settings(root)
