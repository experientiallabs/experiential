"""Project-local settings stored under the selected harness root."""

from __future__ import annotations

import math
import tomllib
import uuid
from pathlib import Path

import tomli_w
from pydantic import BaseModel, Field, ValidationError, field_validator

from exp.common.config.paths import ARTIFACT_DIR
from exp.common.core.files import write_text_atomic
from exp.common.core.locks import file_write_lock

SETTINGS_FILENAME = "settings.toml"
DEFAULT_COMMAND_BUDGET_USD = 50.0


class TelemetrySettings(BaseModel):
    """Usage telemetry preferences for this harness project.

    Attributes:
        enabled: Whether usage telemetry is enabled. Defaults to True.
        anonymous_id: Anonymous identifier used to group telemetry events. Minimum length 32,
            maximum length 32.
    """

    enabled: bool = True
    anonymous_id: str | None = Field(
        default=None,
        min_length=32,
        max_length=32,
        pattern=r"^[0-9a-f]{32}$",
    )


class CommandBudgetSettings(BaseModel):
    """User-owned authorization ceiling shared by every paid CLI command.

    Attributes:
        maximum_cost_usd: Per-command warning threshold in USD. None uses the shared default.
            At least 0.
    """

    maximum_cost_usd: float | None = Field(default=None, ge=0)

    @field_validator("maximum_cost_usd")
    @classmethod
    def _require_finite(cls, value: float | None) -> float | None:
        """Reject a non-finite shared command-budget ceiling.

        Args:
            value: Parsed optional USD ceiling.

        Returns:
            The finite optional USD ceiling.

        Raises:
            ValueError: The configured ceiling is not finite.
        """
        if value is not None and not math.isfinite(value):
            raise ValueError("command budget must be finite")
        return value


class GatewayResourceSettings(BaseModel):
    """Operator-owned local gateway resource budgets, not catalog validity limits.

    Attributes:
        budget_snapshot_max_bytes: Authoring-only bound for pool or deployment budget
            snapshots. Defaults to 64 MiB; a strict integer from 1 through 2^63-1.
        serving_snapshot_max_bytes: Independent per-file bound when classifying normalized
            and authored serving snapshots. Defaults to 64 MiB; a strict integer from
            1 through 2^63-1. Oversized files fail closed, never become unchained.
    """

    budget_snapshot_max_bytes: int = Field(
        default=64 * 1024 * 1024, strict=True, ge=1, le=2**63 - 1
    )
    serving_snapshot_max_bytes: int = Field(
        default=64 * 1024 * 1024, strict=True, ge=1, le=2**63 - 1
    )


class ProjectSettings(BaseModel):
    """Local telemetry preference and optional shared command-budget ceiling.

    Attributes:
        gateway: Local snapshot resource limits, defaulting to bounded gateway settings.
        telemetry: Local preference for usage reporting.
        commands: Local warning threshold for paid commands.
    """

    telemetry: TelemetrySettings = Field(default_factory=TelemetrySettings)
    commands: CommandBudgetSettings = Field(default_factory=CommandBudgetSettings)
    gateway: GatewayResourceSettings = Field(default_factory=GatewayResourceSettings)


def settings_path(root: str | Path = ARTIFACT_DIR) -> Path:
    """Return the local EXP settings path."""
    return Path(root) / SETTINGS_FILENAME


_SETTINGS_REPAIR = "fix the file, or delete it and rerun the command to use default settings"
"""How to recover a settings file this loader refuses. Every raise below names it.

Settings commands read the file before changing it, so a malformed file must be repaired or
removed before local defaults can be used.
"""


def load_settings(root: str | Path = ARTIFACT_DIR) -> ProjectSettings:
    """Read `<root>/settings.toml`, defaulting when it does not exist.

    Raises:
        ValueError: The file exists but cannot be read, is not valid TOML, or does not match the
            current settings schema. The message names the path and the repair.
    """
    path = settings_path(root)
    if not path.exists():
        return ProjectSettings()
    try:
        with path.open("rb") as fh:
            data = tomllib.load(fh)
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as exc:
        # A TOML document is UTF-8 by definition, so bytes that do not decode are the same
        # "not valid TOML" answer; `tomllib.load` decodes before it parses, and the raw
        # UnicodeDecodeError names neither the file nor the way out.
        raise ValueError(f"{path} is not valid TOML ({exc}); {_SETTINGS_REPAIR}") from exc
    except OSError as exc:
        raise ValueError(f"{path} could not be read ({exc}); {_SETTINGS_REPAIR}") from exc
    try:
        return ProjectSettings.model_validate(data)
    except ValidationError as exc:
        raise ValueError(
            f"{path} does not match the current settings schema ({exc}); {_SETTINGS_REPAIR}"
        ) from exc


def save_settings(settings: ProjectSettings, root: str | Path = ARTIFACT_DIR) -> None:
    """Atomically persist the project-local EXP settings.

    Args:
        settings: Validated settings to persist.
        root: Directory that owns the settings file.
    """
    path = settings_path(root)
    data = settings.model_dump(mode="json", exclude_none=True)
    write_text_atomic(path, tomli_w.dumps(data))


def set_maximum_command_cost_usd(
    maximum_cost_usd: float,
    root: str | Path = ARTIFACT_DIR,
) -> ProjectSettings:
    """Persist the maximum conservative estimate allowed for one command.

    Args:
        maximum_cost_usd: Finite nonnegative per-command ceiling in USD.
        root: Directory that owns the settings file.

    Returns:
        The updated settings.

    Raises:
        ValueError: The ceiling is negative or non-finite.
    """
    command_budget = CommandBudgetSettings(maximum_cost_usd=maximum_cost_usd)
    path = settings_path(root)
    with file_write_lock(path, what="command spending settings"):
        settings = load_settings(root)
        settings.commands = command_budget
        save_settings(settings, root)
    return settings


def set_telemetry_enabled(enabled: bool, root: str | Path = ARTIFACT_DIR) -> ProjectSettings:
    """Persist an explicit product-telemetry preference.

    Args:
        enabled: Whether product telemetry is allowed.
        root: Directory that owns the settings file.

    Returns:
        The updated settings.
    """
    path = settings_path(root)
    with file_write_lock(path, what="product telemetry settings"):
        settings = load_settings(root)
        settings.telemetry.enabled = enabled
        save_settings(settings, root)
    return settings


def ensure_telemetry_anonymous_id(root: str | Path = ARTIFACT_DIR) -> str:
    """Return the stable local anonymous ID, creating it only when needed.

    Args:
        root: Directory that owns the settings file.

    Returns:
        The stable anonymous identifier.
    """
    path = settings_path(root)
    with file_write_lock(path, what="product telemetry identity"):
        settings = load_settings(root)
        if settings.telemetry.anonymous_id is None:
            settings.telemetry.anonymous_id = uuid.uuid4().hex
            save_settings(settings, root)
    assert settings.telemetry.anonymous_id is not None
    return settings.telemetry.anonymous_id


def resolve_command_budget_usd(root: str | Path, explicit: float | None) -> float:
    """Return the explicit ceiling, the shared command-budget setting, or the default.

    Args:
        root: Directory that owns the settings file.
        explicit: Caller-supplied ceiling, or ``None`` to use the shared setting.

    Returns:
        Finite nonnegative spend ceiling in US dollars.
    """
    if explicit is not None:
        return explicit
    configured = load_settings(root).commands.maximum_cost_usd
    return DEFAULT_COMMAND_BUDGET_USD if configured is None else configured
