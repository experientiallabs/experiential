"""Project configuration contracts and immutable SQLite configuration versions."""

from __future__ import annotations

from typing import Literal

from exp.common.core.artifacts import (
    ArtifactId,
    ContractModel,
    SecretBoundaryError,
    assert_secret_free,
    canonical_json_bytes,
)
from exp.common.project.config_sqlite import read_config, write_config
from exp.common.project.paths import ProjectPaths


class ProjectConfigError(ValueError):
    """A project configuration file was absent, malformed, or violated its local contract."""


class ProjectConfig(ContractModel):
    """Local identity and metadata shared by the gateway and trace preparation.

    Attributes:
        schema_version: Version of the project configuration contract.
        project_id: Stable identifier scoped to one local root.
        redacted_field_names: Additional field names marked private by the project.
    """

    schema_version: Literal[5] = 5
    project_id: ArtifactId
    redacted_field_names: tuple[str, ...] = ()


def load_project_config(paths: ProjectPaths, *, sha256: str | None = None) -> ProjectConfig:
    """Load current configuration or one frozen version from the shared project database.

    Args:
        paths: Root and project identity owning the configuration.
        sha256: Optional exact immutable configuration version to replay.

    Returns:
        Validated secret-free configuration.
    """
    try:
        config = ProjectConfig.model_validate_json(read_config(paths, sha256=sha256))
        assert_secret_free(config)
        if config.project_id != paths.project_id:
            raise ValueError("project configuration belongs to another project")
    except (SecretBoundaryError, ValueError) as exc:
        raise ProjectConfigError(
            f"project configuration is invalid: {exc}. "
            "Use a fresh project or restore a valid configuration."
        ) from exc
    return config


def write_project_config(paths: ProjectPaths, config: ProjectConfig) -> None:
    """Commit a new immutable configuration version and select it atomically.

    Args:
        paths: Root and project identity owning the configuration.
        config: Validated project configuration.
    """
    try:
        assert_secret_free(config)
        if config.project_id != paths.project_id:
            raise ValueError("project configuration belongs to another project")
        write_config(paths, canonical_json_bytes(config))
    except (SecretBoundaryError, ValueError) as exc:
        raise ProjectConfigError(
            f"project configuration is invalid: {exc}. "
            "Use a fresh project or restore a valid configuration."
        ) from exc
