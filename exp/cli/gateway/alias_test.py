"""Tests for direct and project gateway alias commands."""

from __future__ import annotations

from pathlib import Path

from click import unstyle
from typer.testing import CliRunner

from exp.cli.app import app
from exp.common.models import (
    BillingSource,
    load_model_catalog,
)


def test_direct_alias_uses_provider_certification_for_tool_streaming(
    tmp_path: Path,
) -> None:
    """Alias authoring never infers raw argument streaming from model tool support alone."""
    runner = CliRunner()
    commands = (
        ["config", "gateway", "init", "--root", str(tmp_path), "--json"],
        [
            "config",
            "gateway",
            "provider",
            "add",
            "oai",
            "--provider",
            "openai",
            "--credential-env",
            "OPENAI_API_KEY",
            "--root",
            str(tmp_path),
            "--non-interactive",
            "--json",
        ],
        [
            "config",
            "gateway",
            "provider",
            "add",
            "custom",
            "--provider",
            "openai-compatible",
            "--base-url",
            "https://custom.example.test/v1",
            "--root",
            str(tmp_path),
            "--non-interactive",
            "--json",
        ],
        [
            "config",
            "gateway",
            "provider",
            "add",
            "google",
            "--provider",
            "gemini",
            "--credential-env",
            "GEMINI_API_KEY",
            "--root",
            str(tmp_path),
            "--non-interactive",
            "--json",
        ],
    )
    for command in commands:
        result = runner.invoke(app, command)
        assert result.exit_code == 0, result.output
    for alias, deployment in (
        ("oai-tools", "oai:gpt-fixture"),
        ("gemini-tools", "google:gemini-fixture"),
    ):
        result = runner.invoke(
            app,
            [
                "config",
                "gateway",
                "alias",
                "create",
                alias,
                "--deployment",
                deployment,
                "--exact-model",
                alias,
                "--supports-tools",
                "--root",
                str(tmp_path),
                "--non-interactive",
                "--json",
            ],
        )
        assert result.exit_code == 0, result.output
    custom = runner.invoke(
        app,
        [
            "config",
            "gateway",
            "alias",
            "create",
            "custom-tools",
            "--deployment",
            "custom:custom-fixture",
            "--exact-model",
            "custom-tools",
            "--supports-tools",
            "--supports-streaming-tool-arguments",
            "--root",
            str(tmp_path),
            "--non-interactive",
            "--json",
        ],
    )
    assert custom.exit_code == 0, custom.output
    updated = runner.invoke(
        app,
        [
            "config",
            "gateway",
            "alias",
            "update",
            "custom-tools",
            "--deployment",
            "custom:custom-fixture",
            "--exact-model",
            "custom-tools",
            "--supports-tools",
            "--root",
            str(tmp_path),
            "--non-interactive",
            "--json",
        ],
    )
    assert updated.exit_code == 0, updated.output

    catalog = load_model_catalog(tmp_path / "models.toml")
    assert catalog.models["oai-tools"].gateway is not None
    assert catalog.models["gemini-tools"].gateway is not None
    assert catalog.models["custom-tools"].gateway is not None
    assert catalog.models["oai-tools"].gateway.capabilities.supports_streaming_tool_arguments
    assert not catalog.models["gemini-tools"].gateway.capabilities.supports_streaming_tool_arguments
    assert catalog.models["custom-tools"].gateway.capabilities.supports_streaming_tool_arguments

    replaced = runner.invoke(
        app,
        [
            "config",
            "gateway",
            "provider",
            "update",
            "custom",
            "--provider",
            "openai-compatible",
            "--base-url",
            "https://replacement.example.test/v1",
            "--root",
            str(tmp_path),
            "--non-interactive",
            "--json",
        ],
    )
    assert replaced.exit_code == 0, replaced.output
    recertified = runner.invoke(
        app,
        [
            "config",
            "gateway",
            "alias",
            "update",
            "custom-tools",
            "--deployment",
            "custom:custom-fixture",
            "--exact-model",
            "custom-tools",
            "--supports-tools",
            "--root",
            str(tmp_path),
            "--non-interactive",
            "--json",
        ],
    )
    assert recertified.exit_code == 0, recertified.output
    replaced_catalog = load_model_catalog(tmp_path / "models.toml")
    replaced_custom = replaced_catalog.models["custom-tools"]
    assert replaced_custom.gateway is not None
    assert not replaced_custom.gateway.capabilities.supports_streaming_tool_arguments


def test_direct_alias_vllm_sampling_is_authored_retained_and_revoked(tmp_path: Path) -> None:
    """CLI declarations survive same-endpoint updates but never certify a replacement.

    Args:
        tmp_path: Isolated local gateway workspace.
    """
    runner = CliRunner()
    suffix = ["--root", str(tmp_path), "--non-interactive", "--json"]
    for command in (
        ["config", "gateway", "init"],
        [
            "config",
            "gateway",
            "provider",
            "add",
            "custom",
            "--provider",
            "openai-compatible",
            "--base-url",
            "https://custom.example.test/v1",
        ],
    ):
        result = runner.invoke(app, command + suffix)
        assert result.exit_code == 0, result.output

    def author(operation: str, *flags: str) -> None:
        """Author the same direct alias through the public CLI.

        Args:
            operation: Create or update the alias.
            flags: Explicit endpoint capability declarations.
        """
        result = runner.invoke(
            app,
            [
                "config",
                "gateway",
                "alias",
                operation,
                "custom-model",
                "--deployment",
                "custom:fixture",
                "--exact-model",
                "fixture",
                *flags,
                *suffix,
            ],
        )
        assert result.exit_code == 0, result.output

    def declared() -> bool:
        """Read the current authored route declaration.

        Returns:
            Whether the CLI persisted vLLM sampling support.
        """
        gateway = load_model_catalog(tmp_path / "models.toml").models["custom-model"].gateway
        assert gateway is not None
        return gateway.capabilities.supports_vllm_sampling

    author("create", "--supports-vllm-sampling")
    assert declared()
    author("update")
    assert declared()
    author("update", "--no-supports-vllm-sampling")
    assert not declared()
    author("update", "--supports-vllm-sampling")
    replaced = runner.invoke(
        app,
        [
            "config",
            "gateway",
            "provider",
            "update",
            "custom",
            "--provider",
            "openai-compatible",
            "--base-url",
            "https://replacement.example.test/v1",
            *suffix,
        ],
    )
    assert replaced.exit_code == 0, replaced.output
    author("update")
    assert not declared()


def test_direct_alias_declares_image_capabilities_per_provider(tmp_path: Path) -> None:
    """Only a URL-fetching provider may carry a caller's remote image URL."""
    runner = CliRunner()
    commands = (
        ["config", "gateway", "init", "--root", str(tmp_path), "--json"],
        [
            "config",
            "gateway",
            "provider",
            "add",
            "oai",
            "--provider",
            "openai",
            "--credential-env",
            "OPENAI_API_KEY",
            "--root",
            str(tmp_path),
            "--non-interactive",
            "--json",
        ],
        [
            "config",
            "gateway",
            "provider",
            "add",
            "google",
            "--provider",
            "gemini",
            "--credential-env",
            "GEMINI_API_KEY",
            "--root",
            str(tmp_path),
            "--non-interactive",
            "--json",
        ],
    )
    for command in commands:
        result = runner.invoke(app, command)
        assert result.exit_code == 0, result.output
    for alias, deployment in (("oai-vision", "oai:gpt-fixture"), ("gem-vision", "google:gem")):
        created = runner.invoke(
            app,
            [
                "config",
                "gateway",
                "alias",
                "create",
                alias,
                "--deployment",
                deployment,
                "--exact-model",
                alias,
                "--supports-image-input",
                "--root",
                str(tmp_path),
                "--non-interactive",
                "--json",
            ],
        )
        assert created.exit_code == 0, created.output
    text_only = runner.invoke(
        app,
        [
            "config",
            "gateway",
            "alias",
            "create",
            "oai-text",
            "--deployment",
            "oai:gpt-fixture",
            "--exact-model",
            "oai-text",
            "--root",
            str(tmp_path),
            "--non-interactive",
            "--json",
        ],
    )
    assert text_only.exit_code == 0, text_only.output

    catalog = load_model_catalog(tmp_path / "models.toml")
    declarations: dict[str, tuple[bool, bool]] = {}
    for alias in ("oai-vision", "gem-vision", "oai-text"):
        gateway = catalog.models[alias].gateway
        assert gateway is not None
        declarations[alias] = (
            gateway.capabilities.supports_image_input,
            gateway.capabilities.supports_image_url_input,
        )
    assert declarations == {
        "oai-vision": (True, True),
        "gem-vision": (True, False),
        "oai-text": (False, False),
    }

    inline_only = runner.invoke(
        app,
        [
            "config",
            "gateway",
            "alias",
            "update",
            "gem-vision",
            "--deployment",
            "google:gem",
            "--exact-model",
            "gem-vision",
            "--supports-image-input",
            "--supports-image-url-input",
            "--root",
            str(tmp_path),
            "--non-interactive",
            "--json",
        ],
    )
    assert inline_only.exit_code != 0
    assert "inline image bytes only" in inline_only.output


def test_direct_alias_declares_pdf_capabilities_per_provider(tmp_path: Path) -> None:
    """Only a URL-fetching wire may carry a caller's remote PDF URL.

    An Azure connection is inline-only for its OpenAI deployments but resolves
    a known Anthropic model to the native Messages wire, which fetches URLs.
    """
    runner = CliRunner()
    commands = (
        ["config", "gateway", "init", "--root", str(tmp_path), "--json"],
        [
            "config",
            "gateway",
            "provider",
            "add",
            "foundry",
            "--provider",
            "azure",
            "--base-url",
            "https://resource.services.ai.azure.com/models",
            "--credential-env",
            "AZURE_FOUNDRY_API_KEY",
            "--api-version",
            "2024-05-01-preview",
            "--root",
            str(tmp_path),
            "--non-interactive",
            "--json",
        ],
        [
            "config",
            "gateway",
            "provider",
            "add",
            "claude",
            "--provider",
            "anthropic",
            "--credential-env",
            "ANTHROPIC_API_KEY",
            "--root",
            str(tmp_path),
            "--non-interactive",
            "--json",
        ],
        [
            "config",
            "gateway",
            "provider",
            "add",
            "google",
            "--provider",
            "gemini",
            "--credential-env",
            "GEMINI_API_KEY",
            "--root",
            str(tmp_path),
            "--non-interactive",
            "--json",
        ],
    )
    for command in commands:
        result = runner.invoke(app, command)
        assert result.exit_code == 0, result.output
    for alias, deployment in (
        ("claude-docs", "claude:claude-fixture"),
        ("gem-docs", "google:gem"),
        ("foundry-claude-docs", "foundry:claude-sonnet-4-6"),
        ("foundry-gpt-docs", "foundry:gpt-5-mini"),
    ):
        created = runner.invoke(
            app,
            [
                "config",
                "gateway",
                "alias",
                "create",
                alias,
                "--deployment",
                deployment,
                "--exact-model",
                alias,
                "--supports-pdf-input",
                "--root",
                str(tmp_path),
                "--non-interactive",
                "--json",
            ],
        )
        assert created.exit_code == 0, created.output
    text_only = runner.invoke(
        app,
        [
            "config",
            "gateway",
            "alias",
            "create",
            "gem-text",
            "--deployment",
            "google:gem",
            "--exact-model",
            "gem-text",
            "--root",
            str(tmp_path),
            "--non-interactive",
            "--json",
        ],
    )
    assert text_only.exit_code == 0, text_only.output

    catalog = load_model_catalog(tmp_path / "models.toml")
    declarations: dict[str, tuple[bool, bool]] = {}
    for alias in ("claude-docs", "gem-docs", "gem-text", "foundry-claude-docs", "foundry-gpt-docs"):
        gateway = catalog.models[alias].gateway
        assert gateway is not None
        declarations[alias] = (
            gateway.capabilities.supports_pdf_input,
            gateway.capabilities.supports_pdf_url_input,
        )
    assert declarations == {
        "claude-docs": (True, True),
        "gem-docs": (True, False),
        "gem-text": (False, False),
        "foundry-claude-docs": (True, True),
        "foundry-gpt-docs": (True, False),
    }

    inline_only = runner.invoke(
        app,
        [
            "config",
            "gateway",
            "alias",
            "update",
            "gem-docs",
            "--deployment",
            "google:gem",
            "--exact-model",
            "gem-docs",
            "--supports-pdf-input",
            "--supports-pdf-url-input",
            "--root",
            str(tmp_path),
            "--non-interactive",
            "--json",
        ],
    )
    assert inline_only.exit_code != 0
    assert "inline PDF bytes only" in inline_only.output

    url_without_pdf = runner.invoke(
        app,
        [
            "config",
            "gateway",
            "alias",
            "update",
            "claude-docs",
            "--deployment",
            "claude:claude-fixture",
            "--exact-model",
            "claude-docs",
            "--supports-pdf-url-input",
            "--root",
            str(tmp_path),
            "--non-interactive",
            "--json",
        ],
    )
    assert url_without_pdf.exit_code != 0
    # Rich wraps the error panel to the terminal width and colours option
    # names when a terminal is detected, so compare without any layout.
    flattened = "".join(unstyle(url_without_pdf.output).split()).replace("│", "")
    assert "requires--supports-pdf-input" in flattened


def test_direct_alias_preserves_tool_streaming_across_credential_env_rotation(
    tmp_path: Path,
) -> None:
    """Credential locator rotation retains the same endpoint's explicit declaration."""
    runner = CliRunner()
    commands = (
        ["config", "gateway", "init", "--root", str(tmp_path), "--json"],
        [
            "config",
            "gateway",
            "provider",
            "add",
            "custom",
            "--provider",
            "openai-compatible",
            "--base-url",
            "https://custom.example.test/v1",
            "--credential-env",
            "OLD_CUSTOM_API_KEY",
            "--root",
            str(tmp_path),
            "--non-interactive",
            "--json",
        ],
        [
            "config",
            "gateway",
            "alias",
            "create",
            "custom-tools",
            "--deployment",
            "custom:custom-fixture",
            "--exact-model",
            "custom-tools",
            "--supports-tools",
            "--supports-streaming-tool-arguments",
            "--root",
            str(tmp_path),
            "--non-interactive",
            "--json",
        ],
    )
    for command in commands:
        result = runner.invoke(app, command)
        assert result.exit_code == 0, result.output

    rotated = runner.invoke(
        app,
        [
            "config",
            "gateway",
            "provider",
            "update",
            "custom",
            "--provider",
            "openai-compatible",
            "--base-url",
            "https://custom.example.test/v1",
            "--credential-env",
            "NEW_CUSTOM_API_KEY",
            "--root",
            str(tmp_path),
            "--non-interactive",
            "--json",
        ],
    )
    assert rotated.exit_code == 0, rotated.output
    updated = runner.invoke(
        app,
        [
            "config",
            "gateway",
            "alias",
            "update",
            "custom-tools",
            "--deployment",
            "custom:custom-fixture-v2",
            "--exact-model",
            "custom-tools",
            "--supports-tools",
            "--root",
            str(tmp_path),
            "--non-interactive",
            "--json",
        ],
    )
    assert updated.exit_code == 0, updated.output

    catalog = load_model_catalog(tmp_path / "models.toml")
    custom = catalog.models["custom-tools"]
    assert catalog.connections["custom"].api_key_env == "NEW_CUSTOM_API_KEY"
    assert custom.gateway is not None
    assert custom.gateway.capabilities.supports_streaming_tool_arguments


def test_direct_alias_rejects_an_unknown_provider_connection_cleanly(tmp_path: Path) -> None:
    """A deployment typo is a stable CLI usage error, never an unhandled mapping failure."""
    runner = CliRunner()
    initialized = runner.invoke(
        app,
        ["config", "gateway", "init", "--root", str(tmp_path), "--json"],
    )
    assert initialized.exit_code == 0, initialized.output

    result = runner.invoke(
        app,
        [
            "config",
            "gateway",
            "alias",
            "create",
            "typo",
            "--deployment",
            "missing:model",
            "--exact-model",
            "model",
            "--root",
            str(tmp_path),
            "--non-interactive",
            "--json",
        ],
    )

    assert result.exit_code == 2
    assert "unknown provider connection 'missing'" in result.output


def test_project_alias_rejects_deployment_billing_source(tmp_path: Path) -> None:
    """Credential ownership cannot be falsely attributed to a project target."""
    result = CliRunner().invoke(
        app,
        [
            "config",
            "gateway",
            "alias",
            "create",
            "project-model",
            "--project",
            "project-one",
            "--billing-source",
            BillingSource.HOST_MANAGED.value,
            "--root",
            str(tmp_path),
            "--non-interactive",
            "--json",
        ],
    )

    assert result.exit_code == 2
    output_text = " ".join(unstyle(result.output).replace("│", " ").split())
    assert "--billing-source applies only to direct --deployment aliases" in output_text


def test_direct_alias_declares_video_capabilities_per_provider(tmp_path: Path) -> None:
    """Video is admitted only on providers with a video wire; URLs only where fetched."""
    runner = CliRunner()
    common = ["--root", str(tmp_path), "--non-interactive", "--json"]
    commands = (
        ["config", "gateway", "init", "--root", str(tmp_path), "--json"],
        ["config", "gateway", "provider", "add", "oai", "--provider", "openai"]
        + ["--credential-env", "OPENAI_API_KEY"]
        + common,
        ["config", "gateway", "provider", "add", "google", "--provider", "gemini"]
        + ["--credential-env", "GEMINI_API_KEY"]
        + common,
        ["config", "gateway", "provider", "add", "aws", "--provider", "bedrock"]
        + ["--credential-env", "AWS_SECRET_ACCESS_KEY", "--access-key-id-env"]
        + ["AWS_ACCESS_KEY_ID", "--region", "us-east-1"]
        + common,
    )
    for command in commands:
        result = runner.invoke(app, command)
        assert result.exit_code == 0, result.output

    def create(alias: str, deployment: str, *flags: str) -> int:
        """Create one alias with the given video flags and return the exit code."""
        created = runner.invoke(
            app,
            ["config", "gateway", "alias", "create", alias, "--deployment", deployment]
            + ["--exact-model", alias, *flags]
            + common,
        )
        return created.exit_code

    assert create("gem-video", "google:gem", "--supports-video-input") == 0
    assert create("nova-video", "aws:nova", "--supports-video-input") == 0
    assert create("oai-video", "oai:gpt-fixture", "--supports-video-input") != 0
    assert (
        create(
            "nova-url",
            "aws:nova",
            "--supports-video-input",
            "--supports-video-url-input",
        )
        != 0
    )
    assert create("gem-text", "google:gem", "--supports-video-url-input") != 0

    catalog = load_model_catalog(tmp_path / "models.toml")
    declarations: dict[str, tuple[bool, bool]] = {}
    for alias in ("gem-video", "nova-video"):
        gateway = catalog.models[alias].gateway
        assert gateway is not None
        declarations[alias] = (
            gateway.capabilities.supports_video_input,
            gateway.capabilities.supports_video_url_input,
        )
    assert declarations == {"gem-video": (True, True), "nova-video": (True, False)}
    assert "oai-video" not in catalog.models


def test_direct_alias_declares_media_handle_input_per_provider(tmp_path: Path) -> None:
    """Handles are admitted only with a media flag and only on a provider with a handle wire."""
    runner = CliRunner()
    common = ["--root", str(tmp_path), "--non-interactive", "--json"]
    commands = (
        ["config", "gateway", "init", "--root", str(tmp_path), "--json"],
        ["config", "gateway", "provider", "add", "oai", "--provider", "openai"]
        + ["--credential-env", "OPENAI_API_KEY"]
        + common,
        ["config", "gateway", "provider", "add", "orx", "--provider", "openrouter"]
        + ["--credential-env", "OPENROUTER_API_KEY"]
        + common,
    )
    for command in commands:
        result = runner.invoke(app, command)
        assert result.exit_code == 0, result.output

    def create(alias: str, deployment: str, *flags: str) -> int:
        """Create one alias with the given handle flags and return the exit code."""
        created = runner.invoke(
            app,
            ["config", "gateway", "alias", "create", alias, "--deployment", deployment]
            + ["--exact-model", alias, *flags]
            + common,
        )
        return created.exit_code

    assert (
        create(
            "oai-handles",
            "oai:gpt-fixture",
            "--supports-image-input",
            "--supports-media-handle-input",
        )
        == 0
    )
    assert create("oai-plain", "oai:gpt-fixture", "--supports-image-input") == 0
    assert create("oai-no-media", "oai:gpt-fixture", "--supports-media-handle-input") != 0
    assert (
        create(
            "orx-handles",
            "orx:openai/gpt-fixture",
            "--supports-image-input",
            "--supports-media-handle-input",
        )
        != 0
    )

    catalog = load_model_catalog(tmp_path / "models.toml")
    declarations: dict[str, bool] = {}
    for alias in ("oai-handles", "oai-plain"):
        gateway = catalog.models[alias].gateway
        assert gateway is not None
        declarations[alias] = gateway.capabilities.supports_media_handle_input
    assert declarations == {"oai-handles": True, "oai-plain": False}
    assert "oai-no-media" not in catalog.models
    assert "orx-handles" not in catalog.models


def test_direct_alias_declares_audio_capability_per_provider(tmp_path: Path) -> None:
    """Audio is admitted only on providers whose wire carries a servable clip."""
    runner = CliRunner()
    common = ["--root", str(tmp_path), "--non-interactive", "--json"]
    commands = (
        ["config", "gateway", "init", "--root", str(tmp_path), "--json"],
        ["config", "gateway", "provider", "add", "oai", "--provider", "openai"]
        + ["--credential-env", "OPENAI_API_KEY"]
        + common,
        ["config", "gateway", "provider", "add", "router", "--provider", "openrouter"]
        + ["--credential-env", "OPENROUTER_API_KEY"]
        + common,
        ["config", "gateway", "provider", "add", "google", "--provider", "gemini"]
        + ["--credential-env", "GEMINI_API_KEY"]
        + common,
        ["config", "gateway", "provider", "add", "claude", "--provider", "anthropic"]
        + ["--credential-env", "ANTHROPIC_API_KEY"]
        + common,
        ["config", "gateway", "provider", "add", "aws", "--provider", "bedrock"]
        + ["--credential-env", "AWS_SECRET_ACCESS_KEY", "--access-key-id-env"]
        + ["AWS_ACCESS_KEY_ID", "--region", "us-east-1"]
        + common,
    )
    for command in commands:
        result = runner.invoke(app, command)
        assert result.exit_code == 0, result.output

    def create(alias: str, deployment: str, *flags: str) -> int:
        """Create one alias with the given audio flags and return the exit code."""
        created = runner.invoke(
            app,
            ["config", "gateway", "alias", "create", alias, "--deployment", deployment]
            + ["--exact-model", alias, *flags]
            + common,
        )
        return created.exit_code

    assert create("router-audio", "router:openai/gpt-audio-mini", "--supports-audio-input") == 0
    assert create("gem-audio", "google:gemini-3-flash-preview", "--supports-audio-input") == 0
    assert create("gem-text", "google:gemini-3-flash-preview") == 0
    assert create("oai-audio", "oai:gpt-audio-mini", "--supports-audio-input") != 0
    assert create("claude-audio", "claude:claude-fixture", "--supports-audio-input") != 0
    assert create("nova-audio", "aws:nova", "--supports-audio-input") != 0

    catalog = load_model_catalog(tmp_path / "models.toml")
    declarations: dict[str, bool] = {}
    for alias in ("router-audio", "gem-audio", "gem-text"):
        gateway = catalog.models[alias].gateway
        assert gateway is not None
        declarations[alias] = gateway.capabilities.supports_audio_input
    assert declarations == {"router-audio": True, "gem-audio": True, "gem-text": False}
    assert {"oai-audio", "claude-audio", "nova-audio"}.isdisjoint(catalog.models)
