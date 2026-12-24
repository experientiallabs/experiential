"""Provider setup CLI tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import typer
from click import unstyle
from typer.testing import CliRunner

from exp.cli.app import app
from exp.cli.providers.setup import (
    ProviderSetupOptions,
    existing_setup_connections,
    run_provider_setup,
)
from exp.cli.shared.picker_test import ScriptedConsole
from exp.common.models import (
    BillingSource,
    ConnectionConfig,
    DiscoveredModel,
    ModelCatalog,
    ModelRecord,
    ModelRoles,
    load_model_catalog,
    write_model_catalog,
)
from exp.runtime.models.providers import ProviderEndpoint

_RUNNER = CliRunner()


def test_existing_setup_preserves_bedrock_explicit_auth_metadata() -> None:
    """Re-running setup never converts an explicit Bedrock connection to ambient auth."""
    catalog = ModelCatalog(
        connections={
            "bedrock": ConnectionConfig(
                provider="bedrock",
                region="us-west-2",
                api_key_env="AWS_SECRET_ACCESS_KEY",
                aws_access_key_id_env="AWS_ACCESS_KEY_ID",
                bedrock_auth_mode="access_key_pair",
            )
        },
        models={},
    )

    connection = existing_setup_connections(catalog)[0]

    assert connection.aws_access_key_id_env == "AWS_ACCESS_KEY_ID"
    assert connection.bedrock_auth_mode == "access_key_pair"


def _connection_json(name: str, provider: str, env: str) -> str:
    """Return one concise structured connection flag value.

    Args:
        name: Local connection name.
        provider: Supported provider kind.
        env: Credential environment-variable name.

    Returns:
        JSON value accepted by ``--connection-json``.
    """
    return json.dumps({"name": name, "provider": provider, "api_key_env": env})


def _model_json(
    alias: str,
    connection: str,
    model: str,
    *,
    embeddings: bool = False,
) -> str:
    """Return one concise structured model flag value.

    Args:
        alias: Stable local model alias.
        connection: Referenced local provider connection.
        model: Exact provider-side model ID.
        embeddings: Whether this model supports embeddings.

    Returns:
        JSON value accepted by ``--model-json``.
    """
    return json.dumps(
        {
            "alias": alias,
            "connection": connection,
            "model": model,
            "capabilities": {
                "supports_embeddings": embeddings,
                "input_cost_per_million_tokens_usd": 0.1 if embeddings else None,
            },
        }
    )


@pytest.mark.parametrize("option", ["--world-model", "--judge", "--embedder"])
def test_provider_setup_rejects_workflow_flags(option: str, tmp_path: Path) -> None:
    """Unsupported role assignment fails before provider discovery or a catalog write."""
    root = tmp_path / "new"
    result = _RUNNER.invoke(app, ["config", "providers", "--root", str(root), option, "model"])
    assert result.exit_code == 2
    assert "No such option" in result.output
    assert not root.exists()


def test_noninteractive_setup_collects_many_connections_models(tmp_path: Path) -> None:
    """Automation supplies repeatable collections without role assignments.

    Args:
        tmp_path: Temporary EXP root receiving the model catalog.
    """
    root = tmp_path / ".exp"
    result = _RUNNER.invoke(
        app,
        [
            "config",
            "providers",
            "--root",
            str(root),
            "--non-interactive",
            "--connection-json",
            _connection_json("openai", "openai", "OPENAI_API_KEY"),
            "--connection-json",
            _connection_json("gemini", "gemini", "GEMINI_API_KEY"),
            "--model-json",
            _model_json("world", "openai", "world-id"),
            "--model-json",
            _model_json("judge", "openai", "judge-id"),
            "--model-json",
            _model_json("embed", "gemini", "embed-id", embeddings=True),
        ],
    )

    assert result.exit_code == 0, result.output
    catalog = load_model_catalog(root / "models.toml")
    assert tuple(sorted(catalog.connections)) == ("gemini", "openai")
    assert tuple(sorted(catalog.models)) == ("embed", "judge", "world")
    assert catalog.roles == ModelRoles()


def test_noninteractive_setup_persists_a_served_model_pin(tmp_path: Path) -> None:
    """A ``served_model_id`` key in ``--model-json`` is written to the model catalog.

    Args:
        tmp_path: Temporary EXP root receiving the model catalog.
    """
    root = tmp_path / ".exp"
    hosted = json.dumps(
        {
            "name": "hosted",
            "provider": "openai-compatible",
            "api_key_env": "HOSTED_API_KEY",
            "base_url": "https://models.example.test/v1",
        }
    )
    pinned = json.dumps(
        {
            "alias": "candidate",
            "connection": "hosted",
            "model": "deepseek-ai/DeepSeek-V4-Flash-0731",
            "served_model_id": "deepseek-v4-flash",
            "capabilities": {
                "supports_embeddings": True,
                "input_cost_per_million_tokens_usd": 0,
            },
        }
    )

    result = _RUNNER.invoke(
        app,
        [
            "config",
            "providers",
            "--root",
            str(root),
            "--non-interactive",
            "--connection-json",
            hosted,
            "--model-json",
            pinned,
        ],
    )

    assert result.exit_code == 0, result.output
    catalog = load_model_catalog(root / "models.toml")
    assert catalog.models["candidate"].model == "deepseek-ai/DeepSeek-V4-Flash-0731"
    assert catalog.models["candidate"].served_model_id == "deepseek-v4-flash"
    text = (root / "models.toml").read_text(encoding="utf-8")
    assert 'served_model_id = "deepseek-v4-flash"' in text


def test_noninteractive_setup_accepts_azure_and_bedrock_connections(tmp_path: Path) -> None:
    """Azure and Bedrock connections persist secret-free catalog fields only.

    Args:
        tmp_path: Temporary EXP root receiving the model catalog.
    """
    root = tmp_path / ".exp"
    azure = json.dumps(
        {
            "name": "azure",
            "provider": "azure",
            "api_key_env": "AZURE_OPENAI_API_KEY",
            "base_url": "https://resource.openai.azure.com",
            "api_version": "v1",
        }
    )
    bedrock = json.dumps({"name": "bedrock", "provider": "bedrock", "region": "us-east-1"})
    completion = json.dumps(
        {
            "alias": "gpt",
            "connection": "azure",
            "model": "gpt-deployment",
            "capabilities": {
                "supports_completions": True,
                "input_cost_per_million_tokens_usd": 0,
                "output_cost_per_million_tokens_usd": 0,
                "cached_input_cost_per_million_tokens_usd": 0,
                "cache_write_cost_per_million_tokens_usd": 0,
            },
        }
    )
    embed = json.dumps(
        {
            "alias": "titan",
            "connection": "bedrock",
            "model": "amazon.titan-embed-text-v2:0",
            "capabilities": {
                "supports_embeddings": True,
                "input_cost_per_million_tokens_usd": 0,
            },
        }
    )

    result = _RUNNER.invoke(
        app,
        [
            "config",
            "providers",
            "--root",
            str(root),
            "--non-interactive",
            "--connection-json",
            azure,
            "--connection-json",
            bedrock,
            "--model-json",
            completion,
            "--model-json",
            embed,
        ],
    )

    assert result.exit_code == 0, result.output
    catalog = load_model_catalog(root / "models.toml")
    assert catalog.connections["azure"].api_version == "v1"
    assert catalog.connections["bedrock"].region == "us-east-1"
    assert catalog.connections["bedrock"].api_key_env is None
    assert catalog.models["gpt"].model == "gpt-deployment"
    assert catalog.models["titan"].model == "amazon.titan-embed-text-v2:0"
    text = (root / "models.toml").read_text(encoding="utf-8")
    assert "AZURE_OPENAI_API_KEY" in text
    assert "sk-" not in text


def test_noninteractive_provider_flags_validate_without_prompts_or_writes(tmp_path: Path) -> None:
    """Repeatable --provider values are checked before any catalog write or prompt.

    Args:
        tmp_path: Temporary EXP root without provider configuration.
    """
    root = tmp_path / ".exp"
    result = _RUNNER.invoke(
        app,
        [
            "config",
            "providers",
            "--root",
            str(root),
            "--non-interactive",
            "--provider",
            "bedrock",
            "--provider",
            "openai",
            "--provider",
            "not-a-provider",
            "--provider",
            "openai",
        ],
    )

    assert result.exit_code == 2
    output = " ".join(unstyle(result.output).replace("│", " ").split())
    assert "unsupported --provider value 'not-a-provider'" in output
    assert "duplicate --provider value 'openai'" in output
    assert (
        "choose from: experiential-cloud, openai, anthropic, gemini, openrouter, "
        "openai-compatible, azure, bedrock" in output
    )
    assert "Select the providers you want to use" not in output
    assert not (root / "models.toml").exists()


def test_noninteractive_valid_providers_still_require_structured_collections(
    tmp_path: Path,
) -> None:
    """Accepted --provider flags do not invent connections or start a prompt.

    Args:
        tmp_path: Temporary EXP root without provider configuration.
    """
    result = _RUNNER.invoke(
        app,
        [
            "config",
            "providers",
            "--root",
            str(tmp_path / ".exp"),
            "--non-interactive",
            "--provider",
            "anthropic",
            "--provider",
            "openai",
        ],
    )

    assert result.exit_code == 2
    output = " ".join(unstyle(result.output).replace("│", " ").split())
    assert "at least one --connection-json" in output
    assert "Select the providers you want to use" not in output
    assert not (tmp_path / ".exp" / "models.toml").exists()


def test_explicit_providers_skip_the_opening_list_and_still_discover_models(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Named providers enter the existing setup session without the opening list.

    Args:
        tmp_path: Temporary EXP root receiving the saved catalog.
        monkeypatch: Patch fixture supplying the canonical credential.
    """
    root = tmp_path / ".exp"
    options = ProviderSetupOptions(providers=("openai",))

    console, catalog = _setup(
        root,
        "all\n\ny\n",
        monkeypatch=monkeypatch,
        options=options,
    )

    assert catalog is not None
    assert "Providers" not in unstyle(console.output)
    saved = load_model_catalog(root / "models.toml")
    assert set(saved.connections) == {"openai"}
    assert "text-embedding-3-small" in saved.models


def test_noninteractive_setup_reports_every_missing_collection(tmp_path: Path) -> None:
    """One failure lists the complete remediation instead of serial missing prompts.

    Args:
        tmp_path: Temporary EXP root without provider configuration.
    """
    result = _RUNNER.invoke(
        app,
        ["config", "providers", "--root", str(tmp_path / ".exp"), "--non-interactive"],
        color=True,
    )

    assert result.exit_code == 2
    output = " ".join(unstyle(result.output).replace("│", " ").split())
    for value in (
        "at least one --connection-json",
        "at least one --model-json",
    ):
        assert value in output
    assert not (tmp_path / ".exp" / "models.toml").exists()


def test_setup_preserves_router_candidates_and_unrelated_entries(tmp_path: Path) -> None:
    """Editing the catalog does not consume or mutate router candidate selection.

    Args:
        tmp_path: Temporary EXP root containing preserved catalog state.
    """
    root = tmp_path / ".exp"
    root.mkdir()
    write_model_catalog(
        root / "models.toml",
        ModelCatalog(
            connections={
                "router": ConnectionConfig(provider="openrouter", api_key_env="OPENROUTER_API_KEY")
            },
            models={
                "candidate": ModelRecord(
                    billing_source=BillingSource.CUSTOMER_MANAGED,
                    connection="router",
                    model="vendor/candidate",
                )
            },
            roles=ModelRoles(candidates=("candidate",), incumbent="candidate"),
        ),
    )

    result = _RUNNER.invoke(
        app,
        [
            "config",
            "providers",
            "--root",
            str(root),
            "--non-interactive",
            "--connection-json",
            _connection_json("openai", "openai", "OPENAI_API_KEY"),
            "--model-json",
            _model_json("all", "openai", "all-id", embeddings=True),
        ],
    )

    assert result.exit_code == 0, result.output
    catalog = load_model_catalog(root / "models.toml")
    assert catalog.roles.candidates == ("candidate",)
    assert catalog.roles.incumbent == "candidate"
    assert catalog.models["candidate"].model == "vendor/candidate"


def test_noninteractive_setup_authors_openai_compatible_identity_metadata(
    tmp_path: Path,
) -> None:
    """Manual JSON is the deterministic path for an identity-only compatible host.

    Args:
        tmp_path: Temporary EXP root receiving the authored catalog.
    """
    root = tmp_path / ".exp"
    connection = json.dumps(
        {
            "name": "hosted",
            "provider": "openai-compatible",
            "api_key_env": "HOSTED_API_KEY",
            "base_url": "https://models.example.test/v1",
        }
    )
    chat = json.dumps(
        {
            "alias": "hosted-chat",
            "connection": "hosted",
            "model": "hosted-chat",
            "capabilities": {
                "supports_completions": True,
                "supports_structured_output": True,
                "input_cost_per_million_tokens_usd": 1.5,
                "output_cost_per_million_tokens_usd": 2.5,
                "cached_input_cost_per_million_tokens_usd": 0,
                "cache_write_cost_per_million_tokens_usd": 0,
            },
        }
    )
    embed = json.dumps(
        {
            "alias": "hosted-embed",
            "connection": "hosted",
            "model": "hosted-embed",
            "capabilities": {
                "supports_embeddings": True,
                "input_cost_per_million_tokens_usd": 0.02,
            },
        }
    )

    result = _RUNNER.invoke(
        app,
        [
            "config",
            "providers",
            "--root",
            str(root),
            "--non-interactive",
            "--connection-json",
            connection,
            "--model-json",
            chat,
            "--model-json",
            embed,
        ],
    )

    assert result.exit_code == 0, result.output
    catalog = load_model_catalog(root / "models.toml")
    assert catalog.roles == ModelRoles()
    chat_caps = catalog.models["hosted-chat"].capabilities
    assert chat_caps is not None
    assert chat_caps.supports_completions is True
    assert chat_caps.supports_tools is None
    assert chat_caps.context_window_tokens is None
    assert catalog.models["hosted-embed"].capabilities is not None
    assert catalog.models["hosted-embed"].capabilities.supports_embeddings is True


def _setup(
    root: Path,
    answers: str,
    *,
    monkeypatch: pytest.MonkeyPatch,
    lister: _FakeLister | None = None,
    options: ProviderSetupOptions | None = None,
) -> tuple[ScriptedConsole, ModelCatalog | None]:
    """Run one scripted interactive setup session against injected provider listings.

    Args:
        root: Local EXP root receiving the catalog.
        answers: Newline-separated answers for every screen.
        monkeypatch: Patch fixture supplying canonical credentials.
        lister: Injected provider listing seam, defaulting to the OpenAI fixture.
        options: Optional provider choices or automation values.

    Returns:
        The scripted console and the committed catalog, or ``None`` when setup aborted.
    """
    monkeypatch.setenv("OPENAI_API_KEY", "openai-secret")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "anthropic-secret")
    console = ScriptedConsole(answers)
    try:
        catalog = run_provider_setup(
            root,
            options or ProviderSetupOptions(),
            non_interactive=False,
            replace=False,
            console=console,
            lister=lister or _FakeLister(),
        )
    except typer.Abort:
        return console, None
    return console, catalog


class _FakeLister:
    """One provider listing seam that answers from fixed provider catalogs."""

    def __init__(self, catalogs: dict[str, tuple[DiscoveredModel, ...]] | None = None) -> None:
        """Record what each provider publishes for the authenticated account.

        Args:
            catalogs: Per-provider model tuples, defaulting to the OpenAI fixture.
        """
        self._catalogs = catalogs or {
            "openai": (
                DiscoveredModel(provider="openai", model="gpt-5.6-luna"),
                DiscoveredModel(provider="openai", model="gpt-5.6-terra"),
                DiscoveredModel(provider="openai", model="text-embedding-3-small"),
                DiscoveredModel(provider="openai", model="text-embedding-3-large"),
                DiscoveredModel(provider="openai", model="internal-preview-model"),
            )
        }
        self.requests: list[str] = []

    def list_models(self, endpoint: ProviderEndpoint) -> tuple[DiscoveredModel, ...]:
        """Answer one listing call for the requested provider.

        Args:
            endpoint: Provider kind, credential, and optional base URL setup resolved.

        Returns:
            The models this provider publishes in the fixture.
        """
        self.requests.append(endpoint.provider)
        return self._catalogs[endpoint.provider]


def test_interactive_setup_saves_providers_models_it_derived(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The normal path asks only for providers, models, and one confirmation.

    Args:
        tmp_path: Temporary EXP root receiving the saved catalog.
        monkeypatch: Patch fixture supplying the canonical credential.
    """
    root = tmp_path / ".exp"

    console, catalog = _setup(root, "2\n\n1,2,3\n\ny\n", monkeypatch=monkeypatch)

    assert catalog is not None
    saved = load_model_catalog(root / "models.toml")
    assert set(saved.connections) == {"openai"}
    assert saved.connections["openai"].api_key_env == "OPENAI_API_KEY"
    assert set(saved.models) == {"gpt-5-6-luna", "gpt-5-6-terra", "text-embedding-3-small"}
    assert saved.roles == ModelRoles()
    luna = saved.models["gpt-5-6-luna"].capabilities
    assert luna is not None
    assert luna.supports_tools
    assert luna.context_window_tokens == 1_050_000
    assert luna.input_cost_per_million_tokens_usd == 0.2
    assert luna.reasoning_effort == "medium"
    embedder = saved.models["text-embedding-3-small"].capabilities
    assert embedder is not None
    assert embedder.reasoning_effort is None
    assert "internal-preview-model" not in {model.model for model in saved.models.values()}
    persisted = (root / "models.toml").read_text(encoding="utf-8")
    assert "OPENAI_API_KEY" in persisted
    assert "openai-secret" not in persisted
    printed = unstyle(console.output)
    assert "connection name" not in printed.casefold()
    assert "openai-secret" not in printed


def test_all_selected_models_are_saved_without_role_assignment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two completion models from one provider persist even with router selection empty."""
    root = tmp_path / ".exp"
    console, catalog = _setup(
        root,
        "1,2,3\n\ny\n",
        options=ProviderSetupOptions(providers=("openai",)),
        monkeypatch=monkeypatch,
    )

    assert catalog is not None
    saved = load_model_catalog(root / "models.toml")
    assert set(saved.models) == {"gpt-5-6-luna", "gpt-5-6-terra", "text-embedding-3-small"}
    assert saved.roles == ModelRoles()
    assert saved.roles.candidates == ()
    output = console.output
    assert output.index("Models to configure") < output.index("Save this configuration?")


def test_interactive_final_rejection_writes_no_catalog(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All answers remain in memory until the user confirms the complete summary.

    Args:
        tmp_path: Temporary EXP root used to prove no catalog write occurs.
        monkeypatch: Patch fixture supplying the canonical credential.
    """
    root = tmp_path / ".exp"

    console, catalog = _setup(root, "2\n\nall\n\nn\n", monkeypatch=monkeypatch)

    assert catalog is None
    assert "Configuration" in console.output
    assert not (root / "models.toml").exists()


def test_interactive_cancellation_writes_no_catalog(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancelling any screen ends setup and leaves the catalog untouched.

    Args:
        tmp_path: Temporary EXP root used to prove no catalog write occurs.
        monkeypatch: Patch fixture supplying the canonical credential.
    """
    root = tmp_path / ".exp"

    console, catalog = _setup(root, "2\n\nq\n", monkeypatch=monkeypatch)

    assert catalog is None
    assert "Setup cancelled. Nothing was written." in console.output
    assert not (root / "models.toml").exists()


def test_back_from_the_model_screen_reselects_providers_without_losing_answers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Back returns to the provider screen with the prior provider still selected.

    Args:
        tmp_path: Temporary EXP root receiving the saved catalog.
        monkeypatch: Patch fixture supplying both canonical credentials.
    """
    root = tmp_path / ".exp"
    lister = _FakeLister(
        {
            "openai": (
                DiscoveredModel(provider="openai", model="gpt-5.6-luna"),
                DiscoveredModel(provider="openai", model="text-embedding-3-small"),
            ),
            "anthropic": (DiscoveredModel(provider="anthropic", model="claude-sonnet-5"),),
        }
    )

    console, catalog = _setup(
        root,
        "2\n\nb\n3\n\nall\n\ny\n",
        monkeypatch=monkeypatch,
        lister=lister,
    )

    assert catalog is not None
    assert lister.requests == ["openai", "openai", "anthropic"]
    saved = load_model_catalog(root / "models.toml")
    assert set(saved.connections) == {"openai", "anthropic"}
    assert set(saved.models) == {"claude-sonnet-5", "gpt-5-6-luna", "text-embedding-3-small"}
    assert "text-embedding-3-small" in saved.models
    assert "verifying anthropic" in unstyle(console.output)


def test_rerunning_setup_preserves_unrelated_models_and_router_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A second session adds models without disturbing other catalog state.

    Args:
        tmp_path: Temporary EXP root containing preserved catalog state.
        monkeypatch: Patch fixture supplying the canonical credential.
    """
    root = tmp_path / ".exp"
    root.mkdir()
    write_model_catalog(
        root / "models.toml",
        ModelCatalog(
            connections={
                "router": ConnectionConfig(provider="openrouter", api_key_env="OPENROUTER_API_KEY")
            },
            models={
                "candidate": ModelRecord(
                    billing_source=BillingSource.CUSTOMER_MANAGED,
                    connection="router",
                    model="vendor/candidate",
                )
            },
            roles=ModelRoles(candidates=("candidate",), incumbent="candidate"),
        ),
    )

    _, catalog = _setup(root, "2\n\n1,3\n\ny\n", monkeypatch=monkeypatch)

    assert catalog is not None
    saved = load_model_catalog(root / "models.toml")
    assert saved.connections["router"].api_key_env == "OPENROUTER_API_KEY"
    assert saved.models["candidate"].model == "vendor/candidate"
    assert saved.roles.candidates == ("candidate",)
    assert saved.roles.incumbent == "candidate"
    assert "gpt-5-6-luna" in saved.models


def test_setup_preserves_entries_owned_by_providers_it_does_not_configure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Connections and aliases outside the setup provider set survive a session untouched.

    Args:
        tmp_path: Temporary EXP root containing a registered SFT sampling handle.
        monkeypatch: Patch fixture supplying the canonical credential.
    """
    root = tmp_path / ".exp"
    root.mkdir()
    write_model_catalog(
        root / "models.toml",
        ModelCatalog(
            connections={
                "tinker": ConnectionConfig(provider="tinker", api_key_env="TINKER_API_KEY")
            },
            models={
                "sft-run": ModelRecord(
                    billing_source=BillingSource.CUSTOMER_MANAGED,
                    connection="tinker",
                    model="tinker://sampling/run",
                )
            },
        ),
    )

    console, catalog = _setup(root, "2\n\nall\n\ny\n", monkeypatch=monkeypatch)

    assert catalog is not None
    saved = load_model_catalog(root / "models.toml")
    assert saved.connections["tinker"].api_key_env == "TINKER_API_KEY"
    assert saved.models["sft-run"].model == "tinker://sampling/run"
    assert "gpt-5-6-luna" in saved.models
    assert "sft-run" not in unstyle(console.output)
