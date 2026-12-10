"""Interactive build-wizard state-machine and safety tests."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import replace
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from click import unstyle
from rich.console import Console
from typer.testing import CliRunner

import exp.cli.build.app as build_command
import exp.cli.build.wizard as wizard
import exp.cli.build.wizard_screens as screens
from exp.cli.app import app
from exp.cli.build.app_test import _otlp_export
from exp.cli.providers.setup_test import _FakeLister
from exp.cli.shared.picker_test import ScriptedConsole
from exp.common.config.settings import set_maximum_command_cost_usd
from exp.common.core.artifacts import JsonObject
from exp.common.models import (
    BillingSource,
    ConnectionConfig,
    ModelCapabilities,
    ModelCatalog,
    ModelRecord,
    ModelRequest,
    ModelResponse,
    ModelRoles,
    ModelSnapshot,
    write_model_catalog,
)
from exp.common.project import ProjectModelConfiguration
from exp.common.tasks import TaskCase, load_task_set
from exp.common.traces.ingest.persistence_test import _source as _chat_export
from exp.common.traces.sqlite import SQLiteTraceStore
from exp.common.traces.sqlite_schema import trace_database_path
from exp.optimize.evaluation.tests.build_fixtures_test import (
    _completed_project,
    _CompletionClient,
    _EmbeddingClient,
    _ProviderState,
)
from exp.runtime.models import CatalogRoleName, ResolvedModel, RuntimeModelCatalog
from exp.runtime.models.credentials import CredentialResolution
from exp.runtime.models.providers.transport import JsonHttpResponse, JsonHttpTransport
from exp.runtime.models.registry import ProviderTransport
from exp.simulation.build import ProjectBuild

_RUNNER = CliRunner()
_REVISION = "a" * 40
# Providers, model pool, world, judge, embedder, candidates, then save.
_SAVED_SETUP = "\n" * 6 + "y\n"
_SAVED_DISCOVERED_SETUP = "\n" * 10 + "y\n"
# Pick the two known completion models and one embedder, then choose every role explicitly.
_NEW_SETUP = "1,2,4\n\n1\n\n1\n\n1\n1,2\n\n\n\n1\ny\n"


def _compact_terminal_text(value: str) -> str:
    """Return ANSI-free terminal text without presentation-only whitespace."""
    return "".join(unstyle(value).split())


class _WizardCompletionClient:
    """Return candidate, world, or judge fixture responses from request-visible protocol text."""

    def __init__(
        self,
        alias: str,
        model: ModelSnapshot,
        state: _ProviderState,
    ) -> None:
        """Bind one catalog alias, exact response identity, and shared call counters.

        Args:
            alias: Catalog alias selected for the request.
            model: Exact response model identity.
            state: Shared provider-call counters.
        """
        self._alias = alias
        self._model = model
        self._state = state

    def complete(self, request: ModelRequest) -> ModelResponse:
        """Dispatch to the deterministic fixture protocol matching the visible request.

        Args:
            request: Exact provider-neutral request.

        Returns:
            Schema-valid candidate, world-model, or judge response.
        """
        visible = "\n".join(message.content or "" for message in request.messages)
        if "RESPONSE_SCHEMA:" in visible:
            protocol_alias = "judge"
        elif "Protocol version: text-world-model-v1" in visible:
            protocol_alias = "world"
        else:
            protocol_alias = self._alias
        return _CompletionClient(protocol_alias, self._model, self._state).complete(request)


class _WizardEmbeddingTransport(JsonHttpTransport):
    """Serve fixture vectors through the actual admitted embedding wire."""

    def __init__(self, state: _ProviderState) -> None:
        self._state = state

    def post(
        self, url: str, *, headers: Mapping[str, str], payload: JsonObject, timeout_seconds: float
    ) -> JsonHttpResponse:
        assert url.endswith("/embeddings")
        texts = payload["input"]
        assert isinstance(texts, list) and all(isinstance(text, str) for text in texts)
        vectors = _EmbeddingClient(self._state).embed(cast(list[str], texts))
        return JsonHttpResponse(
            200,
            {
                "data": [
                    {"index": i, "embedding": list(vector.values)}
                    for i, vector in enumerate(vectors)
                ],
                "usage": {"prompt_tokens": 1, "total_tokens": 1},
            },
        )


class _WizardRuntimeCatalog:
    """Resolve recommended aliases through deterministic local provider clients."""

    def __init__(self, catalog: ModelCatalog, state: _ProviderState) -> None:
        """Bind static catalog metadata and shared paid-call counters.

        Args:
            catalog: Current secret-free model catalog.
            state: Shared provider-call counters.
        """
        self._catalog = catalog
        self._static = RuntimeModelCatalog(catalog, environment={})
        self._state = state

    def snapshot(self, alias: str) -> tuple[ModelSnapshot, ModelCapabilities]:
        """Return secret-free static identity and capabilities for one alias.

        Args:
            alias: Current catalog alias.

        Returns:
            Exact model snapshot and verified capabilities.
        """
        return self._static.snapshot(alias)

    def resolve(self, alias: str, *, role: CatalogRoleName | None = None) -> ResolvedModel:
        """Create a deterministic provider-shaped runtime while counting resolution.

        Args:
            alias: Current catalog alias.
            role: Optional catalog role the alias serves.

        Returns:
            Exact resolved model with completion and optional embedding clients.
        """
        self._state.credential_resolutions += 1
        snapshot, capabilities = self.snapshot(alias)
        completion = _WizardCompletionClient(alias, snapshot, self._state)
        embedding: _EmbeddingClient | None = None
        if capabilities.supports_embeddings:
            embedding = _EmbeddingClient(self._state)
        return ResolvedModel(alias, snapshot, capabilities, completion, embedding)

    def preflight(
        self,
        alias: str,
        _requirement: object | None = None,
        *,
        role: CatalogRoleName | None = None,
    ) -> ResolvedModel:
        """Resolve one verified alias for the existing build preflight seam.

        Args:
            alias: Current catalog alias.
            _requirement: Capability requirement already represented in the catalog.
            role: Optional catalog role the alias serves.

        Returns:
            Exact resolved model.
        """
        return self.resolve(alias, role=role)

    def with_transport_wrapper(
        self, wrapper: Callable[[ProviderTransport], ProviderTransport]
    ) -> RuntimeModelCatalog:
        """Exercise real provider framing and admission around a deterministic fixture wire."""
        environment = {
            connection.api_key_env: "fixture-only"
            for connection in self._catalog.connections.values()
            if connection.api_key_env is not None
        }
        return RuntimeModelCatalog(
            self._catalog,
            environment=environment,
            transport_factory=lambda: _WizardEmbeddingTransport(self._state),
        ).with_transport_wrapper(wrapper)

    def with_catalog(self, catalog: ModelCatalog) -> _WizardRuntimeCatalog:
        """Return an equivalent resolver over a candidate-inclusive catalog.

        Args:
            catalog: Confirmed catalog state.

        Returns:
            Resolver sharing the same provider-call counters.
        """
        return _WizardRuntimeCatalog(catalog, self._state)


def _install_integrated_runtime(
    monkeypatch: pytest.MonkeyPatch,
    state: _ProviderState,
) -> _FakeLister:
    """Install deterministic provider listing, runtime, revision, and router bounds.

    Args:
        monkeypatch: Pytest patch fixture replacing network and release seams.
        state: Shared provider-call counters.

    Returns:
        Provider listing fixture used to verify discovery calls.
    """
    lister = _FakeLister()

    def factory(
        catalog: ModelCatalog,
        **_options: object,
    ) -> _WizardRuntimeCatalog:
        """Return a deterministic runtime while accepting static-planner options."""
        return _WizardRuntimeCatalog(catalog, state)

    monkeypatch.setattr(
        "exp.runtime.models.registry.read_connection_credential",
        lambda *_args, **_kwargs: CredentialResolution("fixture-only", "stored"),
    )
    monkeypatch.setattr("exp.cli.providers.setup.HttpProviderModelLister", lambda: lister)
    monkeypatch.setattr("exp.cli.build.app.RuntimeModelCatalog", factory)
    monkeypatch.setattr(wizard, "RuntimeModelCatalog", factory)
    monkeypatch.setattr("exp.cli.build.app.can_prompt", lambda _console: True)
    monkeypatch.setattr("exp.cli.shared.consent.can_prompt", lambda _console: True)
    monkeypatch.setattr("exp.cli.build.app.capture_build_completed", lambda **_kwargs: None)
    monkeypatch.setattr("exp.cli.build.app.installed_release_revision", lambda: _REVISION)
    monkeypatch.setattr(wizard, "installed_release_revision", lambda: _REVISION)

    return lister


def _catalog() -> ModelCatalog:
    """Return complete secret-free roles and router candidates for wizard tests."""
    completion = ModelCapabilities(
        supports_completions=True,
        context_window_tokens=128_000,
        maximum_output_tokens=16_000,
        input_cost_per_million_tokens_usd=1.0,
        output_cost_per_million_tokens_usd=2.0,
        cached_input_cost_per_million_tokens_usd=0.5,
        cache_write_cost_per_million_tokens_usd=1.5,
    )
    embedding = ModelCapabilities(
        supports_embeddings=True,
        context_window_tokens=128_000,
        input_cost_per_million_tokens_usd=0.1,
    )
    return ModelCatalog(
        connections={"provider": ConnectionConfig(provider="openai")},
        models={
            "world": ModelRecord(
                connection="provider",
                model="world",
                billing_source=BillingSource.CUSTOMER_MANAGED,
                capabilities=completion,
            ),
            "judge": ModelRecord(
                connection="provider",
                model="judge",
                billing_source=BillingSource.CUSTOMER_MANAGED,
                capabilities=completion,
            ),
            "candidate": ModelRecord(
                connection="provider",
                model="candidate",
                billing_source=BillingSource.CUSTOMER_MANAGED,
                capabilities=completion,
            ),
            "embedder": ModelRecord(
                connection="provider",
                model="embedder",
                billing_source=BillingSource.CUSTOMER_MANAGED,
                capabilities=embedding,
            ),
        },
        roles=ModelRoles(
            world_model="world",
            judge="judge",
            embedder="embedder",
            candidates=("world", "candidate"),
            incumbent="world",
        ),
    )


def _plan(catalog: ModelCatalog) -> wizard.WizardBuildPlan:
    """Return one completed grounded-build checkpoint without provider work."""
    return wizard.WizardBuildPlan(
        trace_path=None,
        source="otlp",
        catalog=catalog,
        selected=ProjectModelConfiguration(
            world_model="world",
            judge="judge",
            embedder="embedder",
        ),
        tasks=_task_cases(70),
        completed=None,
        accepted_traces=280,
        invalid_traces=0,
        fit_tasks=50,
        held_out_tasks=20,
        build_estimate_usd=0.0,
        build_reused=True,
    )


def _task_cases(count: int) -> tuple[TaskCase, ...]:
    """Return deterministic wizard-plan tasks for boundary tests.

    Args:
        count: Number of unique task and lineage contracts.

    Returns:
        Mixed fit and held-out tasks with exact source references.
    """
    return tuple(
        TaskCase(
            task_id=f"task-{index}",
            lineage_group_id=f"lineage-{index}",
            partition="fit" if index < max(1, count - 20) else "held_out",
            instruction=f"Resolve request {index}",
            workload_weight=1.0,
            source_trace_ids=(f"trace-{index}",),
        )
        for index in range(count)
    )


def _default_trace_corpus(tmp_path: Path) -> Path:
    """Write a multi-lineage corpus under a likely local trace-export file name.

    Args:
        tmp_path: Isolated current directory receiving the trace corpus.

    Returns:
        The one local OTLP JSONL path named at the explicit trace prompt.
    """
    generated = _otlp_export(tmp_path, count=12)
    default = tmp_path / "traces.otel.jsonl"
    default.write_text(
        generated.read_text(encoding="utf-8").replace("gpt-test", "gpt-5.6-luna"),
        encoding="utf-8",
    )
    generated.unlink()
    return default


def test_default_build_prepares_saved_scenarios_without_rollouts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Accepting the wizard defaults saves source evidence and grounding with no completions."""
    _default_trace_corpus(tmp_path)
    monkeypatch.chdir(tmp_path)
    state = _ProviderState()
    _install_integrated_runtime(monkeypatch, state)
    root = tmp_path / ".exp"
    result = _RUNNER.invoke(
        app,
        ["build", "support", "--root", str(root), "--provider", "openai"],
        input=f"\ntraces.otel.jsonl\n{_NEW_SETUP}y\n",
        env={"OPENAI_API_KEY": "openai-secret", "EXP_RELEASE_REVISION": _REVISION},
    )
    assert result.exit_code == 0, result.output
    assert "Scenarios and world-model grounding are ready" in unstyle(result.output)
    assert state.embedding_calls and not state.completion_calls
    # The guided build reaches the learning stage; this catalog has no recall model for it.
    assert "built without learning" in " ".join(unstyle(result.output).split())
    store = wizard.ProjectStore(root, "support")
    selected = store.load_project().build
    assert selected is not None
    assert len(load_task_set(store.artifacts, selected.task_set.artifact_id).tasks) == 12
    assert len(SQLiteTraceStore(trace_database_path(root)).list_imports("support")) == 1
    artifact_types = {
        store.artifacts.read(artifact_id).manifest.artifact_type
        for artifact_id in store.artifacts.list_ids()
    }
    assert "grounded-world-model" in artifact_types
    physical_intents = [
        artifact_id
        for artifact_id in store.artifacts.list_ids(artifact_type="provider-physical-attempt")
        if artifact_id.endswith("-intent")
    ]
    assert len(physical_intents) == len(state.embedding_calls)
    assert physical_intents
    assert "router-policy" not in artifact_types


def test_wizard_reports_rejected_evidence_without_a_traceback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A real secret-shaped value stays blocked with a short, actionable CLI error."""
    trace_path = _default_trace_corpus(tmp_path)
    secret = "sk-abcdefghijklmnopqrstuvwxyz123456"
    trace_path.write_text(trace_path.read_text().replace("What account email?", secret))
    monkeypatch.chdir(tmp_path)
    state = _ProviderState()
    _install_integrated_runtime(monkeypatch, state)

    result = _RUNNER.invoke(
        app,
        ["build", "support", "--root", str(tmp_path / ".exp"), "--provider", "openai"],
        input=f"\ntraces.otel.jsonl\n{_NEW_SETUP}y\n",
        env={"OPENAI_API_KEY": "openai-secret", "EXP_RELEASE_REVISION": _REVISION},
    )

    assert result.exit_code == 2
    output = _compact_terminal_text(result.output).replace("│", "")
    assert "couldnotsavebuildevidence" in output
    assert "secretboundary" in output
    assert "rerunexpbuild" in output
    assert "Traceback" not in result.output
    assert secret not in result.output
    assert not state.embedding_calls and not state.completion_calls


@pytest.mark.parametrize(
    "documentation",
    ["Acme is a company.", "Use BOLTZ_API_KEY.\u0085First\u2028second\u2029paragraph."],
)
def test_bare_build_chat_export_completes_with_saved_provider_roles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, documentation: str
) -> None:
    """The three-command UX accepts a chat JSONL file with no source or root flags."""
    trace_path = _chat_export(tmp_path)
    trace_path.write_text(trace_path.read_text().replace("Acme is a company.", documentation))
    monkeypatch.chdir(tmp_path)
    root = tmp_path / ".exp"
    write_model_catalog(root / "models.toml", _catalog())
    state = _ProviderState()
    _install_integrated_runtime(monkeypatch, state)

    result = _RUNNER.invoke(
        app,
        ["build", "powerset"],
        input=f"\nresearch.jsonl\n{_SAVED_SETUP}y\n",
        env={"OPENAI_API_KEY": "fixture-secret", "EXP_RELEASE_REVISION": _REVISION},
    )

    assert result.exit_code == 0, result.output
    assert "Format: chat-json" in unstyle(result.output)
    assert "Providers" in unstyle(result.output)
    assert "Models to configure" in unstyle(result.output)
    assert "World model" in unstyle(result.output)
    assert "Judge" in unstyle(result.output)
    assert "Embedder" in unstyle(result.output)
    store = wizard.ProjectStore(root, "powerset")
    assert store.load_project().trace_source == "chat-json"
    selected = store.load_project().build
    assert selected is not None
    traces = SQLiteTraceStore(trace_database_path(root))
    imports = traces.list_imports("powerset")
    assert len(imports) == 1 and len(traces.read_import(imports[0]).traces) == 20
    restored = wizard.load_trace_dataset(store.artifacts, selected.trace_dataset.artifact_id)
    assert restored.traces == traces.read_import(imports[0]).traces
    assert documentation in restored.traces[0].model_dump_json()
    assert state.embedding_calls and not state.completion_calls

    embedding_calls = tuple(state.embedding_calls)
    saved = wizard.load_model_catalog(root / "models.toml")
    write_model_catalog(
        root / "models.toml",
        saved.model_copy(
            update={"roles": saved.roles.model_copy(update={"world_model": "candidate"})}
        ),
    )
    replay = _RUNNER.invoke(app, ["build", "powerset"], input=f"\n{_SAVED_SETUP}")
    assert replay.exit_code == 0, replay.output
    assert "Providers" in unstyle(replay.output)
    assert "Models to configure" in unstyle(replay.output)
    assert store.load_project().build == selected
    replay_config = store.load_project()
    assert replay_config.models is not None and replay_config.models.world_model == "world"
    assert tuple(state.embedding_calls) == embedding_calls
    assert not state.completion_calls


@pytest.mark.parametrize("cancel_at", ["providers", "models"])
def test_new_project_setup_can_cancel_without_changing_catalog_or_paid_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cancel_at: str
) -> None:
    """An existing shared catalog never bypasses selection or commits a cancelled setup."""
    _chat_export(tmp_path)
    monkeypatch.chdir(tmp_path)
    root = tmp_path / ".exp"
    write_model_catalog(root / "models.toml", _catalog())
    before = (root / "models.toml").read_bytes()
    state = _ProviderState()
    lister = _install_integrated_runtime(monkeypatch, state)
    answers = "q\n" if cancel_at == "providers" else "\nq\n"

    result = _RUNNER.invoke(app, ["build", "new-project"], input=f"\nresearch.jsonl\n{answers}")

    assert result.exit_code == 1
    assert "Providers" in unstyle(result.output)
    assert (root / "models.toml").read_bytes() == before
    assert not wizard.ProjectStore(root, "new-project").exists()
    assert not lister.requests and not state.embedding_calls and not state.completion_calls


@pytest.mark.parametrize("explicit_trace", [False, True])
def test_new_project_uses_models_chosen_from_an_existing_catalog(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, explicit_trace: bool
) -> None:
    """Choosing a different world model changes the new project, rather than being ignored."""
    _chat_export(tmp_path)
    monkeypatch.chdir(tmp_path)
    root = tmp_path / ".exp"
    write_model_catalog(root / "models.toml", _catalog())
    state = _ProviderState()
    _install_integrated_runtime(monkeypatch, state)

    arguments = ["build", "new-project"]
    prefix = "\nresearch.jsonl\n"
    if explicit_trace:
        arguments.extend(
            ["--traces", "research.jsonl", "--source", "chat-json", "--world-model", "world"]
        )
        prefix = ""
    result = _RUNNER.invoke(app, arguments, input=f"{prefix}\n\n/candidate\n1\n\n\n\ny\n")

    assert result.exit_code == 0, result.output
    config = wizard.ProjectStore(root, "new-project").load_project()
    assert config.models is not None and config.models.world_model == "candidate"
    assert config.build is not None and state.embedding_calls
    assert not state.completion_calls


def test_completed_build_rejects_changed_roles_before_saving_shared_catalog(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rejected role selection preserves the shared catalog and completed paid work."""
    _chat_export(tmp_path)
    monkeypatch.chdir(tmp_path)
    root = tmp_path / ".exp"
    write_model_catalog(root / "models.toml", _catalog())
    state = _ProviderState()
    _install_integrated_runtime(monkeypatch, state)
    built = _RUNNER.invoke(app, ["build", "powerset"], input=f"\nresearch.jsonl\n{_SAVED_SETUP}y\n")
    assert built.exit_code == 0, built.output
    catalog_before = (root / "models.toml").read_bytes()
    store = wizard.ProjectStore(root, "powerset")
    project_before = store.load_project()
    embedding_calls = tuple(state.embedding_calls)

    result = _RUNNER.invoke(app, ["build", "powerset"], input="\n\n\n/candidate\n1\n\n\n\ny\n")

    assert result.exit_code == 2, result.output
    assert "role overrides differ" in unstyle(result.output)
    assert (root / "models.toml").read_bytes() == catalog_before
    assert store.load_project() == project_before
    assert tuple(state.embedding_calls) == embedding_calls
    assert not state.completion_calls


def test_fresh_wizard_refusal_after_discovery_makes_no_paid_calls_or_selected_build(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Model discovery may run, but refusal leaves paid inference and selection untouched.

    Args:
        tmp_path: Isolated current directory and EXP root.
        monkeypatch: Pytest patch fixture installing deterministic provider seams.
    """
    _default_trace_corpus(tmp_path)
    monkeypatch.chdir(tmp_path)
    state = _ProviderState()
    lister = _install_integrated_runtime(monkeypatch, state)
    root = tmp_path / ".exp"
    set_maximum_command_cost_usd(0.0, root)

    result = _RUNNER.invoke(
        app,
        ["build", "support", "--root", str(root)],
        input=f"1\ntraces.otel.jsonl\n2\n\n{_NEW_SETUP}n\n",
        env={"OPENAI_API_KEY": "openai-secret", "EXP_RELEASE_REVISION": _REVISION},
    )

    assert result.exit_code == 0, result.output
    printed = unstyle(result.output)
    assert lister.requests == ["openai"]
    assert printed.count("Proceed anyway") == 1
    assert "Stopped before paid build work" in printed
    assert "wizard" not in printed.casefold()
    assert "Plan" not in printed
    assert "inspect" not in printed
    assert "Existing catalog already covers" not in printed
    assert state.credential_resolutions == 0
    assert state.embedding_calls == []
    assert state.completion_calls == []
    store = wizard.ProjectStore(root, "support")
    assert store.load_project().build is None


@pytest.mark.parametrize("answer", ["n", "", "y"])
def test_bare_build_budget_warning_can_continue_or_decline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, answer: str
) -> None:
    """The Powerset-style build offers an override and retains the saved budget on either path."""
    _default_trace_corpus(tmp_path)
    monkeypatch.chdir(tmp_path)
    root = tmp_path / ".exp"
    write_model_catalog(root / "models.toml", _catalog())
    state = _ProviderState()
    _install_integrated_runtime(monkeypatch, state)
    monkeypatch.setattr(build_command, "_embedding_cost_ceiling", lambda *_args: 7.9447329)

    result = _RUNNER.invoke(
        app,
        ["build", "support"],
        input=f"\ntraces.otel.jsonl\n{_SAVED_SETUP}{answer}\n",
        env={"OPENAI_API_KEY": "fixture-secret", "EXP_RELEASE_REVISION": _REVISION},
    )

    assert result.exit_code == 0, result.output
    output = " ".join(unstyle(result.output).split())
    assert "embedding estimate $7.95 exceeds the $5.00 budget" in output
    assert output.count("Proceed anyway") == 1
    store = wizard.ProjectStore(root, "support")
    saved_budgets = store.load_project().budgets
    assert saved_budgets is not None and float(saved_budgets.maximum_build_cost_usd) == 5.0
    if answer == "y":
        assert store.load_project().build is not None
        assert state.embedding_calls and not state.completion_calls
    else:
        assert store.load_project().build is None
        assert not state.embedding_calls and not state.completion_calls
        # The same command can resume after a decline without changing project configuration.
        resumed = _RUNNER.invoke(
            app,
            ["build", "support"],
            input=f"\ntraces.otel.jsonl\n{_SAVED_SETUP}y\n",
            env={"OPENAI_API_KEY": "fixture-secret", "EXP_RELEASE_REVISION": _REVISION},
        )
        assert resumed.exit_code == 0, resumed.output
        assert store.load_project().build is not None
        assert state.embedding_calls and not state.completion_calls


def test_explicit_and_wizard_paths_select_the_same_grounded_build_artifacts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both CLI paths execute the same typed grounded-build service boundary.

    Args:
        tmp_path: Isolated current directory and shared EXP root.
        monkeypatch: Pytest patch fixture installing deterministic provider seams.
    """
    traces = _default_trace_corpus(tmp_path)
    monkeypatch.chdir(tmp_path)
    state = _ProviderState()
    _install_integrated_runtime(monkeypatch, state)
    root = tmp_path / ".exp"
    set_maximum_command_cost_usd(100.0, root)
    completed_projects: list[str] = []
    complete_grounded_build = build_command._complete_grounded_build

    def record_grounded_build(
        store: wizard.ProjectStore,
        completed: ProjectBuild,
        *,
        selected: ProjectModelConfiguration,
        runtime_catalog: RuntimeModelCatalog,
        world_snapshot: ModelSnapshot,
        embedder_snapshot: ModelSnapshot,
        top_k: int,
        estimate: float,
        maximum_build_cost_usd: float,
        provider_spend_authorized: bool,
        trace_import_id: str | None = None,
        trace_source: str | None = None,
        progress: build_command.ProgressHook | None = None,
    ) -> build_command.GroundedBuildCompletion:
        """Record both adapters using the shared typed execution seam.

        Args:
            store: Project store passed by the explicit or guided adapter.
            completed: Deterministic trace and task evidence.
            selected: Exact model role aliases.
            runtime_catalog: Provider runtime resolver.
            world_snapshot: Static world-model identity.
            embedder_snapshot: Static embedder identity.
            top_k: Frozen retrieval result count.
            estimate: Conservative embedding estimate.
            maximum_build_cost_usd: Strict embedding ceiling.
            provider_spend_authorized: Whether paid embedding work is authorized.
            trace_import_id: Stored corpus selected with the build, forwarded unchanged.
            trace_source: Declared format of that corpus, forwarded unchanged.
            progress: Optional stage observer forwarded unchanged.

        Returns:
            The real typed grounded-build completion.
        """
        completed_projects.append(store.paths.project_id)
        return complete_grounded_build(
            store,
            completed,
            selected=selected,
            runtime_catalog=runtime_catalog,
            world_snapshot=world_snapshot,
            embedder_snapshot=embedder_snapshot,
            top_k=top_k,
            estimate=estimate,
            maximum_build_cost_usd=maximum_build_cost_usd,
            provider_spend_authorized=provider_spend_authorized,
            trace_import_id=trace_import_id,
            trace_source=trace_source,
            progress=progress,
        )

    monkeypatch.setattr(build_command, "_complete_grounded_build", record_grounded_build)

    explicit = _RUNNER.invoke(
        app,
        ["build", "explicit", "-t", str(traces), "--root", str(root)],
        input="2\n\nall\n\n1\n\n1\n\n1\n1,2\n\n\n\n1\ny\n",
        env={"OPENAI_API_KEY": "openai-secret", "EXP_RELEASE_REVISION": _REVISION},
    )
    assert explicit.exit_code == 0, explicit.output

    guided = _RUNNER.invoke(
        app,
        ["build", "guided", "--root", str(root)],
        input=f"1\n{traces}\n{_SAVED_DISCOVERED_SETUP}y\n",
        env={"OPENAI_API_KEY": "openai-secret", "EXP_RELEASE_REVISION": _REVISION},
    )
    assert guided.exit_code == 0, guided.output
    assert completed_projects == ["explicit", "guided"]

    explicit_store = wizard.ProjectStore(root, "explicit")
    guided_store = wizard.ProjectStore(root, "guided")
    explicit_build = explicit_store.load_project().build
    guided_build = guided_store.load_project().build
    assert explicit_build is not None
    assert guided_build is not None
    explicit_traces = wizard.load_trace_dataset(
        explicit_store.artifacts,
        explicit_build.trace_dataset.artifact_id,
    )
    guided_traces = wizard.load_trace_dataset(
        guided_store.artifacts,
        guided_build.trace_dataset.artifact_id,
    )
    explicit_tasks = load_task_set(
        explicit_store.artifacts,
        explicit_build.task_set.artifact_id,
    )
    guided_tasks = load_task_set(
        guided_store.artifacts,
        guided_build.task_set.artifact_id,
    )
    assert explicit_traces.traces == guided_traces.traces
    assert explicit_tasks.tasks == guided_tasks.tasks
    assert explicit_store.load_project().models == guided_store.load_project().models
    for explicit_pointer, guided_pointer in (
        (explicit_build.serving_rag, guided_build.serving_rag),
        (explicit_build.fit_rag, guided_build.fit_rag),
    ):
        explicit_index = build_command.load_rag_index(
            explicit_store.artifacts,
            explicit_pointer.artifact_id,
        ).index
        guided_index = build_command.load_rag_index(
            guided_store.artifacts,
            guided_pointer.artifact_id,
        ).index
        semantic_exclusions = {
            "rag_id": True,
            "created_at": True,
            "inputs": True,
            "sources": {"__all__": {"artifact_input"}},
        }
        assert explicit_index.model_dump(
            mode="json",
            exclude=semantic_exclusions,
        ) == guided_index.model_dump(mode="json", exclude=semantic_exclusions)
        assert explicit_index.created_at != guided_index.created_at
        assert explicit_index.sources[0].artifact_input != guided_index.sources[0].artifact_input


def test_bare_build_dispatches_wizard_without_required_trace_option(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bare project syntax reaches the wizard while automation keeps explicit traces.

    Args:
        monkeypatch: Pytest patch fixture replacing terminal and wizard boundaries.
    """
    calls: list[tuple[tuple[object, ...], dict[str, object]]] = []
    monkeypatch.setattr("exp.cli.build.app.can_prompt", lambda _console: True)
    monkeypatch.setattr(
        wizard,
        "run_build_wizard",
        lambda *args, **kwargs: calls.append((args, kwargs)),
    )

    result = _RUNNER.invoke(app, ["build", "support"])

    assert result.exit_code == 0, result.output
    assert calls and calls[0][0] == ("support",)
    assert calls[0][1]["source"] is None
    help_result = _RUNNER.invoke(app, ["build", "--help"])
    assert help_result.exit_code == 0
    assert "-t" in unstyle(help_result.output)
    help_text = unstyle(help_result.output)
    assert "interactive" in help_text
    assert "wizard" not in help_text.casefold()


def test_invalid_traces_fail_before_provider_discovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Trace validation precedes credentials, provider listing, and catalog mutation.

    Args:
        tmp_path: Isolated invalid trace and EXP root.
        monkeypatch: Pytest patch fixture rejecting any provider setup attempt.
    """
    source = tmp_path / "traces.otel.jsonl"
    source.write_text("{}\n")

    def unexpected(*_args: object, **_kwargs: object) -> None:
        """Fail if invalid traces reach authenticated provider discovery."""
        raise AssertionError("provider setup ran before trace validation")

    monkeypatch.setattr("exp.cli.providers.setup.run_provider_setup", unexpected)

    with pytest.raises(ValueError, match="no valid canonical traces"):
        wizard._prepare_new_build(
            "support",
            trace_path=source,
            source="otlp",
            root=tmp_path / ".exp",
            world_model=None,
            judge=None,
            embedder=None,
            top_k=5,
            maximum_build_cost_usd=5.0,
            code_revision="a" * 40,
            providers=(),
            console=Console(file=StringIO(), force_terminal=False),
        )


@pytest.mark.parametrize("selected", ["approved_calibration", "provisional_calibration"])
def test_existing_calibration_resume_never_bootstraps(
    selected: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Approved and provisional successors resume without replacing calibration evidence.

    Args:
        selected: Existing calibration pointer kind returned by review state.
        tmp_path: Isolated project store.
        monkeypatch: Pytest patch fixture replacing judge persistence boundaries.
    """
    store = wizard.ProjectStore(tmp_path, "support")
    calls: list[str] = []
    monkeypatch.setattr(wizard, "prepare_manual_judge_setup", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(
        wizard,
        "commit_manual_judge_setup",
        lambda *_args, **_kwargs: calls.append("setup"),
    )
    state = SimpleNamespace(
        approved_calibration=object() if selected == "approved_calibration" else None,
        provisional_calibration=object() if selected == "provisional_calibration" else None,
        audit=object() if selected == "approved_calibration" else None,
    )
    monkeypatch.setattr(wizard, "read_review_state", lambda _store: state)
    monkeypatch.setattr(
        wizard,
        "bootstrap_provisional_judge",
        lambda *_args, **_kwargs: calls.append("bootstrap"),
    )

    wizard._ensure_judge_calibration(
        store,
        _catalog(),
        created_at=wizard.datetime.now(wizard.UTC),
        code_revision="a" * 40,
    )

    assert calls == []


def test_refused_named_consent_stops_before_paid_provider_stages(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The one exact bounded refusal performs no paid build, calibration, or router work.

    Args:
        tmp_path: Isolated EXP root.
        monkeypatch: Pytest patch fixture replacing state-machine boundaries.
    """
    catalog = _catalog()
    write_model_catalog(tmp_path / "models.toml", catalog)
    authorizations: list[tuple[str, float]] = []
    provider_stages: list[str] = []
    monkeypatch.setattr(
        screens.Prompt,
        "ask",
        lambda *_args, **_kwargs: "1",
    )
    monkeypatch.setattr(
        wizard,
        "_completed_build_plan",
        lambda *_args, **_kwargs: replace(
            _plan(catalog), build_reused=False, build_estimate_usd=2.0
        ),
    )

    def refuse(*_args: object, **kwargs: object) -> bool:
        """Capture the exact named command and ceiling, then refuse authorization."""
        authorizations.append(
            (
                cast(str, kwargs["command"]),
                cast(float, kwargs["estimated_cost_usd"]),
            )
        )
        return False

    monkeypatch.setattr(wizard, "require_spend_consent", refuse)
    monkeypatch.setattr(
        "exp.cli.build.app.build",
        lambda *_args, **_kwargs: provider_stages.append("build"),
    )

    wizard.run_build_wizard(
        "support",
        source="otlp",
        root=tmp_path,
        world_model=None,
        judge=None,
        embedder=None,
        top_k=5,
        maximum_build_cost_usd=5.0,
        providers=(),
        console=ScriptedConsole(_SAVED_SETUP),
    )

    assert len(authorizations) == 1
    assert authorizations[0][0] == "exp build support"
    assert authorizations[0][1] > 0
    assert provider_stages == []
    assert not (tmp_path / "projects").exists()


def test_completed_replay_rejects_role_override_before_replay_probe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A conflicting role flag cannot be silently ignored by zero-I/O replay.

    Args:
        tmp_path: Isolated completed project and EXP root.
        monkeypatch: Pytest patch fixture rejecting entry into immutable replay.
    """
    store, _catalog_value, _state = _completed_project(tmp_path)

    def unexpected(*_args: object, **_kwargs: object) -> None:
        """Fail if a mismatched override reaches immutable replay verification."""
        raise AssertionError("role mismatch reached replay")

    monkeypatch.setattr("exp.cli.build.app.can_prompt", lambda _console: True)
    result = _RUNNER.invoke(
        app,
        [
            "build",
            "support",
            "--root",
            str(store.paths.root),
            "--world-model",
            "different",
        ],
        env={"EXP_RELEASE_REVISION": _REVISION},
    )

    assert result.exit_code == 2
    assert "world_model='different' (selected 'world')" in unstyle(result.output)
