"""Tests for immutable project activations and local artifact loading."""

from __future__ import annotations

from pathlib import Path

import pytest

from exp.common.core.artifacts import ArtifactEnvelope, sorted_unique_inputs
from exp.common.evaluations.evidence import read_evaluation_plan
from exp.common.models import ModelMessage, ModelRequest
from exp.common.project import ProjectConfig, ProjectStore, artifact_input
from exp.runtime.gateway.project_activation import (
    LocalArtifactProjectActivationRepository,
    ProjectActivation,
    ProjectActivationError,
    _verify_policy_inputs,
    load_project_activation,
)
from exp.runtime.models import RuntimeModelCatalog
from exp.runtime.router.runtime import RouterRuntime
from exp.runtime.router.runtime_test import _persist_runtime_fixture


class _StaticActivationRepository:
    """Return one caller-owned activation without consulting local project state."""

    def __init__(self, activation: ProjectActivation) -> None:
        """Store the exact immutable activation returned by this repository."""
        self.activation = activation
        self.loads = 0

    def load(
        self,
        project_ref: str,
        activation_ref: str | None,
        *,
        runtime_catalog: RuntimeModelCatalog,
    ) -> ProjectActivation:
        """Return the activation after checking its requested authority."""
        del runtime_catalog
        assert project_ref == self.activation.project_ref
        assert activation_ref == self.activation.activation_ref
        self.loads += 1
        return self.activation


def test_caller_supplied_activation_selects_without_a_local_project_directory(
    tmp_path: Path,
) -> None:
    """A stable activation can be loaded and used after its project directory is absent."""
    store, policy, catalog, client = _persist_runtime_fixture(tmp_path)
    activation = load_project_activation(
        store,
        project_ref="platform-project",
        activation_ref=policy.policy_id,
    )
    assert isinstance(activation, ProjectActivation)
    repository = _StaticActivationRepository(activation)

    supplied = repository.load(
        "platform-project",
        policy.policy_id,
        runtime_catalog=catalog,
    )
    runtime = RouterRuntime.from_activation(supplied, catalog)

    assert repository.loads == 1
    assert not (tmp_path / "projects" / "platform-project").exists()
    assert client.embed_calls == 0
    decision = runtime.select(
        ModelRequest(messages=(ModelMessage(role="user", content="route this"),)),
        episode_id="episode-one",
    )
    assert decision.selected_alias == "cheap"
    assert client.embed_calls == 1
    assert client.complete_calls == 0


@pytest.mark.parametrize(
    "artifact_type", ["router-execution-contract", "router-runtime-capabilities"]
)
def test_optimizer_policy_inputs_fail_closed_without_an_owner(
    tmp_path: Path, artifact_type: str
) -> None:
    """An optimizer policy cannot bypass its removed verifier or make a provider call."""
    store, policy, catalog, client = _persist_runtime_fixture(tmp_path)
    plan, _ = read_evaluation_plan(store, policy.evaluation_plan_id)
    contract_manifest = store.write_json(
        artifact_id="automatic-input",
        artifact_type=artifact_type,
        envelope=ArtifactEnvelope(
            schema_version=1, created_at=plan.created_at, code_revision=plan.code_revision
        ),
        files={"contract.json": {}},
    )
    automatic_plan = plan.model_copy(
        update={
            "plan_id": "automatic-plan",
            "inputs": sorted_unique_inputs(*plan.inputs, artifact_input(contract_manifest)),
        }
    )
    store.write_json(
        artifact_id=automatic_plan.plan_id,
        artifact_type="evaluation-plan",
        envelope=automatic_plan,
        files={"plan.json": automatic_plan},
    )
    automatic_policy = policy.model_copy(update={"evaluation_plan_id": automatic_plan.plan_id})

    with pytest.raises(ProjectActivationError, match="configure a direct gateway alias"):
        _verify_policy_inputs(store, automatic_policy, catalog, verifier=None)

    assert client.embed_calls == 0
    assert client.complete_calls == 0


def test_local_artifact_repository_returns_the_same_immutable_activation(
    tmp_path: Path,
) -> None:
    """The default local adapter preserves the direct activation contract exactly."""
    store, policy, catalog, client = _persist_runtime_fixture(tmp_path)
    ProjectStore(tmp_path, "project-a").initialize(ProjectConfig(project_id="project-a"))
    direct = load_project_activation(
        store,
        project_ref="project-a",
        activation_ref=policy.policy_id,
    )

    local = LocalArtifactProjectActivationRepository(tmp_path).load(
        "project-a",
        policy.policy_id,
        runtime_catalog=catalog,
    )

    assert local == direct
    assert local.candidate_aliases == ("baseline", "cheap")
    assert client.embed_calls == 0
    assert client.complete_calls == 0
