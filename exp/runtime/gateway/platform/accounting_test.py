"""Reservation checks against authenticated execution snapshots."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from exp.common.core.artifacts import ContractModel
from exp.common.models import ModelCapabilities
from exp.common.models.catalog import GatewayDeploymentMetadata
from exp.common.models.gateway_catalog import ExactModelDeployment
from exp.common.models.gateway_chains import ModelExecutionStage
from exp.runtime.gateway import AttemptReservationRequest, DirectTarget, GatewayApiSurface
from exp.runtime.gateway.contracts import AuthorizationSnapshot
from exp.runtime.gateway.execution_snapshot import ExecutionSnapshot


def _authorization() -> AuthorizationSnapshot:
    """Create one valid frozen authority for platform contract tests."""
    return AuthorizationSnapshot(
        request_id="request-one",
        organization_id="org-one",
        identity_id="identity-one",
        virtual_key_id="key-one",
        alias="coding",
        alias_revision_id="alias-revision-one",
        target=DirectTarget(pool_id="pool-one"),
        surface=GatewayApiSurface.CHAT_COMPLETIONS,
        catalog_sha256="a" * 64,
        canonical_request_sha256="b" * 64,
        deadline_monotonic=100.0,
    )


def _execution() -> ExecutionSnapshot:
    """Create one valid route-bound execution snapshot."""
    return ExecutionSnapshot(
        authorization=_authorization(),
        exact_model_id="exact-one",
        pool_id="pool-one",
        deployment_ids=("deployment-one",),
    )


def _deployment() -> ExactModelDeployment:
    """Create one exact deployment for attempt contract tests."""
    return ExactModelDeployment(
        deployment_id="deployment-one",
        source_alias="deployment-one",
        exact_model_id="exact-one",
        connection="connection-one",
        provider="openai",
        provider_model="gpt-test",
        connection_sha256="c" * 64,
        capabilities_sha256="d" * 64,
        capabilities=ModelCapabilities(maximum_output_tokens=16),
        gateway=GatewayDeploymentMetadata(),
    )


def _staged_execution() -> ExecutionSnapshot:
    """Freeze one root model followed by two deployments of an authorized child."""
    return ExecutionSnapshot(
        authorization=_authorization(),
        exact_model_id="exact-one",
        pool_id="pool-one",
        deployment_ids=("deployment-one", "deployment-two", "deployment-three"),
        model_stages=(
            ModelExecutionStage(
                stage_index=0,
                exact_model_id="exact-one",
                pool_id="pool-one",
                deployment_ids=("deployment-one",),
            ),
            ModelExecutionStage(
                stage_index=1,
                exact_model_id="exact-two",
                pool_id="pool-two",
                deployment_ids=("deployment-two", "deployment-three"),
                ancestry=("exact-one",),
            ),
        ),
    )


@pytest.mark.parametrize("route_depth", [0, 1, 2])
def test_attempt_reservation_accepts_exact_stage_without_replacing_root(route_depth: int) -> None:
    """A destination stage owns the attempt while root identity and authority stay frozen."""
    snapshot = _staged_execution()
    frozen_snapshot = snapshot.model_dump_json()
    stage = snapshot.stage_for_depth(route_depth)
    reservation = AttemptReservationRequest(
        organization_id="org-one",
        snapshot=snapshot,
        deployment=_deployment().model_copy(
            update={
                "deployment_id": snapshot.deployment_ids[route_depth],
                "exact_model_id": stage.exact_model_id,
            }
        ),
        attempt_ordinal=4,
        route_depth=route_depth,
    )

    assert reservation.snapshot.model_dump_json() == frozen_snapshot
    assert reservation.snapshot.exact_model_id == "exact-one"
    assert reservation.snapshot.pool_id == "pool-one"
    assert reservation.snapshot.authorization == _authorization()
    assert reservation.deployment.exact_model_id == stage.exact_model_id
    _round_trip(reservation)


@pytest.mark.parametrize(
    ("organization_id", "deployment_id", "exact_model_id", "route_depth", "error"),
    [
        ("org-two", "deployment-two", "exact-two", 1, "organization differs"),
        ("org-one", "deployment-one", "exact-one", 1, "stage cursor"),
        ("org-one", "deployment-two", "exact-two", 0, "stage cursor"),
        ("org-one", "deployment-two", "exact-two", 2, "stage cursor"),
        ("org-one", "deployment-two", "exact-one", 1, "stage exact model"),
        ("org-one", "deployment-two", "exact-other", 1, "stage exact model"),
        ("org-one", "deployment-one", "exact-one", 3, "route depth"),
        ("org-one", "deployment-one", "exact-one", -1, "greater than or equal"),
        ("org-one", "deployment-missing", "exact-two", 1, "absent"),
    ],
)
def test_attempt_reservation_rejects_stage_or_tenant_drift(
    organization_id: str,
    deployment_id: str,
    exact_model_id: str,
    route_depth: int,
    error: str,
) -> None:
    """Global membership cannot override the exact stage cursor, model, or tenant."""
    with pytest.raises(ValidationError, match=error):
        AttemptReservationRequest(
            organization_id=organization_id,
            snapshot=_staged_execution(),
            deployment=_deployment().model_copy(
                update={"deployment_id": deployment_id, "exact_model_id": exact_model_id}
            ),
            attempt_ordinal=4,
            route_depth=route_depth,
        )


def _round_trip(model: ContractModel) -> None:
    """Require deterministic JSON serialization and exact typed reconstruction."""
    payload = model.model_dump_json()
    rebuilt = type(model).model_validate_json(payload)
    assert rebuilt == model
    assert rebuilt.model_dump_json() == payload
