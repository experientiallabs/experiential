"""Adversarial online router runtime and endpoint tests."""

from __future__ import annotations

import asyncio
import hashlib
import threading
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest

from exp.common.core.artifacts import canonical_json_bytes, sha256_json
from exp.common.models import (
    AssistantAction,
    BillingSource,
    CandidateTokenPrice,
    Embedding,
    ModelCapabilities,
    ModelFinishReason,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ModelSnapshot,
    OperationEconomics,
    PricingSnapshot,
    RoutedCandidateSnapshot,
    ToolCall,
    Usage,
)
from exp.common.project import ArtifactStore, ProjectPaths, artifact_input
from exp.common.routing import CacheSwitchGuard, KnnGuard, KnnRouterPolicy
from exp.common.routing.bank import (
    CandidateEvidenceCount,
    KnnBankManifest,
    KnnEvidenceBank,
    bank_bytes,
)
from exp.common.routing.evidence import (
    EvaluationCell,
    EvaluationDatasetManifest,
    EvaluationPlan,
    EvaluationProtocol,
)
from exp.common.routing.features import ROUTER_FEATURE_SCHEMA_SHA256
from exp.common.tasks import TaskCase, TaskSet
from exp.runtime.gateway.contracts import (
    GatewayApiSurface,
    GatewayMessage,
    GatewayRequest,
    ProjectTarget,
)
from exp.runtime.gateway.routing import (
    RouterProjectTargetResolver,
    SelectionWorkerPool,
    _select_within_deadline,  # noqa: PLC2701
    gateway_model_request,
    project_episode_identity,
)
from exp.runtime.models import CatalogRoleName, ResolvedModel, RuntimeModelCatalog
from exp.runtime.router import (
    RouterModelCapabilityError,
    RouterRuntime,
    RouterRuntimeIntegrityError,
)
from exp.runtime.router.economics import (
    RoutedProviderComponent,
    RoutedSpendDisposition,
)
from exp.runtime.router.runtime import _PreparedSelection  # noqa: PLC2701
from exp.runtime.router.runtime_support import sticky_decision
from exp.runtime.transport.contracts import ProviderDeadlineExceeded, RequestDeadline

_TIME = datetime(2026, 8, 12, tzinfo=UTC)
_DIGEST = "a" * 64


class _Client:
    """Deterministic embedding and completion client with captured structured requests."""

    def __init__(self) -> None:
        """Initialize controlled embeddings and provider call counters."""
        self.embedding_values: tuple[Embedding, ...] | Exception = (Embedding(values=(1.0, 0.0)),)
        self.embed_calls = 0
        self.complete_calls = 0
        self.completion_error: Exception | None = None
        self.requests: list[ModelRequest] = []

    def embed(self, texts: Sequence[str]) -> tuple[Embedding, ...]:
        """Count embedding calls and return or raise the configured result."""
        del texts
        self.embed_calls += 1
        if isinstance(self.embedding_values, Exception):
            raise self.embedding_values
        return self.embedding_values

    def complete(self, request: ModelRequest) -> ModelResponse:
        """Record the request and apply the configured completion outcome."""
        self.complete_calls += 1
        if self.completion_error is not None:
            error, self.completion_error = self.completion_error, None
            raise error
        self.requests.append(request)
        return ModelResponse(
            output=AssistantAction(
                tool_calls=(ToolCall(call_id="call-out", name="write", arguments={"x": 1}),)
            ),
            model=_snapshot("cheap"),
            economics=OperationEconomics(
                usage=Usage(input_tokens=7, output_tokens=3, cached_input_tokens=2)
            ),
            finish_reason=ModelFinishReason.COMPLETED,
        )


class _Catalog:
    """Exact static identity catalog with no environment or provider access."""

    def __init__(
        self,
        snapshots: dict[str, ModelSnapshot],
        client: _Client,
        *,
        candidate_tools: bool = True,
    ) -> None:
        """Bind the fixture catalog to its model snapshots and client."""
        self.snapshots = snapshots
        self.client = client
        self.candidate_tools = candidate_tools
        self.resolve_calls: list[str] = []

    def snapshot(self, alias: str) -> tuple[ModelSnapshot, ModelCapabilities]:
        """Return the alias identity and its declared capabilities."""
        return self.snapshots[alias], ModelCapabilities(
            supports_tools=self.candidate_tools and alias != "embedder",
            supports_embeddings=alias == "embedder",
        )

    def resolve(self, alias: str, *, role: CatalogRoleName | None = None) -> ResolvedModel:
        """Record the resolution and attach the simulated clients."""
        del role
        self.resolve_calls.append(alias)
        snapshot, capabilities = self.snapshot(alias)
        return ResolvedModel(
            alias,
            snapshot,
            capabilities,
            self.client,
            self.client if capabilities.supports_embeddings else None,
        )


@pytest.mark.parametrize(
    "bad",
    [
        RuntimeError("embed failed"),
        (),
        (Embedding(values=(1.0, 0.0)), Embedding(values=(1.0, 0.0))),
        (Embedding(values=(1.0, 0.0, 0.0)),),
        (cast(Embedding, SimpleNamespace(values=(float("nan"), 0.0))),),
        (cast(Embedding, SimpleNamespace(values=(0.0, 0.0))),),
    ],
)
def test_request_embedding_failures_always_fall_back_with_evidence(bad: object) -> None:
    """Count, dimension, NaN, zero-vector, and embed exceptions never escape selection."""
    runtime, client = _runtime()
    client.embedding_values = cast(tuple[Embedding, ...] | Exception, bad)

    decision = runtime.select(_request(), episode_id="episode-a")

    assert decision.selected_alias == runtime.policy.baseline_alias
    assert decision.fallback_reason == "embedding_error"
    assert decision.neighbor_count == decision.paired_count == 0
    operation = runtime.selection_operation(_request(), episode_id="episode-a", decision=decision)
    assert operation.component == RoutedProviderComponent.ROUTER_EMBEDDING
    assert operation.disposition == RoutedSpendDisposition.RESERVED_AMBIGUOUS
    assert operation.operation_count == 1


def test_episode_stickiness_uses_caller_identity_and_tools_affect_request_hash() -> None:
    """An episode stays on its first alias while separate IDs and tool schemas remain distinct."""
    runtime, client = _runtime()
    first = runtime.select(_request(tool_name="read"), episode_id="episode-a")
    client.embedding_values = ()
    next_turn = runtime.select(_request(tool_name="write"), episode_id="episode-a")
    sticky = runtime.select(_request(tool_name="read"), episode_id="episode-a")
    separate = runtime.select(_request(tool_name="read"), episode_id="episode-b")

    assert first.selected_alias == next_turn.selected_alias == sticky.selected_alias == "cheap"
    assert sticky == first
    assert sticky.decision_id == first.decision_id
    assert next_turn.decision_id != first.decision_id
    assert next_turn.request_sha256 != first.request_sha256
    assert separate.selected_alias == "baseline"
    assert separate.episode_id_sha256 != first.episode_id_sha256
    # The enabled cache-switch gate embeds the later turn to weigh a fresh proposal.
    assert client.embed_calls == 3
    assert set(runtime._episode_decisions) == {  # noqa: SLF001 - privacy regression
        hashlib.sha256(b"episode-a").hexdigest(),
        hashlib.sha256(b"episode-b").hexdigest(),
    }
    assert "episode-a" not in first.model_dump_json()


def _cache_runtime(
    *,
    cache_switch: CacheSwitchGuard | None = None,
    prices: tuple[CandidateTokenPrice, ...] | None = None,
) -> tuple[RouterRuntime, _Client]:
    """Build one runtime with an optional cache-switch gate and frozen prices.

    Args:
        cache_switch: Optional gate overriding the policy default.
        prices: Optional pricing rows in fit-time candidate order.

    Returns:
        Activated runtime and its deterministic shared client.
    """
    policy, manifest, bank, snapshots, client = _fixture()
    if cache_switch is not None:
        policy = policy.model_copy(
            update={"guard": policy.guard.model_copy(update={"cache_switch": cache_switch})}
        )
    runtime = RouterRuntime(
        policy,
        manifest,
        bank,
        cast(RuntimeModelCatalog, _Catalog(snapshots, client)),
        pricing_snapshot_id="pricing-a",
        pricing_snapshot_sha256=_DIGEST,
        pricing_candidate_aliases=bank.candidate_aliases,
        pricing_candidate_prices=prices,
    )
    return runtime, client


def _sticky_baseline_with_fresh_cheap_proposal(
    runtime: RouterRuntime,
    client: _Client,
) -> tuple[ModelRequest, _PreparedSelection]:
    """Retain a baseline sticky episode, then compute one fresh cheap proposal.

    Args:
        runtime: Activated runtime under test.
        client: Shared deterministic embedding client.

    Returns:
        The proposal's request and its unretained prepared selection.
    """
    client.embedding_values = RuntimeError("embed failed")
    first = runtime.select(_request(), episode_id="episode-cache")
    assert first.selected_alias == "baseline"
    assert first.switch_outcome is None
    client.embedding_values = (Embedding(values=(1.0, 0.0)),)
    request = _request(tool_name="write")
    prepared = runtime._select_unretained(request, episode_id="episode-cache")  # noqa: SLF001
    assert prepared.decision.selected_alias == "cheap"
    assert prepared.decision.switch_outcome is None
    return request, prepared


def test_warm_sticky_episode_suppresses_a_small_quality_gain_switch() -> None:
    """A fresh proposal below the amortized threshold stays on the sticky alias."""
    runtime, client = _cache_runtime(
        cache_switch=CacheSwitchGuard(switch_gain_per_amortized_usd=1e9),
        prices=(
            CandidateTokenPrice(
                candidate_alias="baseline",
                input_usd_per_million_tokens=0.5,
                output_usd_per_million_tokens=1.5,
                cached_input_usd_per_million_tokens=0.05,
            ),
            CandidateTokenPrice(
                candidate_alias="cheap",
                input_usd_per_million_tokens=0.1,
                output_usd_per_million_tokens=0.4,
                cache_write_usd_per_million_tokens=50.0,
            ),
        ),
    )
    request, prepared = _sticky_baseline_with_fresh_cheap_proposal(runtime, client)

    retained = runtime._retain_prepared_selection(  # noqa: SLF001 - gateway seam
        request,
        episode_id="episode-cache",
        prepared=prepared,
    )

    assert retained.selected_alias == "baseline"
    assert retained.switch_outcome == "switch_suppressed_cache"
    assert runtime.select(request, episode_id="episode-cache") == retained
    assert client.embed_calls == 2


def test_missing_pricing_rows_fail_closed_to_the_sticky_alias() -> None:
    """A snapshot without candidate rows cannot prove the switch is amortization free."""
    runtime, client = _cache_runtime()
    request, prepared = _sticky_baseline_with_fresh_cheap_proposal(runtime, client)

    retained = runtime._retain_prepared_selection(  # noqa: SLF001 - gateway seam
        request,
        episode_id="episode-cache",
        prepared=prepared,
    )

    assert retained.selected_alias == "baseline"
    assert retained.switch_outcome == "switch_suppressed_cache"


def test_large_fitted_gain_switches_the_sticky_episode_and_is_recorded() -> None:
    """A gain above the amortized threshold adopts the proposal and resets the episode."""
    runtime, client = _cache_runtime(
        prices=(
            CandidateTokenPrice(
                candidate_alias="baseline",
                input_usd_per_million_tokens=0.5,
                output_usd_per_million_tokens=1.5,
            ),
            CandidateTokenPrice(
                candidate_alias="cheap",
                input_usd_per_million_tokens=0.1,
                output_usd_per_million_tokens=0.4,
            ),
        ),
    )
    request, prepared = _sticky_baseline_with_fresh_cheap_proposal(runtime, client)

    retained = runtime._retain_prepared_selection(  # noqa: SLF001 - gateway seam
        request,
        episode_id="episode-cache",
        prepared=prepared,
    )
    later = runtime.select(_request(), episode_id="episode-cache")

    assert retained.selected_alias == "cheap"
    assert retained.switch_outcome == "switched"
    assert later.selected_alias == "cheap"
    assert later.switch_outcome is None
    assert client.embed_calls == 3


def test_ordinary_later_turn_reaches_the_cache_switch_gate() -> None:
    """A later episode turn computes a fresh proposal and can switch through select."""
    runtime, client = _cache_runtime(
        prices=(
            CandidateTokenPrice(
                candidate_alias="baseline",
                input_usd_per_million_tokens=0.5,
                output_usd_per_million_tokens=1.5,
            ),
            CandidateTokenPrice(
                candidate_alias="cheap",
                input_usd_per_million_tokens=0.1,
                output_usd_per_million_tokens=0.4,
            ),
        ),
    )
    client.embedding_values = RuntimeError("embed failed")
    first = runtime.select(_request(), episode_id="episode-later")
    assert first.selected_alias == "baseline"
    client.embedding_values = (Embedding(values=(1.0, 0.0)),)

    later = runtime.select(_request(tool_name="write"), episode_id="episode-later")

    assert later.selected_alias == "cheap"
    assert later.switch_outcome == "switched"
    assert client.embed_calls == 2


def test_fallback_proposal_never_resets_a_sticky_episode() -> None:
    """A later-turn embedding fallback to baseline keeps the cheaper sticky alias."""
    runtime, client = _cache_runtime(
        prices=(
            CandidateTokenPrice(
                candidate_alias="baseline",
                input_usd_per_million_tokens=0.5,
                output_usd_per_million_tokens=1.5,
            ),
            CandidateTokenPrice(
                candidate_alias="cheap",
                input_usd_per_million_tokens=0.1,
                output_usd_per_million_tokens=0.4,
            ),
        ),
    )
    first = runtime.select(_request(), episode_id="episode-fallback")
    assert first.selected_alias == "cheap"
    client.embedding_values = RuntimeError("embed failed")

    later = runtime.select(_request(tool_name="write"), episode_id="episode-fallback")

    assert later.selected_alias == "cheap"
    assert later.fallback_reason is None
    assert later.switch_outcome is None


def test_disabled_cache_switch_gate_keeps_legacy_unconditional_stickiness() -> None:
    """An explicitly disabled gate never switches and records no outcome."""
    runtime, client = _cache_runtime(
        cache_switch=CacheSwitchGuard(enabled=False),
        prices=(
            CandidateTokenPrice(
                candidate_alias="baseline",
                input_usd_per_million_tokens=0.5,
                output_usd_per_million_tokens=1.5,
            ),
            CandidateTokenPrice(
                candidate_alias="cheap",
                input_usd_per_million_tokens=0.1,
                output_usd_per_million_tokens=0.4,
            ),
        ),
    )
    request, prepared = _sticky_baseline_with_fresh_cheap_proposal(runtime, client)

    retained = runtime._retain_prepared_selection(  # noqa: SLF001 - gateway seam
        request,
        episode_id="episode-cache",
        prepared=prepared,
    )

    assert retained.selected_alias == "baseline"
    assert retained.switch_outcome is None
    assert retained == sticky_decision(
        runtime._episode_decisions[  # noqa: SLF001 - legacy equivalence regression
            hashlib.sha256(b"episode-cache").hexdigest()
        ],
        retained.request_sha256,
    )


def test_artifact_mutation_and_pricing_or_alias_drift_block_activation() -> None:
    """Artifact integrity rejects while request-time problems conservatively fall back."""
    policy, manifest, bank, snapshots, client = _fixture()
    catalog = cast(RuntimeModelCatalog, _Catalog(snapshots, client))
    with pytest.raises(RouterRuntimeIntegrityError, match="pricing snapshot"):
        RouterRuntime(
            policy,
            manifest,
            bank,
            catalog,
            pricing_snapshot_id="pricing-b",
            pricing_snapshot_sha256=_DIGEST,
            pricing_candidate_aliases=bank.candidate_aliases,
        )
    drifted = dict(snapshots)
    drifted["cheap"] = snapshots["cheap"].model_copy(update={"connection_sha256": "f" * 64})
    with pytest.raises(RouterRuntimeIntegrityError, match="cannot resolve policy pins"):
        RouterRuntime(
            policy,
            manifest,
            bank,
            cast(RuntimeModelCatalog, _Catalog(drifted, client)),
            pricing_snapshot_id="pricing-a",
            pricing_snapshot_sha256=_DIGEST,
            pricing_candidate_aliases=bank.candidate_aliases,
        )
    runtime = RouterRuntime(
        policy,
        manifest,
        bank,
        catalog,
        pricing_snapshot_id="pricing-a",
        pricing_snapshot_sha256=_DIGEST,
        pricing_candidate_aliases=bank.candidate_aliases,
    )
    bank.scores.setflags(write=True)
    bank.scores[0, 0] = 0.0
    assert runtime.select(_request(), episode_id="episode-a").selected_alias == "cheap"
    with pytest.raises(ValueError, match="cannot set WRITEABLE flag"):
        runtime.bank.scores.setflags(write=True)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("bank_artifact_id", "bank-b", "bank artifact"),
        ("bank_sha256", "f" * 64, "bank digest"),
        ("fit_evaluation_id", "fit-b", "fit evaluation"),
        ("evaluation_plan_id", "plan-b", "evaluation plan"),
        ("evaluation_plan_sha256", "f" * 64, "evaluation plan digest"),
        ("task_set_id", "tasks-b", "task set"),
        ("task_set_sha256", "f" * 64, "task-set digest"),
        ("evaluation_protocols_sha256", "f" * 64, "evaluation protocol scope"),
        ("embedder_alias", "embedder-b", "embedder alias"),
        ("feature_extractor_id", "request-visible-v3", "feature extractor"),
        ("feature_schema_sha256", "f" * 64, "feature schema"),
        ("pricing_snapshot_id", "pricing-b", "pricing snapshot"),
        ("pricing_snapshot_sha256", "f" * 64, "pricing snapshot digest"),
        ("candidate_aliases", ("cheap", "baseline"), "candidate aliases"),
        ("task_ids", tuple(reversed(tuple(f"task-{index}" for index in range(8)))), "bank rows"),
    ],
)
def test_final_fit_pins_reject_activation_before_embedding(
    field: str, value: object, message: str
) -> None:
    """Every final W10 policy/bank identity mismatch blocks runtime activation."""
    policy, manifest, bank, snapshots, client = _fixture()
    drifted = manifest.model_copy(update={field: value})

    with pytest.raises(RouterRuntimeIntegrityError, match=message):
        RouterRuntime(
            policy,
            drifted,
            bank,
            cast(RuntimeModelCatalog, _Catalog(snapshots, client)),
            pricing_snapshot_id="pricing-a",
            pricing_snapshot_sha256=_DIGEST,
            pricing_candidate_aliases=bank.candidate_aliases,
        )
    assert client.embed_calls == 0
    assert client.requests == []


def test_pricing_digest_and_candidate_order_reject_before_embedding() -> None:
    """Runtime pricing must match the policy manifest and exact ordered candidate scope."""
    policy, manifest, bank, snapshots, client = _fixture()
    catalog = cast(RuntimeModelCatalog, _Catalog(snapshots, client))
    with pytest.raises(RouterRuntimeIntegrityError, match="pricing manifest"):
        RouterRuntime(
            policy,
            manifest,
            bank,
            catalog,
            pricing_snapshot_id="pricing-a",
            pricing_snapshot_sha256="f" * 64,
            pricing_candidate_aliases=bank.candidate_aliases,
        )
    with pytest.raises(RouterRuntimeIntegrityError, match="pricing candidates"):
        RouterRuntime(
            policy,
            manifest,
            bank,
            catalog,
            pricing_snapshot_id="pricing-a",
            pricing_snapshot_sha256=_DIGEST,
            pricing_candidate_aliases=tuple(reversed(bank.candidate_aliases)),
        )
    assert client.embed_calls == 0


def test_decision_integrity_error_is_not_converted_to_embedding_fallback() -> None:
    """A post-activation policy mutation remains fatal instead of silently selecting baseline."""
    runtime, client = _runtime()
    object.__setattr__(runtime.policy.guard, "uncertainty_multiplier", 0.0)

    with pytest.raises(ValueError, match="finite and positive"):
        runtime.select(_request(), episode_id="episode-a")
    assert client.embed_calls == 1


def test_store_backed_load_verifies_artifacts_and_normalizes_failures(tmp_path: Path) -> None:
    """The public loader composes exact pricing, bank, policy, and catalog artifacts."""
    store, policy, catalog, client = _persist_runtime_fixture(tmp_path)

    runtime = RouterRuntime.load(
        store,
        policy.policy_id,
        catalog,
        pricing_snapshot_id=policy.pricing_snapshot_id,
    )
    assert runtime.select(_request(), episode_id="episode-a").selected_alias == "cheap"
    with pytest.raises(RouterRuntimeIntegrityError, match="router policy missing-policy"):
        RouterRuntime.load(
            store,
            "missing-policy",
            catalog,
            pricing_snapshot_id=policy.pricing_snapshot_id,
        )
    with pytest.raises(RouterRuntimeIntegrityError, match="router policy pricing-a"):
        RouterRuntime.load(
            store,
            "pricing-a",
            catalog,
            pricing_snapshot_id=policy.pricing_snapshot_id,
        )
    assert client.embed_calls == 1


@pytest.mark.parametrize(
    "seal_mutation",
    [
        "omit-policy:fit-a",
        "omit-policy:bank-a",
        "omit-bank:fit-a",
        "omit-bank:plan-a",
        "omit-bank:tasks-a",
        "omit-bank:pricing-a",
        "wrong-bank:plan-a",
        "extra-bank",
    ],
)
def test_store_load_requires_exact_canonical_artifact_input_chain(
    tmp_path: Path, seal_mutation: str
) -> None:
    """Missing, extra, or wrong-digest W10 inputs reject before model resolution."""
    store, policy, catalog, client = _persist_runtime_fixture(tmp_path, seal_mutation=seal_mutation)
    concrete = cast(_Catalog, catalog)

    with pytest.raises(RouterRuntimeIntegrityError, match="router policy"):
        RouterRuntime.load(
            store,
            policy.policy_id,
            catalog,
            pricing_snapshot_id=policy.pricing_snapshot_id,
        )
    assert concrete.resolve_calls == []
    assert client.embed_calls == 0


@pytest.mark.parametrize("drift_alias", ["baseline", "embedder"])
def test_resolved_catalog_identity_cannot_diverge_from_snapshot_pin(drift_alias: str) -> None:
    """Activation verifies the actual resolved client identity, not a prior snapshot lookup."""
    policy, manifest, bank, snapshots, client = _fixture()

    class _SplitCatalog(_Catalog):
        """Resolve selected aliases through distinct clients."""

        def resolve(self, alias: str, *, role: CatalogRoleName | None = None) -> ResolvedModel:
            """Substitute the alternate client on the selected alias."""
            del role
            resolved = super().resolve(alias)
            if alias == drift_alias:
                return ResolvedModel(
                    alias,
                    resolved.snapshot.model_copy(update={"connection_sha256": "f" * 64}),
                    resolved.capabilities,
                    resolved.client,
                    resolved.embedding_client,
                )
            return resolved

    with pytest.raises(RouterRuntimeIntegrityError, match="cannot resolve policy pins"):
        RouterRuntime(
            policy,
            manifest,
            bank,
            cast(RuntimeModelCatalog, _SplitCatalog(snapshots, client)),
            pricing_snapshot_id=policy.pricing_snapshot_id,
            pricing_snapshot_sha256=policy.pricing_snapshot_sha256,
            pricing_candidate_aliases=manifest.candidate_aliases,
        )
    assert client.embed_calls == 0


def test_catalog_resolution_failure_is_normalized_to_integrity_error() -> None:
    """Catalog lookup failures never leak a provider-specific activation exception."""
    policy, manifest, bank, snapshots, client = _fixture()

    class _BrokenCatalog(_Catalog):
        """Simulate a catalog that cannot construct its model clients."""

        def resolve(self, alias: str, *, role: CatalogRoleName | None = None) -> ResolvedModel:
            """Raise a resolution failure identifying the alias."""
            del role
            raise RuntimeError(f"cannot resolve {alias}")

    with pytest.raises(RouterRuntimeIntegrityError, match="cannot resolve policy pins"):
        RouterRuntime(
            policy,
            manifest,
            bank,
            cast(RuntimeModelCatalog, _BrokenCatalog(snapshots, client)),
            pricing_snapshot_id=policy.pricing_snapshot_id,
            pricing_snapshot_sha256=policy.pricing_snapshot_sha256,
            pricing_candidate_aliases=manifest.candidate_aliases,
        )


def test_embedder_candidate_alias_overlap_requires_the_same_frozen_identity() -> None:
    """An embedder alias cannot hide a differently pinned routed-candidate snapshot.

    The regression rejects activation before the runtime can dispatch any provider call.
    """
    policy, manifest, bank, snapshots, client = _fixture()
    different = policy.model_copy(
        update={
            "embedder_alias": "baseline",
            "embedder": snapshots["embedder"],
        }
    )
    with pytest.raises(RouterRuntimeIntegrityError, match="embedder alias overlaps"):
        RouterRuntime(
            different,
            manifest.model_copy(
                update={"embedder_alias": "baseline", "embedder": snapshots["embedder"]}
            ),
            bank,
            cast(RuntimeModelCatalog, _Catalog(snapshots, client)),
            pricing_snapshot_id=policy.pricing_snapshot_id,
            pricing_snapshot_sha256=policy.pricing_snapshot_sha256,
            pricing_candidate_aliases=manifest.candidate_aliases,
        )
    assert client.embed_calls == 0

    embedding_capabilities = ModelCapabilities(supports_tools=True, supports_embeddings=True)
    overlapping_snapshot = snapshots["baseline"].model_copy(
        update={"capabilities_sha256": embedding_capabilities.identity_sha256()}
    )
    overlapping_candidates = tuple(
        candidate.model_copy(update={"model": overlapping_snapshot})
        if candidate.alias == "baseline"
        else candidate
        for candidate in policy.candidates
    )
    same = policy.model_copy(
        update={
            "candidates": overlapping_candidates,
            "embedder_alias": "baseline",
            "embedder": overlapping_snapshot,
        }
    )
    same_manifest = manifest.model_copy(
        update={
            "embedder_alias": "baseline",
            "embedder": overlapping_snapshot,
        }
    )

    class _OverlapCatalog(_Catalog):
        """Expose overlapping capabilities for alias identity checks."""

        def snapshot(self, alias: str) -> tuple[ModelSnapshot, ModelCapabilities]:
            """Return the fixture's overlapping capability declarations."""
            snapshot = self.snapshots[alias]
            return snapshot, ModelCapabilities(
                supports_tools=alias in {"baseline", "cheap"},
                supports_embeddings=alias == "baseline",
            )

    runtime = RouterRuntime(
        same,
        same_manifest,
        bank,
        cast(
            RuntimeModelCatalog,
            _OverlapCatalog({**snapshots, "baseline": overlapping_snapshot}, client),
        ),
        pricing_snapshot_id=policy.pricing_snapshot_id,
        pricing_snapshot_sha256=policy.pricing_snapshot_sha256,
        pricing_candidate_aliases=manifest.candidate_aliases,
    )
    assert runtime.policy.embedder == runtime.policy.candidates[0].model


def test_prepared_selections_keep_physical_evidence_local_until_atomic_retain() -> None:
    """Concurrent-equivalent bundles cannot collide or publish before explicit retain."""
    runtime, client = _runtime()
    request = _request()
    first = runtime._select_unretained(request, episode_id="episode-a")  # noqa: SLF001
    client.embedding_values = RuntimeError("embed failed")
    second = runtime._select_unretained(request, episode_id="episode-a")  # noqa: SLF001

    assert first is not second
    assert first.disposition == RoutedSpendDisposition.LOCALLY_PRICED
    assert second.disposition == RoutedSpendDisposition.RESERVED_AMBIGUOUS
    assert runtime._episode_decisions == {}  # noqa: SLF001 - publication boundary
    assert runtime._request_decisions == {}  # noqa: SLF001 - publication boundary

    retained = runtime._retain_prepared_selection(  # noqa: SLF001
        request,
        episode_id="episode-a",
        prepared=first,
    )
    first_operation = runtime.selection_operation(
        request,
        episode_id="episode-a",
        decision=retained,
    )
    reconciled = runtime._retain_prepared_selection(  # noqa: SLF001
        request,
        episode_id="episode-a",
        prepared=second,
    )
    second_operation = runtime.selection_operation(
        request,
        episode_id="episode-a",
        decision=reconciled,
    )

    assert reconciled == retained
    assert first_operation.disposition == RoutedSpendDisposition.LOCALLY_PRICED
    assert second_operation.disposition == RoutedSpendDisposition.RESERVED_AMBIGUOUS
    assert client.embed_calls == 2


def test_project_resolver_selects_the_runtime_bound_to_the_target_catalog_digest() -> None:
    """Selection resolves the runtime keyed by the target's own catalog digest."""
    old_runtime, _old_client = _runtime()
    new_runtime, _new_client = _runtime()
    other_digest = "b" * 64
    resolver = RouterProjectTargetResolver(
        {
            ("project-one", "activation-one", _DIGEST): old_runtime,
            ("project-one", "activation-one", other_digest): new_runtime,
        },
        {
            ("project-one", "activation-one", _DIGEST, "baseline"): "exact-old",
            ("project-one", "activation-one", _DIGEST, "cheap"): "exact-old",
            ("project-one", "activation-one", other_digest, "baseline"): "exact-new",
            ("project-one", "activation-one", other_digest, "cheap"): "exact-new",
        },
    )
    request = GatewayRequest(
        surface=GatewayApiSurface.CHAT_COMPLETIONS,
        messages=(GatewayMessage(role="user", content="route"),),
    )

    old_selection = asyncio.run(
        resolver.select(
            target=ProjectTarget(
                project_ref="project-one",
                activation_ref="activation-one",
                catalog_sha256=_DIGEST,
            ),
            request=request,
            episode_namespace=("org", "identity", "revision", "episode-old"),
            deadline_monotonic=__import__("time").monotonic() + 1,
        )
    )
    new_selection = asyncio.run(
        resolver.select(
            target=ProjectTarget(
                project_ref="project-one",
                activation_ref="activation-one",
                catalog_sha256=other_digest,
            ),
            request=request,
            episode_namespace=("org", "identity", "revision", "episode-new"),
            deadline_monotonic=__import__("time").monotonic() + 1,
        )
    )

    assert old_selection.exact_model_id == "exact-old"
    assert new_selection.exact_model_id == "exact-new"


def test_project_resolver_retains_failed_embedding_evidence_without_reembedding() -> None:
    """A failed physical embed binds ambiguous accounting through gateway selection."""
    runtime, client = _runtime()
    client.embedding_values = RuntimeError("embed failed")
    target = ProjectTarget(
        project_ref="project-one",
        activation_ref="activation-one",
        catalog_sha256=_DIGEST,
    )
    resolver = RouterProjectTargetResolver(
        {("project-one", "activation-one", _DIGEST): runtime},
        {("project-one", "activation-one", _DIGEST, "baseline"): "exact-baseline"},
    )
    request = GatewayRequest(
        surface=GatewayApiSurface.CHAT_COMPLETIONS,
        messages=(GatewayMessage(role="user", content="route"),),
    )
    namespace = ("org", "identity", "revision", "episode")

    selection = asyncio.run(
        resolver.select(
            target=target,
            request=request,
            episode_namespace=namespace,
            deadline_monotonic=__import__("time").monotonic() + 1,
        )
    )
    continued = asyncio.run(
        resolver.select(
            target=target,
            request=request.model_copy(
                update={
                    "messages": (
                        *request.messages,
                        GatewayMessage(role="user", content="next"),
                    )
                }
            ),
            episode_namespace=namespace,
            deadline_monotonic=__import__("time").monotonic() + 1,
        )
    )

    assert selection.selected_alias == "baseline"
    assert continued.selected_alias == selection.selected_alias
    assert client.embed_calls == 1
    assert len(runtime._request_decisions) == 1  # noqa: SLF001 - accounting regression
    decision = next(iter(runtime._request_decisions.values()))  # noqa: SLF001
    operation = runtime.selection_operation(
        gateway_model_request(request),
        episode_id=project_episode_identity(namespace),
        decision=decision,
    )
    assert operation.disposition == RoutedSpendDisposition.RESERVED_AMBIGUOUS
    assert operation.operation_count == 1


def test_timed_out_project_selection_cannot_publish_late_sticky_state() -> None:
    """A detached blocking embed remains unretained after its request deadline expires."""
    runtime, client = _runtime()
    recorded: list[object] = []
    runtime._decision_sink = recorded.append  # noqa: SLF001 - deadline publication regression
    entered = threading.Event()
    release = threading.Event()
    completed = threading.Event()

    def blocking_embed(texts: Sequence[str]) -> tuple[Embedding, ...]:
        """Hold selection beyond the gateway deadline, then report completion."""
        del texts
        entered.set()
        release.wait(timeout=1)
        completed.set()
        return (Embedding(values=(1.0, 0.0)),)

    client.__dict__["embed"] = blocking_embed
    target = ProjectTarget(
        project_ref="project-one",
        activation_ref="activation-one",
        catalog_sha256=_DIGEST,
    )
    resolver = RouterProjectTargetResolver(
        {("project-one", "activation-one", _DIGEST): runtime},
        {("project-one", "activation-one", _DIGEST, "cheap"): "exact-cheap"},
    )
    request = GatewayRequest(
        surface=GatewayApiSurface.CHAT_COMPLETIONS,
        messages=(GatewayMessage(role="user", content="route"),),
    )

    async def scenario() -> None:
        """Expire the wrapper while the unretained worker remains blocked."""
        selection = asyncio.create_task(
            resolver.select(
                target=target,
                request=request,
                episode_namespace=("org", "identity", "revision", "episode"),
                deadline_monotonic=__import__("time").monotonic() + 0.01,
            )
        )
        await asyncio.to_thread(entered.wait, 1)
        with pytest.raises(ProviderDeadlineExceeded):
            await selection
        release.set()
        await asyncio.to_thread(completed.wait, 1)
        await asyncio.sleep(0)

    asyncio.run(scenario())

    assert runtime._episode_decisions == {}  # noqa: SLF001 - deadline isolation regression
    assert runtime._request_decisions == {}  # noqa: SLF001 - deadline isolation regression
    assert recorded == []


def test_blocking_selection_matches_async_selection_and_shares_sticky_state() -> None:
    """The synchronous seam returns the async decision and reuses its retained state."""
    runtime, client = _runtime()
    target = ProjectTarget(
        project_ref="project-one",
        activation_ref="activation-one",
        catalog_sha256=_DIGEST,
    )
    resolver = RouterProjectTargetResolver(
        {("project-one", "activation-one", _DIGEST): runtime},
        {
            ("project-one", "activation-one", _DIGEST, "baseline"): "exact-baseline",
            ("project-one", "activation-one", _DIGEST, "cheap"): "exact-cheap",
        },
    )
    request = GatewayRequest(
        surface=GatewayApiSurface.CHAT_COMPLETIONS,
        messages=(GatewayMessage(role="user", content="route"),),
    )
    namespace = ("org", "identity", "revision", "episode")

    blocking = resolver.select_blocking(
        target=target,
        request=request,
        episode_namespace=namespace,
        deadline_monotonic=__import__("time").monotonic() + 1,
    )
    async_selection = asyncio.run(
        resolver.select(
            target=target,
            request=request,
            episode_namespace=namespace,
            deadline_monotonic=__import__("time").monotonic() + 1,
        )
    )

    assert async_selection == blocking
    assert client.embed_calls == 1


def test_blocking_selection_falls_back_to_frozen_baseline_on_embedding_failure() -> None:
    """A request-time embed failure lands the conservative baseline synchronously."""
    runtime, client = _runtime()
    client.embedding_values = RuntimeError("embed failed")
    target = ProjectTarget(
        project_ref="project-one",
        activation_ref="activation-one",
        catalog_sha256=_DIGEST,
    )
    resolver = RouterProjectTargetResolver(
        {("project-one", "activation-one", _DIGEST): runtime},
        {("project-one", "activation-one", _DIGEST, "baseline"): "exact-baseline"},
    )
    request = GatewayRequest(
        surface=GatewayApiSurface.CHAT_COMPLETIONS,
        messages=(GatewayMessage(role="user", content="route"),),
    )

    selection = resolver.select_blocking(
        target=target,
        request=request,
        episode_namespace=("org", "identity", "revision", "episode"),
        deadline_monotonic=__import__("time").monotonic() + 1,
    )

    assert selection.selected_alias == "baseline"
    assert selection.exact_model_id == "exact-baseline"
    assert selection.fallback_reason == "embedding_error"
    assert client.embed_calls == 1


def test_blocking_selection_deadline_expiring_mid_embed_fails_without_late_sticky_state() -> None:
    """A blocked embed frees the caller at the deadline and never publishes sticky state."""
    runtime, client = _runtime()
    recorded: list[object] = []
    runtime._decision_sink = recorded.append  # noqa: SLF001 - deadline publication regression
    release = threading.Event()
    completed = threading.Event()

    def blocking_embed(texts: Sequence[str]) -> tuple[Embedding, ...]:
        """Hold selection beyond the gateway deadline, then report completion."""
        del texts
        release.wait(timeout=1)
        completed.set()
        return (Embedding(values=(1.0, 0.0)),)

    client.__dict__["embed"] = blocking_embed
    resolver = RouterProjectTargetResolver(
        {("project-one", "activation-one", _DIGEST): runtime},
        {("project-one", "activation-one", _DIGEST, "cheap"): "exact-cheap"},
    )
    request = GatewayRequest(
        surface=GatewayApiSurface.CHAT_COMPLETIONS,
        messages=(GatewayMessage(role="user", content="route"),),
    )

    with pytest.raises(ProviderDeadlineExceeded):
        resolver.select_blocking(
            target=ProjectTarget(
                project_ref="project-one",
                activation_ref="activation-one",
                catalog_sha256=_DIGEST,
            ),
            request=request,
            episode_namespace=("org", "identity", "revision", "episode"),
            deadline_monotonic=__import__("time").monotonic() + 0.01,
        )
    release.set()
    assert completed.wait(timeout=1)

    assert runtime._episode_decisions == {}  # noqa: SLF001 - deadline isolation regression
    assert runtime._request_decisions == {}  # noqa: SLF001 - deadline isolation regression
    assert recorded == []


def test_timed_out_queued_selection_is_cancelled_and_never_embeds() -> None:
    """A queued selection abandoned at its deadline is cancelled before it runs."""
    runtime, client = _runtime()
    release = threading.Event()
    embed_calls: list[int] = []

    def blocking_embed(texts: Sequence[str]) -> tuple[Embedding, ...]:
        """Count each embed and hold the single worker until released."""
        del texts
        embed_calls.append(1)
        release.wait(timeout=1)
        return (Embedding(values=(1.0, 0.0)),)

    client.__dict__["embed"] = blocking_embed
    resolver = RouterProjectTargetResolver(
        {("project-one", "activation-one", _DIGEST): runtime},
        {("project-one", "activation-one", _DIGEST, "cheap"): "exact-cheap"},
        maximum_outstanding_selections=1,
    )
    target = ProjectTarget(
        project_ref="project-one",
        activation_ref="activation-one",
        catalog_sha256=_DIGEST,
    )
    request = GatewayRequest(
        surface=GatewayApiSurface.CHAT_COMPLETIONS,
        messages=(GatewayMessage(role="user", content="route"),),
    )
    occupant = threading.Thread(
        target=resolver.select_blocking,
        kwargs={
            "target": target,
            "request": request,
            "episode_namespace": ("org", "identity", "revision", "episode-one"),
            "deadline_monotonic": __import__("time").monotonic() + 5,
        },
    )
    occupant.start()
    while not embed_calls:
        __import__("time").sleep(0.005)

    with pytest.raises(ProviderDeadlineExceeded):
        resolver.select_blocking(
            target=target,
            request=request,
            episode_namespace=("org", "identity", "revision", "episode-two"),
            deadline_monotonic=__import__("time").monotonic() + 0.05,
        )
    release.set()
    occupant.join(timeout=1)

    assert embed_calls == [1]


def test_resolver_generations_sharing_one_pool_keep_the_aggregate_selection_bound() -> None:
    """A replacement resolver generation cannot widen the shared selection bound."""
    occupying_runtime, occupying_client = _runtime()
    reloaded_runtime, reloaded_client = _runtime()
    release = threading.Event()
    entered = threading.Event()

    def blocking_embed(texts: Sequence[str]) -> tuple[Embedding, ...]:
        """Hold the only shared worker until the test releases it."""
        del texts
        entered.set()
        release.wait(timeout=1)
        return (Embedding(values=(1.0, 0.0)),)

    occupying_client.__dict__["embed"] = blocking_embed
    workers = SelectionWorkerPool(maximum_outstanding_selections=1)
    exact_models = {("project-one", "activation-one", _DIGEST, "cheap"): "exact-cheap"}
    occupying = RouterProjectTargetResolver(
        {("project-one", "activation-one", _DIGEST): occupying_runtime},
        exact_models,
        selection_workers=workers,
    )
    reloaded = RouterProjectTargetResolver(
        {("project-one", "activation-one", _DIGEST): reloaded_runtime},
        exact_models,
        selection_workers=workers,
    )
    target = ProjectTarget(
        project_ref="project-one",
        activation_ref="activation-one",
        catalog_sha256=_DIGEST,
    )
    request = GatewayRequest(
        surface=GatewayApiSurface.CHAT_COMPLETIONS,
        messages=(GatewayMessage(role="user", content="route"),),
    )
    occupant = threading.Thread(
        target=occupying.select_blocking,
        kwargs={
            "target": target,
            "request": request,
            "episode_namespace": ("org", "identity", "revision", "episode-one"),
            "deadline_monotonic": __import__("time").monotonic() + 5,
        },
    )
    occupant.start()
    assert entered.wait(timeout=1)

    with pytest.raises(ProviderDeadlineExceeded):
        reloaded.select_blocking(
            target=target,
            request=request,
            episode_namespace=("org", "identity", "revision", "episode-two"),
            deadline_monotonic=__import__("time").monotonic() + 0.05,
        )
    release.set()
    occupant.join(timeout=1)

    assert reloaded_client.embed_calls == 0


def test_selection_pool_shutdown_bounds_its_wait_on_a_running_selection(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Shutdown drains queued work and reports, not blocks on, a running selection."""
    runtime, client = _runtime()
    release = threading.Event()
    entered = threading.Event()

    def blocking_embed(texts: Sequence[str]) -> tuple[Embedding, ...]:
        """Occupy the only worker past the shutdown drain bound."""
        del texts
        entered.set()
        release.wait(timeout=5)
        return (Embedding(values=(1.0, 0.0)),)

    client.__dict__["embed"] = blocking_embed
    model_request = gateway_model_request(
        GatewayRequest(
            surface=GatewayApiSurface.CHAT_COMPLETIONS,
            messages=(GatewayMessage(role="user", content="route"),),
        )
    )
    workers = SelectionWorkerPool(maximum_outstanding_selections=1)
    running = workers.submit(
        runtime,
        model_request,
        episode_id="episode-one",
        deadline=RequestDeadline(time.monotonic() + 5),
    )
    queued = workers.submit(
        runtime,
        model_request,
        episode_id="episode-two",
        deadline=RequestDeadline(time.monotonic() + 5),
    )
    assert entered.wait(timeout=1)

    started = time.monotonic()
    with caplog.at_level("WARNING"):
        workers.shutdown(drain_timeout_seconds=0.05)
    elapsed = time.monotonic() - started
    release.set()
    running.result(timeout=5)

    assert elapsed < 1
    assert queued.cancelled()
    assert "router selection call(s) running" in caplog.text
    assert all(
        thread.daemon
        for thread in threading.enumerate()
        if thread.name.startswith("exp-router-selection")
    )
    with pytest.raises(RuntimeError):
        workers.submit(
            runtime,
            model_request,
            episode_id="episode-three",
            deadline=RequestDeadline(time.monotonic() + 5),
        )


def test_expired_submission_that_escapes_cancellation_fails_before_embedding() -> None:
    """A worker re-checks the deadline first, so an expired pickup never embeds."""
    runtime, client = _runtime()
    model_request = gateway_model_request(
        GatewayRequest(
            surface=GatewayApiSurface.CHAT_COMPLETIONS,
            messages=(GatewayMessage(role="user", content="route"),),
        )
    )
    with pytest.raises(ProviderDeadlineExceeded):
        _select_within_deadline(
            runtime,
            model_request,
            episode_id="episode",
            deadline=RequestDeadline(__import__("time").monotonic() - 1),
        )
    assert client.embed_calls == 0


def test_blocking_selection_expired_deadline_raises_before_any_selection_work() -> None:
    """An already-expired request deadline fails closed without touching the client."""
    runtime, client = _runtime()
    resolver = RouterProjectTargetResolver(
        {("project-one", "activation-one", _DIGEST): runtime},
        {("project-one", "activation-one", _DIGEST, "cheap"): "exact-cheap"},
    )
    request = GatewayRequest(
        surface=GatewayApiSurface.CHAT_COMPLETIONS,
        messages=(GatewayMessage(role="user", content="route"),),
    )

    with pytest.raises(ProviderDeadlineExceeded):
        resolver.select_blocking(
            target=ProjectTarget(
                project_ref="project-one",
                activation_ref="activation-one",
                catalog_sha256=_DIGEST,
            ),
            request=request,
            episode_namespace=("org", "identity", "revision", "episode"),
            deadline_monotonic=__import__("time").monotonic() - 1,
        )

    assert client.embed_calls == 0
    assert runtime._episode_decisions == {}  # noqa: SLF001 - deadline isolation regression
    assert runtime._request_decisions == {}  # noqa: SLF001 - deadline isolation regression


def test_cached_selection_and_completion_reuse_sealed_activation_without_rehashing() -> None:
    """Forged decisions reject while exact retries reuse immutable activation state."""
    runtime, client = _runtime()
    request = _request()
    decision = runtime.select(request, episode_id="episode-a")
    forged = decision.model_copy(update={"decision_id": "forged-decision"})
    with pytest.raises(ValueError, match="exact cached"):
        runtime.complete(request, episode_id="episode-a", decision=forged)
    assert client.requests == []

    runtime.complete(request, episode_id="episode-a", decision=decision)
    runtime.complete(request, episode_id="episode-a", decision=decision)
    assert len(client.requests) == 2

    with pytest.raises(ValueError, match="cannot set WRITEABLE flag"):
        runtime.bank.scores.setflags(write=True)
    assert runtime.select(request, episode_id="episode-a") == decision


def test_complete_survives_concurrent_repopulation_after_internal_selection_eviction() -> None:
    """A valid in-flight selection survives conflicting same-episode repopulation."""
    policy, manifest, bank, snapshots, client = _fixture()
    runtime = RouterRuntime(
        policy,
        manifest,
        bank,
        cast(RuntimeModelCatalog, _Catalog(snapshots, client)),
        pricing_snapshot_id=policy.pricing_snapshot_id,
        pricing_snapshot_sha256=policy.pricing_snapshot_sha256,
        pricing_candidate_aliases=manifest.candidate_aliases,
        decision_capacity=1,
    )
    original_select = runtime._select_retained  # noqa: SLF001 - concurrency boundary regression.

    def select_then_repopulate(
        request: ModelRequest,
        *,
        episode_id: str,
    ) -> _PreparedSelection:
        """Evict and replace the returned episode before completion validation."""
        prepared = original_select(request, episode_id=episode_id)
        original_select(_request(tool_name="evict"), episode_id="other-episode")
        client.embedding_values = ()
        replacement = original_select(
            _request(tool_name="repopulate"),
            episode_id=episode_id,
        )
        client.embedding_values = (Embedding(values=(1.0, 0.0)),)
        assert prepared.decision.selected_alias == "cheap"
        assert replacement.decision.selected_alias == "baseline"
        return prepared

    runtime.__dict__["_select_retained"] = select_then_repopulate

    result = runtime.complete(_request(), episode_id="episode-a")

    assert result.decision.episode_id_sha256 == hashlib.sha256(b"episode-a").hexdigest()
    assert result.decision.selected_alias == "cheap"
    assert client.complete_calls == 1


def test_sticky_decision_identity_hashes_all_retained_evidence() -> None:
    """Unequal first-turn evidence cannot collide for the same later request and episode."""
    runtime, _client = _runtime()
    first = runtime.select(_request(tool_name="read"), episode_id="episode-a")
    changed = first.model_copy(
        update={
            "neighbor_count": first.neighbor_count + 1,
            "paired_count": first.paired_count + 1,
            "best_similarity": 0.5,
        }
    )
    request_sha256 = "f" * 64

    sticky = sticky_decision(first, request_sha256)
    changed_sticky = sticky_decision(changed, request_sha256)

    assert sticky != changed_sticky
    assert sticky.decision_id != changed_sticky.decision_id


def test_complete_validates_one_prior_decision_without_selecting_again() -> None:
    """Python completion validates and reuses the exact cached supplied decision."""
    policy, manifest, bank, snapshots, client = _fixture()
    recorded = []
    runtime = RouterRuntime(
        policy,
        manifest,
        bank,
        cast(RuntimeModelCatalog, _Catalog(snapshots, client)),
        pricing_snapshot_id="pricing-a",
        pricing_snapshot_sha256=_DIGEST,
        pricing_candidate_aliases=bank.candidate_aliases,
        decision_sink=recorded.append,
    )
    request = _request(tool_name="read")
    decision = runtime.select(request, episode_id="episode-a")
    routed = runtime.complete(request, episode_id="episode-a", decision=decision)

    assert routed.decision is decision
    assert len(recorded) == 1
    assert client.requests == [request]
    with pytest.raises(ValueError, match="does not match"):
        runtime.complete(_request(tool_name="write"), episode_id="episode-a", decision=decision)


def test_routed_completion_reconciles_alias_free_embedding_and_candidate_economics() -> None:
    """Return typed request economics without placing the selected private alias in that record."""
    policy, manifest, bank, snapshots, client = _fixture()
    embedding_capabilities = ModelCapabilities(
        supports_embeddings=True,
        input_cost_per_million_tokens_usd=0.1,
    )
    embedder = snapshots["embedder"].model_copy(
        update={
            "billing_source": BillingSource.HOST_MANAGED,
            "capabilities_sha256": embedding_capabilities.identity_sha256(),
        }
    )
    policy = policy.model_copy(update={"embedder": embedder})
    manifest = manifest.model_copy(update={"embedder": embedder})

    class _PricedCatalog(_Catalog):
        """Serve separate frozen price metadata for the embedding model."""

        def snapshot(self, alias: str) -> tuple[ModelSnapshot, ModelCapabilities]:
            """Use the embedder's independent pricing and capability metadata."""
            if alias == "embedder":
                return embedder, embedding_capabilities
            return super().snapshot(alias)

    prices = tuple(
        CandidateTokenPrice(
            candidate_alias=alias,
            input_usd_per_million_tokens=1.0,
            output_usd_per_million_tokens=2.0,
            cached_input_usd_per_million_tokens=0.5,
            cache_write_usd_per_million_tokens=1.5,
        )
        for alias in bank.candidate_aliases
    )
    runtime = RouterRuntime(
        policy,
        manifest,
        bank,
        cast(RuntimeModelCatalog, _PricedCatalog(snapshots, client)),
        pricing_snapshot_id="pricing-a",
        pricing_snapshot_sha256=_DIGEST,
        pricing_candidate_aliases=bank.candidate_aliases,
        pricing_candidate_prices=prices,
    )
    request = _request(tool_name="read")
    decision = runtime.select(request, episode_id="episode-a")
    routed = runtime.complete(request, episode_id="episode-a", decision=decision)

    economics = routed.economics
    embedding_economics = economics.router_embedding.economics
    candidate_economics = economics.selected_candidate.economics
    assert economics.router_embedding.billing_source == BillingSource.HOST_MANAGED
    assert economics.selected_candidate.billing_source == BillingSource.CUSTOMER_MANAGED
    assert economics.operation_count == 2
    assert [item.disposition for item in economics.operations] == [
        RoutedSpendDisposition.LOCALLY_PRICED,
        RoutedSpendDisposition.LOCALLY_PRICED,
    ]
    assert embedding_economics.usage is not None
    assert embedding_economics.usage.input_tokens > 0
    assert embedding_economics.cost_usd is not None
    assert candidate_economics.usage == Usage(
        input_tokens=7,
        output_tokens=3,
        cached_input_tokens=2,
    )
    assert candidate_economics.cost_usd is not None
    assert candidate_economics.cost_usd.value == pytest.approx(14.5 / 1_000_000)
    assert tuple(item.billing_source for item in economics.by_billing_source) == (
        BillingSource.CUSTOMER_MANAGED,
        BillingSource.HOST_MANAGED,
    )
    assert economics.total.cost_usd is not None
    assert economics.total.cost_usd.value == pytest.approx(
        embedding_economics.cost_usd.value + candidate_economics.cost_usd.value
    )
    serialized = economics.model_dump_json()
    assert decision.selected_alias not in serialized
    assert "model_id" not in serialized


def _request(*, tool_name: str | None = None) -> ModelRequest:
    """Construct a model request with an optional tool declaration."""
    from exp.common.tasks import ToolSchema

    tools = (
        (ToolSchema(name=tool_name, description="fixture", input_schema={"type": "object"}),)
        if tool_name is not None
        else ()
    )
    return ModelRequest(messages=(ModelMessage(role="user", content="route me"),), tools=tools)


def _runtime(*, candidate_tools: bool = True) -> tuple[RouterRuntime, _Client]:
    """Assemble a router with controllable model clients."""
    policy, manifest, bank, snapshots, client = _fixture(candidate_tools=candidate_tools)
    return (
        RouterRuntime(
            policy,
            manifest,
            bank,
            cast(
                RuntimeModelCatalog,
                _Catalog(snapshots, client, candidate_tools=candidate_tools),
            ),
            pricing_snapshot_id="pricing-a",
            pricing_snapshot_sha256=_DIGEST,
            pricing_candidate_aliases=bank.candidate_aliases,
        ),
        client,
    )


def _fixture(
    *, candidate_tools: bool = True
) -> tuple[
    KnnRouterPolicy,
    KnnBankManifest,
    KnnEvidenceBank,
    dict[str, ModelSnapshot],
    _Client,
]:
    """Build aligned routing evidence, snapshots and a recording client."""
    snapshots = {
        alias: _snapshot(alias, candidate_tools=candidate_tools)
        for alias in ("baseline", "cheap", "embedder")
    }
    client = _Client()
    bank = KnnEvidenceBank(
        task_ids=tuple(f"task-{index}" for index in range(8)),
        candidate_aliases=("baseline", "cheap"),
        embeddings=np.asarray(((1.0, 0.0),) * 8, dtype=np.float32),
        scores=np.asarray(((0.4, 1.0),) * 8, dtype=np.float32),
        candidate_costs=np.asarray(((0.5, 0.1),) * 8, dtype=np.float64),
        score_counts=np.ones((8, 2), dtype=np.int32),
        cost_counts=np.ones((8, 2), dtype=np.int32),
        workload_weights=np.ones(8, dtype=np.float64),
        novelty_floor=0.5,
    )
    digest = hashlib.sha256(bank_bytes(bank)).hexdigest()
    manifest = KnnBankManifest(
        schema_version=1,
        created_at=_TIME,
        code_revision="test",
        bank_artifact_id="bank-a",
        fit_evaluation_id="fit-a",
        evaluation_plan_id="plan-a",
        evaluation_plan_sha256=_DIGEST,
        task_set_id="tasks-a",
        task_set_sha256=_DIGEST,
        task_ids=bank.task_ids,
        candidate_aliases=bank.candidate_aliases,
        evaluation_protocols_sha256=_DIGEST,
        embedder_alias="embedder",
        embedder=snapshots["embedder"],
        feature_extractor_id="request-visible-v2",
        feature_schema_sha256=ROUTER_FEATURE_SCHEMA_SHA256,
        pricing_snapshot_id="pricing-a",
        pricing_snapshot_sha256=_DIGEST,
        bank_sha256=digest,
        embedding_dimension=2,
        novelty_floor=0.5,
        evidence_counts=tuple(
            CandidateEvidenceCount(candidate_alias=alias, scored_task_count=8, costed_task_count=8)
            for alias in bank.candidate_aliases
        ),
    )
    policy = KnnRouterPolicy(
        schema_version=1,
        created_at=_TIME,
        code_revision="test",
        policy_id="policy-a",
        baseline_alias="baseline",
        candidates=tuple(
            RoutedCandidateSnapshot(alias=alias, model=snapshots[alias])
            for alias in bank.candidate_aliases
        ),
        embedder_alias="embedder",
        embedder=snapshots["embedder"],
        feature_extractor_id=manifest.feature_extractor_id,
        feature_schema_sha256=manifest.feature_schema_sha256,
        pricing_snapshot_id="pricing-a",
        pricing_snapshot_sha256=_DIGEST,
        bank_artifact_id="bank-a",
        bank_sha256=digest,
        guard=KnnGuard(
            maximum_neighbors=8,
            minimum_paired_observations=8,
            relative_similarity_threshold=0.95,
            uncertainty_multiplier=0.5,
            quality_tolerance=0,
        ),
        fit_evaluation_id="fit-a",
        evaluation_plan_id=manifest.evaluation_plan_id,
        evaluation_plan_sha256=manifest.evaluation_plan_sha256,
        task_set_id=manifest.task_set_id,
        task_set_sha256=manifest.task_set_sha256,
        evaluation_protocols_sha256=manifest.evaluation_protocols_sha256,
        judgment_status="provisional",
    )
    return policy, manifest, bank, snapshots, client


def _snapshot(alias: str, *, candidate_tools: bool = True) -> ModelSnapshot:
    """Create one deterministic frozen model snapshot for router fixtures.

    Args:
        alias: Stable local model alias.
        candidate_tools: Whether non-embedder aliases advertise tool support.

    Returns:
        Fixture snapshot using the runtime identity digest contract.
    """
    capabilities = ModelCapabilities(
        supports_tools=candidate_tools and alias != "embedder",
        supports_embeddings=alias == "embedder",
    )
    return ModelSnapshot(
        billing_source=BillingSource.CUSTOMER_MANAGED,
        provider="test",
        model_id=alias,
        revision="fixture",
        capabilities_sha256=capabilities.identity_sha256(),
        connection_sha256="b" * 64,
    )


def _persist_runtime_fixture(
    root: Path,
    *,
    seal_mutation: str | None = None,
) -> tuple[ArtifactStore, KnnRouterPolicy, RuntimeModelCatalog, _Client]:
    """Persist the exact policy dependency chain consumed by ``RouterRuntime.load``."""
    policy, manifest, bank, snapshots, client = _fixture()
    store = ArtifactStore(ProjectPaths(root=root, project_id="project-a"))
    pricing = PricingSnapshot(
        schema_version=1,
        created_at=_TIME,
        code_revision="test",
        pricing_snapshot_id="pricing-a",
        candidate_prices=tuple(
            CandidateTokenPrice(
                candidate_alias=alias,
                input_usd_per_million_tokens=1.0,
                output_usd_per_million_tokens=2.0,
            )
            for alias in bank.candidate_aliases
        ),
    )
    pricing_manifest = store.write_json(
        artifact_id=pricing.pricing_snapshot_id,
        artifact_type="pricing-snapshot",
        envelope=pricing,
        files={"pricing.json": pricing},
    )
    pricing_input = artifact_input(pricing_manifest)
    tasks = tuple(
        TaskCase(
            task_id=task_id,
            lineage_group_id=f"lineage-{index}",
            partition="fit",
            instruction=f"route task {index}",
            workload_weight=1.0,
            source_trace_ids=(f"trace-{index}",),
        )
        for index, task_id in enumerate(bank.task_ids)
    )
    task_payload = b"\n".join(canonical_json_bytes(task) for task in tasks) + b"\n"
    task_set = TaskSet(
        schema_version=1,
        created_at=_TIME,
        code_revision="test",
        task_set_id="tasks-a",
        task_ids=bank.task_ids,
        tasks_path="tasks.jsonl",
        tasks_sha256=hashlib.sha256(task_payload).hexdigest(),
    )
    task_manifest = store.write(
        artifact_id=task_set.task_set_id,
        artifact_type="task-set",
        envelope=task_set,
        files={"task-set.json": canonical_json_bytes(task_set), "tasks.jsonl": task_payload},
    )
    task_input = artifact_input(task_manifest)
    plan = EvaluationPlan(
        schema_version=2,
        created_at=_TIME,
        inputs=tuple(
            sorted(
                (pricing_input, task_input),
                key=lambda item: item.artifact_id,
            )
        ),
        code_revision="test",
        plan_id="plan-a",
        task_set_id=task_set.task_set_id,
        candidate_snapshots=policy.candidates,
        pricing_snapshot_id=pricing.pricing_snapshot_id,
        pricing_snapshot_sha256=pricing_input.sha256,
        cells=tuple(
            EvaluationCell(
                cell_id=f"cell-{task.task_id}-{alias}",
                task_id=task.task_id,
                candidate_alias=alias,
                repeat=0,
                purpose="fit",
                execution="observed",
                observed_rollout_id=f"rollout-{task.task_id}-{alias}",
            )
            for task in tasks
            for alias in bank.candidate_aliases
        ),
    )
    plan_manifest = store.write_json(
        artifact_id=plan.plan_id,
        artifact_type="evaluation-plan",
        envelope=plan,
        files={"plan.json": plan},
    )
    plan_input = artifact_input(plan_manifest)
    protocol = EvaluationProtocol(
        protocol_id="protocol-a",
        evidence_source="production",
        agent_id="agent-a",
        simulator_id="production-a",
        rubric_id="rubric-a",
        judge_calibration_id="calibration-a",
        pricing_snapshot_id=pricing.pricing_snapshot_id,
    )
    evaluation_inputs = tuple(
        sorted(
            (plan_input, pricing_input, task_input),
            key=lambda item: item.artifact_id,
        )
    )
    rows_payload = b""
    evaluation_manifest = EvaluationDatasetManifest(
        schema_version=1,
        created_at=_TIME,
        inputs=evaluation_inputs,
        code_revision="test",
        evaluation_id="fit-a",
        evaluation_plan_id=plan.plan_id,
        evaluation_plan_sha256=plan_input.sha256,
        task_set_id=task_set.task_set_id,
        fit_task_ids=bank.task_ids,
        held_out_task_ids=(),
        candidate_snapshots=policy.candidates,
        protocols=(protocol,),
        rows_path="rows.jsonl",
        rows_sha256=hashlib.sha256(rows_payload).hexdigest(),
    )
    evaluation_record = store.write(
        artifact_id=evaluation_manifest.evaluation_id,
        artifact_type="evaluation",
        envelope=evaluation_manifest,
        files={
            "evaluation.json": canonical_json_bytes(evaluation_manifest),
            "rows.jsonl": rows_payload,
        },
    )
    evaluation_input = artifact_input(evaluation_record)
    protocol_scope = sha256_json([protocol.model_dump(mode="json")])
    bank_inputs = tuple(
        sorted(
            (evaluation_input, plan_input, pricing_input, task_input),
            key=lambda item: item.artifact_id,
        )
    )
    if seal_mutation and seal_mutation.startswith("omit-bank:"):
        omitted = seal_mutation.partition(":")[2]
        bank_inputs = tuple(item for item in bank_inputs if item.artifact_id != omitted)
    elif seal_mutation and seal_mutation.startswith("wrong-bank:"):
        changed = seal_mutation.partition(":")[2]
        bank_inputs = tuple(
            item.model_copy(update={"sha256": "f" * 64}) if item.artifact_id == changed else item
            for item in bank_inputs
        )
    elif seal_mutation == "extra-bank":
        extra = PricingSnapshot(
            schema_version=1,
            created_at=_TIME,
            code_revision="test",
            pricing_snapshot_id="pricing-extra",
            candidate_prices=pricing.candidate_prices,
        )
        extra_record = store.write_json(
            artifact_id=extra.pricing_snapshot_id,
            artifact_type="pricing-snapshot",
            envelope=extra,
            files={"pricing.json": extra},
        )
        bank_inputs = tuple(
            sorted((*bank_inputs, artifact_input(extra_record)), key=lambda item: item.artifact_id)
        )
    manifest = manifest.model_copy(
        update={
            "inputs": bank_inputs,
            "evaluation_plan_sha256": plan_input.sha256,
            "task_set_sha256": task_input.sha256,
            "evaluation_protocols_sha256": protocol_scope,
            "pricing_snapshot_sha256": pricing_input.sha256,
        }
    )
    bank_manifest = store.write(
        artifact_id=manifest.bank_artifact_id,
        artifact_type="knn-bank",
        envelope=manifest,
        files={"bank.json": manifest.model_dump_json().encode(), "bank.npz": bank_bytes(bank)},
    )
    policy_inputs = tuple(
        sorted(
            (evaluation_input, artifact_input(bank_manifest)),
            key=lambda item: item.artifact_id,
        )
    )
    if seal_mutation and seal_mutation.startswith("omit-policy:"):
        omitted = seal_mutation.partition(":")[2]
        policy_inputs = tuple(item for item in policy_inputs if item.artifact_id != omitted)
    policy = policy.model_copy(
        update={
            "inputs": policy_inputs,
            "evaluation_plan_sha256": plan_input.sha256,
            "task_set_sha256": task_input.sha256,
            "evaluation_protocols_sha256": protocol_scope,
            "pricing_snapshot_sha256": pricing_input.sha256,
        }
    )
    store.write_json(
        artifact_id=policy.policy_id,
        artifact_type="router-policy",
        envelope=policy,
        files={"policy.json": policy},
    )
    return store, policy, cast(RuntimeModelCatalog, _Catalog(snapshots, client)), client


def test_selected_model_must_prove_tool_capability_before_dispatch() -> None:
    """A tool-bearing request never reaches an incapable selected model."""
    runtime, client = _runtime(candidate_tools=False)

    with pytest.raises(RouterModelCapabilityError, match="does not support tool calls"):
        runtime.complete(_request(tool_name="read"), episode_id="tool-episode")

    assert client.complete_calls == 0


def test_selected_model_output_capacity_blocks_only_an_explicit_smaller_limit() -> None:
    """Unknown output capacity dispatches while an explicit smaller limit fails closed."""
    runtime, client = _runtime()
    request = ModelRequest(
        messages=(ModelMessage(role="user", content="route me"),),
        maximum_output_tokens=100,
    )

    runtime.complete(request, episode_id="capacity-episode")

    assert client.complete_calls == 1

    policy, manifest, bank, snapshots, bounded_client = _fixture()
    capabilities = ModelCapabilities(supports_tools=True, maximum_output_tokens=50)
    snapshots = {
        alias: (
            snapshot
            if alias == policy.embedder_alias
            else snapshot.model_copy(update={"capabilities_sha256": capabilities.identity_sha256()})
        )
        for alias, snapshot in snapshots.items()
    }
    policy = policy.model_copy(
        update={
            "candidates": tuple(
                RoutedCandidateSnapshot(alias=item.alias, model=snapshots[item.alias])
                for item in policy.candidates
            ),
        }
    )

    class _BoundedCatalog(_Catalog):
        """Catalog whose candidate aliases declare an explicit small output limit."""

        def snapshot(self, alias: str) -> tuple[ModelSnapshot, ModelCapabilities]:
            """Return the frozen model and explicitly bounded candidate capabilities."""
            if alias == "embedder":
                return super().snapshot(alias)
            return snapshots[alias], capabilities

        def resolve(self, alias: str, *, role: CatalogRoleName | None = None) -> ResolvedModel:
            """Resolve an alias to the shared test client with bounded capabilities."""
            del role
            snapshot, bounded = self.snapshot(alias)
            return ResolvedModel(alias, snapshot, bounded, self.client, self.client)

    bounded_runtime = RouterRuntime(
        policy,
        manifest,
        bank,
        cast(RuntimeModelCatalog, _BoundedCatalog(snapshots, bounded_client)),
        pricing_snapshot_id="pricing-a",
        pricing_snapshot_sha256="a" * 64,
        pricing_candidate_aliases=bank.candidate_aliases,
    )

    with pytest.raises(RouterModelCapabilityError, match="output-token capacity"):
        bounded_runtime.complete(request, episode_id="bounded-capacity-episode")

    assert bounded_client.complete_calls == 0


def test_replayed_tool_history_requires_tool_capability() -> None:
    """A tool result cannot bypass eligibility by omitting current tool definitions."""
    runtime, client = _runtime(candidate_tools=False)
    request = ModelRequest(
        messages=(
            ModelMessage(role="user", content="read it"),
            ModelMessage(
                role="assistant",
                assistant_action=AssistantAction(
                    tool_calls=(ToolCall(call_id="call-a", name="read", arguments={"path": "a"}),)
                ),
            ),
            ModelMessage(role="tool", content="done", tool_call_id="call-a"),
        )
    )

    with pytest.raises(RouterModelCapabilityError, match="does not support tool calls"):
        runtime.complete(request, episode_id="history-episode")

    assert client.complete_calls == 0


def test_capability_fallback_replaces_the_sticky_episode_model() -> None:
    """Prove a capability fallback replaces the episode's sticky model.

    An ordinary turn first selects the cheap model, a tool turn falls back to the eligible model,
    and both a later turn and an exact replay of the first request remain on that replacement.
    A fresh episode then dispatches through complete() with the same capability-fallback
    evidence and exactly one client call.
    """
    policy, manifest, bank, snapshots, client = _fixture()
    capabilities = {
        "cheap": ModelCapabilities(supports_tools=False),
        "baseline": ModelCapabilities(supports_tools=True),
        "embedder": ModelCapabilities(supports_embeddings=True, supports_tools=False),
    }
    snapshots = {
        alias: snapshot.model_copy(
            update={"capabilities_sha256": capabilities[alias].identity_sha256()}
        )
        for alias, snapshot in snapshots.items()
    }
    policy = policy.model_copy(
        update={
            "candidates": tuple(
                RoutedCandidateSnapshot(alias=item.alias, model=snapshots[item.alias])
                for item in policy.candidates
            ),
            "embedder": snapshots[policy.embedder_alias],
        }
    )

    class _MixedCatalog(_Catalog):
        """Expose candidates with distinct tool and embedding capabilities."""

        def snapshot(self, alias: str) -> tuple[ModelSnapshot, ModelCapabilities]:
            """Return the frozen model and capabilities for an alias."""
            return snapshots[alias], capabilities[alias]

        def resolve(self, alias: str, *, role: CatalogRoleName | None = None) -> ResolvedModel:
            """Resolve an alias to the shared test client and frozen metadata.

            Args:
                alias: Frozen candidate alias to resolve.
                role: Optional role ignored by the fixture.

            Returns:
                Resolved model with capability-appropriate embedding support.
            """
            del role
            snapshot, capability = self.snapshot(alias)
            return ResolvedModel(
                alias,
                snapshot,
                capability,
                client,
                client if capability.supports_embeddings else None,
            )

    runtime = RouterRuntime(
        policy,
        manifest,
        bank,
        cast(RuntimeModelCatalog, _MixedCatalog(snapshots, client)),
        pricing_snapshot_id="pricing-a",
        pricing_snapshot_sha256="a" * 64,
        pricing_candidate_aliases=bank.candidate_aliases,
    )

    first = runtime.select(_request(), episode_id="eligible-sticky")
    fallback = runtime.select(_request(tool_name="read"), episode_id="eligible-sticky")
    later = runtime.select(
        ModelRequest(messages=(ModelMessage(role="user", content="ordinary later turn"),)),
        episode_id="eligible-sticky",
    )
    replayed_first = runtime.select(_request(), episode_id="eligible-sticky")

    assert first.selected_alias == "cheap"
    assert fallback.selected_alias == "baseline"
    assert fallback.fallback_reason == "capability_eligibility"
    assert later.selected_alias == "baseline"
    assert replayed_first.selected_alias == "baseline"

    result = runtime.complete(_request(tool_name="read"), episode_id="eligible")

    assert result.decision.selected_alias == "baseline"
    assert result.decision.fallback_reason == "capability_eligibility"
    assert client.complete_calls == 1


class _IdempotentClient(_Client):
    """Completion fake implementing the explicit provider idempotency capability."""

    def __init__(self) -> None:
        """Record each idempotency key sent through the provider capability."""
        super().__init__()
        self.idempotency_keys: list[str] = []

    def complete_idempotent(self, request: ModelRequest, *, idempotency_key: str) -> ModelResponse:
        """Remember the key before serving the standard fixture response."""
        self.idempotency_keys.append(idempotency_key)
        return self.complete(request)


def test_complete_reinstalls_one_canonical_prior_decision_after_restart() -> None:
    """A verified durable decision can be consumed after the in-memory cache is lost."""
    first, _client = _runtime()
    request = _request(tool_name="read")
    decision = first.select(request, episode_id="episode-a")
    restarted, restarted_client = _runtime()

    routed = restarted.complete(request, episode_id="episode-a", decision=decision)

    assert routed.decision == decision
    assert restarted_client.embed_calls == 0
    assert restarted_client.requests == [request]


def test_provider_idempotency_key_uses_only_the_explicit_capability() -> None:
    """Capable clients receive the key while ordinary model clients keep their existing seam."""
    policy, manifest, bank, snapshots, _client = _fixture()
    capable = _IdempotentClient()
    runtime = RouterRuntime(
        policy,
        manifest,
        bank,
        cast(RuntimeModelCatalog, _Catalog(snapshots, capable)),
        pricing_snapshot_id="pricing-a",
        pricing_snapshot_sha256=_DIGEST,
        pricing_candidate_aliases=bank.candidate_aliases,
    )
    request = _request()
    decision = runtime.select(request, episode_id="episode-a")

    runtime.complete(
        request,
        episode_id="episode-a",
        decision=decision,
        provider_idempotency_key="caller-key-1",
    )

    assert capable.idempotency_keys == ["caller-key-1"]
    with pytest.raises(ValueError, match="visible ASCII"):
        runtime.complete(
            request,
            episode_id="episode-a",
            decision=decision,
            provider_idempotency_key="bad key",
        )
