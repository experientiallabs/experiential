"""Deterministic fit-only evidence bank for the conservative offline kNN router."""

from __future__ import annotations

import hashlib
import io
import math
import zipfile
from dataclasses import dataclass

import numpy as np
from pydantic import Field, field_validator, model_validator

from exp.common.core.artifacts import (
    ArtifactEnvelope,
    ArtifactId,
    ContractModel,
    Sha256,
    envelope_matches_manifest,
    validate_artifact_file_path,
)
from exp.common.models import ModelAlias, ModelSnapshot
from exp.common.project import ArtifactCorruptionError, ArtifactStore


class CandidateEvidenceCount(ContractModel):
    """Exact fit-task denominators retained for one candidate bank column.

    Attributes:
        candidate_alias: Model alias whose results are summarized.
        scored_task_count: Number of tasks with a recorded score. At least 0.
        costed_task_count: Number of tasks with a recorded cost. At least 0.
    """

    candidate_alias: ModelAlias
    scored_task_count: int = Field(ge=0)
    costed_task_count: int = Field(ge=0)


class KnnBankManifest(ArtifactEnvelope):
    """Immutable identity, geometry, and evidence denominators for one bank sidecar.

    Attributes:
        bank_artifact_id: Identifier of the immutable routing evidence bank.
        fit_evaluation_id: Evaluation supplying the frozen fit evidence.
        evaluation_plan_id: Identifier of the plan that generated the evidence.
        evaluation_plan_sha256: Digest of the pinned evaluation plan.
        task_set_id: Identifier of the saved task collection.
        task_set_sha256: Digest binding the task collection to its contents.
        task_ids: Task identifiers in evidence order.
        candidate_aliases: Candidate model aliases in evidence order.
        evaluation_protocols_sha256: Digest of the protocols used to produce the evidence.
        embedder_alias: Catalog alias of the routing embedder.
        embedder: Frozen model identity used to generate vectors.
        feature_extractor_id: Feature extraction rule used for routing.
        feature_schema_sha256: Digest of the feature representation.
        pricing_snapshot_id: Identifier of the pinned pricing snapshot.
        pricing_snapshot_sha256: Digest of the exact rates used to compute costs.
        bank_path: Relative path to the routing evidence bank. Defaults to 'bank.npz'.
        bank_sha256: Digest of the serialized bank.
        embedding_dimension: Number of coordinates in each feature vector. Above 0.
        novelty_floor: Minimum similarity required to reuse neighborhood evidence. At least -1, at
            most 1.
        evidence_counts: Counts of observations supporting each candidate.
    """

    bank_artifact_id: ArtifactId
    fit_evaluation_id: ArtifactId
    evaluation_plan_id: ArtifactId
    evaluation_plan_sha256: Sha256
    task_set_id: ArtifactId
    task_set_sha256: Sha256
    task_ids: tuple[ArtifactId, ...]
    candidate_aliases: tuple[ModelAlias, ...]
    evaluation_protocols_sha256: Sha256
    embedder_alias: ModelAlias
    embedder: ModelSnapshot
    feature_extractor_id: ArtifactId
    feature_schema_sha256: Sha256
    pricing_snapshot_id: ArtifactId
    pricing_snapshot_sha256: Sha256
    bank_path: str = "bank.npz"
    bank_sha256: Sha256
    embedding_dimension: int = Field(gt=0)
    novelty_floor: float = Field(ge=-1, le=1)
    evidence_counts: tuple[CandidateEvidenceCount, ...]

    @field_validator("bank_path")
    @classmethod
    def _require_safe_bank_path(cls, value: str) -> str:
        """Require a relative bank path within the saved artifact."""
        return validate_artifact_file_path(value).as_posix()

    @model_validator(mode="after")
    def _require_aligned_bank_scope(self) -> KnnBankManifest:
        """Check task, candidate and observation alignment against the manifest."""
        if not self.task_ids or len(set(self.task_ids)) != len(self.task_ids):
            raise ValueError("kNN bank task IDs must be non-empty and unique")
        if not self.candidate_aliases or len(set(self.candidate_aliases)) != len(
            self.candidate_aliases
        ):
            raise ValueError("kNN bank candidate aliases must be non-empty and unique")
        count_aliases = tuple(item.candidate_alias for item in self.evidence_counts)
        if count_aliases != self.candidate_aliases:
            raise ValueError("kNN bank evidence counts must align with candidate columns")
        return self


@dataclass(frozen=True)
class KnnEvidenceBank:
    """Aligned normalized embeddings plus sparse score and candidate-cost cells.

    Attributes:
        task_ids: Task identifiers in evidence order.
        candidate_aliases: Candidate model aliases in evidence order.
        embeddings: Task feature vectors aligned with the task IDs.
        scores: Observed quality by task and candidate.
        candidate_costs: Observed cost by task and candidate.
        score_counts: Number of quality observations for each entry.
        cost_counts: Number of priced observations for each entry.
        workload_weights: Relative contribution of each task to the workload.
        novelty_floor: Minimum similarity required to reuse neighborhood evidence.
    """

    task_ids: tuple[str, ...]
    candidate_aliases: tuple[str, ...]
    embeddings: np.ndarray
    scores: np.ndarray
    candidate_costs: np.ndarray
    score_counts: np.ndarray
    cost_counts: np.ndarray
    workload_weights: np.ndarray
    novelty_floor: float

    def __post_init__(self) -> None:
        """Own immutable copies so caller-held arrays cannot alter bank decisions."""
        for name, dtype in (
            ("embeddings", np.float32),
            ("scores", np.float32),
            ("candidate_costs", np.float64),
            ("score_counts", np.int32),
            ("cost_counts", np.int32),
            ("workload_weights", np.float64),
        ):
            values = np.array(getattr(self, name), dtype=dtype, copy=True)
            values.setflags(write=False)
            object.__setattr__(self, name, values)
        self.validate()

    def validate(self) -> None:
        """Reject shape, range, normalization, or finite-value corruption.

        Raises:
            ValueError: One array cannot represent the declared task and candidate axes.
        """
        task_count = len(self.task_ids)
        candidate_count = len(self.candidate_aliases)
        shape = (task_count, candidate_count)
        if not task_count or not candidate_count:
            raise ValueError("a kNN bank needs fit tasks and candidate columns")
        if self.embeddings.ndim != 2 or self.embeddings.shape[0] != task_count:
            raise ValueError("kNN bank embedding rows do not match task IDs")
        for name, values in (
            ("scores", self.scores),
            ("candidate_costs", self.candidate_costs),
            ("score_counts", self.score_counts),
            ("cost_counts", self.cost_counts),
        ):
            if values.shape != shape:
                raise ValueError(f"kNN bank {name} shape does not match task and candidate axes")
        if self.workload_weights.shape != (task_count,):
            raise ValueError("kNN bank workload weights do not match task IDs")
        if not np.all(np.isfinite(self.embeddings)):
            raise ValueError("kNN bank embeddings must be finite")
        norms = np.linalg.norm(self.embeddings.astype(np.float64), axis=1)
        if not np.allclose(norms, 1.0, rtol=1e-6, atol=1e-6):
            raise ValueError("kNN bank embeddings must be unit normalized")
        finite_scores = self.scores[~np.isnan(self.scores)]
        if np.any((finite_scores < 0) | (finite_scores > 1)):
            raise ValueError("kNN bank scores must remain within zero and one")
        finite_costs = self.candidate_costs[~np.isnan(self.candidate_costs)]
        if np.any(~np.isfinite(finite_costs)) or np.any(finite_costs < 0):
            raise ValueError("kNN bank candidate costs must be finite and nonnegative")
        if np.any(self.score_counts < 0) or np.any(self.cost_counts < 0):
            raise ValueError("kNN bank observation counts must be nonnegative")
        if np.any(~np.isfinite(self.workload_weights)) or np.any(self.workload_weights <= 0):
            raise ValueError("kNN bank workload weights must be finite and positive")
        if not math.isfinite(self.novelty_floor) or not -1 <= self.novelty_floor <= 1:
            raise ValueError("kNN bank novelty floor must be a finite cosine similarity")

    def complete_weighted_cost(self, candidate_alias: str) -> float | None:
        """Return a candidate's weighted mean cost only with complete fit-task coverage.

        Args:
            candidate_alias: Candidate column to inspect.

        Returns:
            Weighted candidate-only episode cost, or ``None`` when any fit task lacks cost.
        """
        column = self.candidate_aliases.index(candidate_alias)
        values = self.candidate_costs[:, column]
        if np.any(np.isnan(values)):
            return None
        return float(np.average(values, weights=self.workload_weights))


def bank_bytes(bank: KnnEvidenceBank) -> bytes:
    """Serialize numeric bank arrays into a byte-stable NPZ payload.

    Args:
        bank: Validated in-memory evidence bank.

    Returns:
        Uncompressed ZIP bytes with fixed metadata and deterministic NPY entries.
    """
    bank.validate()
    arrays = (
        ("embeddings.npy", bank.embeddings.astype(np.float32)),
        ("scores.npy", bank.scores.astype(np.float32)),
        ("candidate_costs.npy", bank.candidate_costs.astype(np.float64)),
        ("score_counts.npy", bank.score_counts.astype(np.int32)),
        ("cost_counts.npy", bank.cost_counts.astype(np.int32)),
        ("workload_weights.npy", bank.workload_weights.astype(np.float64)),
    )
    destination = io.BytesIO()
    with zipfile.ZipFile(destination, mode="w", compression=zipfile.ZIP_STORED) as archive:
        for filename, values in arrays:
            payload = io.BytesIO()
            np.save(payload, values, allow_pickle=False)
            info = zipfile.ZipInfo(filename=filename, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_STORED
            info.external_attr = 0o600 << 16
            archive.writestr(info, payload.getvalue())
    return destination.getvalue()


def load_knn_bank(
    store: ArtifactStore,
    bank_artifact_id: ArtifactId,
    *,
    expected_sha256: Sha256 | None = None,
) -> tuple[KnnBankManifest, KnnEvidenceBank]:
    """Load and verify a persisted bank, including the policy's optional digest pin.

    Args:
        store: Project-local immutable artifact store.
        bank_artifact_id: Completed kNN bank artifact.
        expected_sha256: Optional exact raw NPZ digest stored in a policy.

    Returns:
        Parsed bank manifest and validated numeric evidence arrays.

    Raises:
        ArtifactCorruptionError: Artifact type, digest, arrays, or shapes were mutated.
    """
    stored = store.read(bank_artifact_id)
    if stored.manifest.artifact_type != "knn-bank":
        raise ArtifactCorruptionError(f"artifact {bank_artifact_id} is not a kNN bank")
    try:
        manifest = KnnBankManifest.model_validate_json(
            store.read_bytes(bank_artifact_id, "bank.json")
        )
        if manifest.bank_artifact_id != bank_artifact_id:
            raise ValueError("kNN bank record does not match its artifact identity")
        if not envelope_matches_manifest(manifest, stored.manifest):
            raise ValueError("kNN bank data envelope differs from its artifact manifest")
        payload = store.read_bytes(bank_artifact_id, manifest.bank_path)
        digest = hashlib.sha256(payload).hexdigest()
        if digest != manifest.bank_sha256 or (
            expected_sha256 is not None and digest != expected_sha256
        ):
            raise ValueError("kNN bank bytes do not match their policy and manifest digests")
        with np.load(io.BytesIO(payload), allow_pickle=False) as arrays:
            bank = KnnEvidenceBank(
                task_ids=manifest.task_ids,
                candidate_aliases=manifest.candidate_aliases,
                embeddings=arrays["embeddings"].copy(),
                scores=arrays["scores"].copy(),
                candidate_costs=arrays["candidate_costs"].copy(),
                score_counts=arrays["score_counts"].copy(),
                cost_counts=arrays["cost_counts"].copy(),
                workload_weights=arrays["workload_weights"].copy(),
                novelty_floor=manifest.novelty_floor,
            )
        bank.validate()
    except (KeyError, ValueError) as exc:
        raise ArtifactCorruptionError(f"artifact {bank_artifact_id} has an invalid bank") from exc
    if bank.embeddings.shape[1] != manifest.embedding_dimension:
        raise ArtifactCorruptionError("kNN bank embedding dimension differs from its manifest")
    return manifest, bank
