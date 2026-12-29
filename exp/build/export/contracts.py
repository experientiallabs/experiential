"""Typed inputs, previews and immutable Harbor task inventories."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Protocol, Self

from pydantic import Field, model_validator

from exp.build.base.contracts import BuildStage, StagePlan
from exp.build.sample.contracts import SuiteRef, TaskRef
from exp.common.core.artifacts import (
    ArtifactEnvelope,
    ArtifactId,
    ArtifactInput,
    ContractModel,
    Sha256,
    sha256_json,
    stable_id,
)


class ExportInput(ContractModel):
    """Select a private Linux Harbor export without changing the tasks.

    Attributes:
        task_refs: Exact selected tasks, or all active entries when omitted.
        target: Harbor task directories using Linux and its shell verifier.
        asset_policy: Only trusted owners may receive the grading and simulation assets.
        verification: Local packaging checks do not invoke models or launch containers.
    """

    task_refs: tuple[TaskRef, ...] | None = Field(default=None, min_length=1)
    target: Literal["harbor"] = "harbor"
    asset_policy: Literal["private"] = "private"
    verification: Literal["packaged"] = "packaged"

    @model_validator(mode="after")
    def _unique(self) -> Self:
        """Require at most one selected revision of each task."""
        if self.task_refs is not None and len({t.task_id for t in self.task_refs}) != len(
            self.task_refs
        ):
            raise ValueError("Remove duplicate task IDs. Select one revision of each task.")
        return self

    def select(self, active: tuple[TaskRef, ...]) -> tuple[TaskRef, ...]:
        """Select exact active revisions in suite order and refuse silent omissions."""
        if not active or len({t.task_id for t in active}) != len(active):
            raise ValueError("Invalid sample entries. Supply a nonempty suite with unique IDs.")
        if self.task_refs is None:
            return active
        requested = set(self.task_refs)
        if not requested.issubset(active):
            raise ValueError("Unavailable task revision. Select exact active sample references.")
        return tuple(t for t in active if t in requested)


class DatasetRef(ContractModel):
    """Identity of a selection and its immutable contents.

    Attributes:
        dataset_id: Stable logical identity of the ordered selection.
        revision: Digest of the complete package manifest.
    """

    dataset_id: ArtifactId
    revision: Sha256


type PackagePath = Literal[
    "environment/Dockerfile",
    "instruction.md",
    "task.toml",
    "tests/driver.py",
    "tests/task.json",
    "tests/test.sh",
]


class FileEntry(ContractModel):
    """One generated file inside a private task directory.

    Attributes:
        path: Relative path from the closed set of generated paths.
        size_bytes: Exact nonempty file size.
        sha256: Digest of file bytes.
        mode: Owner-only permissions, including execution for the verifier.
    """

    path: PackagePath
    size_bytes: int = Field(gt=0)
    sha256: Sha256
    mode: Literal[0o600, 0o700]


class HarborTaskPackage(ContractModel):
    """An independently addressable task with exact execution dependencies.

    Attributes:
        task_ref: Exact active task.
        slug: Single generated directory component under the task root.
        environment_id: Logical simulator identity.
        environment_revision: Immutable simulator revision.
        actor_sha256: Digest of the actor-visible definition.
        episode_sha256: Digest of the interaction and termination limits.
        grading_sha256: Digest of the private rubric and grading instructions.
        package_digest: Ordered file inventory digest, including modes.
        files: Complete task-relative inventory, sorted by path.
    """

    task_ref: TaskRef
    slug: ArtifactId
    environment_id: ArtifactId
    environment_revision: Sha256
    actor_sha256: Sha256
    episode_sha256: Sha256
    grading_sha256: Sha256
    package_digest: Sha256
    files: tuple[FileEntry, ...] = Field(min_length=1)


class HarborManifest(ContractModel):
    """A deterministic inventory without private conversation content.

    Attributes:
        schema_version: Closed manifest schema.
        suite_ref: Exact ordered source suite.
        packages: One private package for each selected task.
        target: Harbor task schema and supported verifier environment.
        asset_policy: Restrict both files and archive to the trusted operator.
        requirements: Execution dependencies to supply at trial time.
    """

    schema_version: Literal[1] = 1
    suite_ref: SuiteRef
    packages: tuple[HarborTaskPackage, ...] = Field(min_length=1)
    target: Literal["harbor-1.4-linux-shared"] = "harbor-1.4-linux-shared"
    asset_policy: Literal["private"] = "private"
    requirements: tuple[str, ...] = (
        "Linux Docker environment with Python 3.11",
        "Experiential gateway credentials and access to the frozen simulator",
        "Actor submission or an authorized actor model for an interactive trial",
    )

    @property
    def dataset_ref(self) -> DatasetRef:
        """Bind logical task membership and exact packaged bytes separately."""
        return DatasetRef(
            dataset_id=stable_id(
                "dataset", [self.suite_ref.suite_id, [t.task_ref.task_id for t in self.packages]]
            ),
            revision=sha256_json(self),
        )

    @property
    def task_refs(self) -> tuple[TaskRef, ...]:
        """Return tasks in their immutable execution order."""
        return tuple(package.task_ref for package in self.packages)


class ExportReport(ContractModel):
    """Local validation results for an immutable package selection.

    Attributes:
        tasks: Number of selected task directories.
        files: Number of generated files, including the collection manifest.
        bytes_total: Exact unpacked payload size, including the collection manifest.
        verification: Structural checks performed without a live attempt.
        spent_usd: No inference or verification infrastructure was charged.
    """

    tasks: int = Field(gt=0)
    files: int = Field(gt=0)
    bytes_total: int = Field(gt=0)
    verification: Literal["packaged"] = "packaged"
    spent_usd: Literal[0] = 0


class HarborDataset(ArtifactEnvelope):
    """Completed export with enough information to verify regenerated task bytes.

    Attributes:
        schema_version: Closed artifact schema.
        settings: Exact target and task selection.
        manifest: Public inventory of private packages.
        report: Package coverage and verification receipt.
    """

    schema_version: Literal[1] = 1
    settings: ExportInput
    manifest: HarborManifest
    report: ExportReport


class ExportPreview(ContractModel):
    """Read-only plan bound to exact tasks and their rendered bytes.

    Attributes:
        upstream: Input sample checkpoint.
        output_id: Planned domain artifact identity.
        dataset_ref: Revision of the expected manifest.
        task_refs: Exact ordered package selection.
        estimated_bytes: Unpacked payload size in bytes.
        checkpoint: Available completed checkpoint for verified reuse.
    """

    upstream: ArtifactInput
    output_id: ArtifactId
    dataset_ref: DatasetRef
    task_refs: tuple[TaskRef, ...] = Field(min_length=1)
    estimated_bytes: int = Field(gt=0)
    checkpoint: ArtifactInput | None


class ExportPlan(StagePlan):
    """Executable stage plan with the exact selected suite and local preview.

    Attributes:
        stage: Always export.
        preview: Pinned dataset and destination-independent estimate.
    """

    stage: Literal[BuildStage.EXPORT] = BuildStage.EXPORT
    preview: ExportPreview

    @property
    def planned_output_id(self) -> str:
        """Require execution to publish the reviewed package."""
        return self.preview.output_id


class Export(Protocol):
    """Read a verified private dataset with no model or container execution."""

    @property
    def checkpoint(self) -> ArtifactInput:
        """Return the export's completion marker."""
        ...

    @property
    def dataset_ref(self) -> DatasetRef:
        """Return the exact selection and manifest revision."""
        ...

    @property
    def task_refs(self) -> tuple[TaskRef, ...]:
        """Return the selected tasks in suite order."""
        ...

    @property
    def manifest(self) -> HarborManifest:
        """Return the checked file and task inventory."""
        ...

    @property
    def report(self) -> ExportReport:
        """Return the export coverage and byte totals."""
        ...

    @property
    def verification(self) -> Literal["packaged"]:
        """Return the verified level of the exported dataset."""
        ...

    def package(self, task_ref: TaskRef) -> HarborTaskPackage:
        """Resolve an exact member or raise ValueError for an unknown revision."""
        ...

    def materialize(
        self, destination: Path, *, task_refs: tuple[TaskRef, ...] | None = None
    ) -> Path:
        """Write a private directory, refusing conflicting existing contents."""
        ...

    def write_archive(
        self, destination: Path, *, task_refs: tuple[TaskRef, ...] | None = None
    ) -> Path:
        """Write an owner-only deterministic ZIP with one root folder per task."""
        ...
