"""Plan, publish and read a deterministic selection of private Harbor packages."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import ClassVar

from exp.build.base.contracts import BuildStage, StagePlan
from exp.build.base.publication import completed_result, load_result, output_id, publish_result
from exp.build.export.contracts import Export, ExportInput, ExportPlan, ExportPreview, HarborDataset
from exp.build.export.packages import HarborPackages
from exp.build.sample.service import load_suite
from exp.common.core.artifacts import ArtifactInput
from exp.common.project import ProjectStore
from exp.common.release_revision import installed_execution_revision


class _Reader(HarborPackages):
    """A materializable package selection verified against an exact export receipt."""

    def __init__(self, store: ProjectStore, reference: ArtifactInput, saved: HarborDataset) -> None:
        """Bind and verify every file digest before allowing access to exported bytes."""
        super().__init__(load_suite(store, saved.inputs[0]), saved.settings)
        if saved.manifest != self.manifest or saved.report != self.report:
            raise ValueError("Harbor files changed. Restore the original suite and runtime.")
        self.checkpoint = reference


def load_export(store: ProjectStore, reference: ArtifactInput) -> Export:
    """Resolve a verified export and all files without running an actor or a verifier.

    Args:
        store: Authorized project containing the sample and export checkpoints.
        reference: Exact export checkpoint from execution or restoration.

    Returns:
        A private package reader independent of the original store after loading.

    Raises:
        ValueError: Checkpoint, sample or generated file bytes disagree with the saved manifest.
    """
    saved = load_result(store, reference, BuildStage.EXPORT, HarborDataset)
    return _Reader(store, reference, saved)


def _prepare(
    store: ProjectStore, upstream: ArtifactInput, inputs: ExportInput
) -> tuple[ExportPreview, HarborPackages]:
    """Verify any reusable result or render an exact destination-independent inventory."""
    stage = BuildStage.EXPORT
    key = output_id(stage, upstream, inputs)
    checkpoint = completed_result(store, stage, upstream, key)
    if checkpoint:
        saved = load_result(store, checkpoint, stage, HarborDataset)
        if saved.settings != inputs:
            raise ValueError("Export settings conflict. Restore the verified export.")
        packages = _Reader(store, checkpoint, saved)
    else:
        packages = HarborPackages(load_suite(store, upstream), inputs)
    return ExportPreview(
        upstream=upstream,
        output_id=key,
        dataset_ref=packages.dataset_ref,
        task_refs=packages.task_refs,
        estimated_bytes=packages.report.bytes_total,
        checkpoint=checkpoint,
    ), packages


def plan_export(store: ProjectStore, upstream: ArtifactInput, inputs: ExportInput) -> ExportPreview:
    """Preview exact task selection, unpacked sizes and verification without writes."""
    return _prepare(store, upstream, inputs)[0]


def execute_export(
    store: ProjectStore,
    upstream: ArtifactInput,
    inputs: ExportInput,
    preview: ExportPreview,
) -> ArtifactInput:
    """Publish a private package inventory only if the reviewed file digests still match.

    Args:
        store: Project holding the exact sample input.
        upstream: Completed sample checkpoint.
        inputs: Supported target and exact task selection.
        preview: Read-only inventory returned by plan_export.

    Returns:
        Verified completion marker for use with load_export.

    Raises:
        ValueError: The selected suite, runtime bytes or configuration changed.
    """
    current, packages = _prepare(store, upstream, inputs)
    if current != preview:
        raise ValueError("Export preview changed. Preview this selection again.")
    if current.checkpoint:
        return current.checkpoint
    dataset = HarborDataset(
        inputs=(upstream,),
        created_at=datetime.now(UTC),
        code_revision=installed_execution_revision(),
        settings=inputs,
        manifest=packages.manifest,
        report=packages.report,
    )
    return publish_result(store, BuildStage.EXPORT, upstream, current.output_id, dataset)


@dataclass(frozen=True)
class ExportStage:
    """Bind an export policy to one step in the shared build pipeline.

    Attributes:
        export_input: Exact requested selection or all active tasks by default.
    """

    name: ClassVar[BuildStage] = BuildStage.EXPORT
    purpose: ClassVar[str] = "Export private Harbor task packages"
    export_input: ExportInput | None = None

    def plan(
        self,
        store: ProjectStore,
        *,
        input_checkpoint: ArtifactInput | None = None,
        predecessor_scheduled: bool = False,
    ) -> StagePlan:
        """Require an exact sample for standalone use and accept scheduled predecessors."""
        if input_checkpoint is None:
            return StagePlan(
                stage=self.name,
                purpose=self.purpose,
                prerequisite=BuildStage.SAMPLE,
                input_pending=predecessor_scheduled,
                estimated_cost_usd=0,
                blockers=()
                if predecessor_scheduled
                else ("export requires --input SAMPLE_CHECKPOINT. Run exp build sample first.",),
            )
        return ExportPlan(
            purpose=self.purpose,
            prerequisite=BuildStage.SAMPLE,
            input_checkpoint=input_checkpoint,
            preview=plan_export(store, input_checkpoint, self.export_input or ExportInput()),
            estimated_cost_usd=0,
        )

    def execute(self, store: ProjectStore, plan: StagePlan) -> ArtifactInput:
        """Resolve exactly the previously planned sample and export options."""
        if not isinstance(plan, ExportPlan) or plan.input_checkpoint is None:
            raise ValueError("Export requires a saved sample. Use --input SAMPLE_CHECKPOINT.")
        return execute_export(
            store, plan.input_checkpoint, self.export_input or ExportInput(), plan.preview
        )
