"""Reuse verified source evidence and compact construction results within one build."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path

from exp.build.analyze.artifacts import load_analysis
from exp.build.analyze.contracts import Analysis
from exp.build.base.checkpoints import load_checkpoint
from exp.build.base.contracts import BuildStage
from exp.build.ground.construction import Candidate
from exp.build.ground.contracts import GroundBinding
from exp.common.core.artifacts import ArtifactInput
from exp.common.project import ProjectStore


@dataclass
class _Session:
    """Hold at most one source snapshot and one compact candidate set.

    Attributes:
        source: Resolved root, project ID and exact Analyze checkpoint.
        analysis: Verified reader. Expanded member histories stay local to each family.
        binding: Selection, deployment pins, seed and review settings used for construction.
        candidates: Base worlds before compiler receipts or replay decisions are attached.
    """

    source: tuple[Path, str, ArtifactInput] | None = None
    analysis: Analysis | None = None
    binding: GroundBinding | None = None
    candidates: tuple[Candidate, ...] | None = None


_SESSION: ContextVar[_Session | None] = ContextVar("grounding_session", default=None)


@contextmanager
def grounding_session() -> Iterator[None]:
    """Release all invocation-local evidence on success, refusal or failure."""
    token = _SESSION.set(_Session())
    try:
        yield
    finally:
        _SESSION.reset(token)


def analysis_for(store: ProjectStore, reference: ArtifactInput) -> Analysis:
    """Revalidate the persisted chain before reusing the exact in-memory snapshot."""
    session = _SESSION.get()
    if session is None:
        return load_analysis(store, reference)
    source = (store.paths.root.resolve(), store.paths.project_id, reference)
    if session.source == source and session.analysis is not None:
        load_checkpoint(store.artifacts, reference, stage=BuildStage.ANALYZE)
        return session.analysis
    analysis = load_analysis(store, reference)
    session.source = source
    session.analysis = analysis
    session.binding = None
    session.candidates = None
    return analysis


def cached_candidates(analysis: Analysis, binding: GroundBinding) -> tuple[Candidate, ...] | None:
    """Reuse only deterministic results derived from this reader and these settings."""
    session = _SESSION.get()
    if session and session.analysis is analysis and session.binding == binding:
        return session.candidates
    return None


def remember_candidates(
    analysis: Analysis, binding: GroundBinding, candidates: tuple[Candidate, ...]
) -> None:
    """Keep private construction work separate from mutable spend and receipt checks."""
    session = _SESSION.get()
    if session and session.analysis is analysis:
        session.binding = binding
        session.candidates = candidates
