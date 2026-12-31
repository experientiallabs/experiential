"""Declare exp build analyze without importing model clients or analysis algorithms."""

from pathlib import Path

import typer

from exp.cli.build.options import DRY_RUN, PROJECT, VERBOSE
from exp.cli.shared.options import ROOT_OPTION

_CHECKPOINT = typer.Option(
    None,
    "--input",
    metavar="PREPARE_CHECKPOINT",
    help="Exact prepare checkpoint ID, optionally followed by @SHA256.",
)
_CONFIG = typer.Option(
    None, "--config", help="TOML sections for tools, families, state, errors and gateway."
)
_REUSE = typer.Option(
    None,
    "--reuse-features",
    metavar="ANALYZE_CHECKPOINT",
    help="Regroup saved embeddings and scores offline. Reuse the original Prepare input.",
)
_TOOL_METHOD = typer.Option(
    None,
    "--tool-clustering",
    help="Choose dbscan (default) or complete_link.",
    rich_help_panel="Clustering",
)
_FAMILY_METHOD = typer.Option(
    None,
    "--family-clustering",
    help="Choose complete_link (default) or dbscan.",
    rich_help_panel="Clustering",
)
_DECISION_MODEL = typer.Option(
    None,
    "--decision-model",
    help="Pin the shared SystemOne alias. Only clef is supported for new decisions.",
)
_STATE_VOCABULARY = typer.Option(
    None,
    "--state-vocabulary",
    help="Use state questions from this TOML file. Defaults to example_state_questions.toml.",
    rich_help_panel="State features",
)
_ERROR_VOCABULARY = typer.Option(
    None,
    "--error-vocabulary",
    help="Use actor questions from this TOML file. Defaults to example_error_questions.toml.",
    rich_help_panel="Actor errors",
)
_STATE = typer.Option(
    None,
    "--state/--no-state",
    help="Score environment state with clef by default. Disable for tool-only families.",
)
_STATE_DEPTH = typer.Option(
    None,
    "--state-depth",
    min=1,
    max=3,
    help="Collect broad state (1), specific components (2), or also mechanics (3, default).",
    rich_help_panel="State features",
)
_STATE_ROUTE = typer.Option(
    None,
    "--state-route-threshold",
    min=0,
    max=1,
    help="Parent score needed to ask a follow-up (default 0.5).",
    rich_help_panel="State features",
)
_STATE_THRESHOLD = typer.Option(
    None,
    "--state-threshold",
    help="Switch to binary state tags with this inclusive positive cutoff.",
    rich_help_panel="State features",
)
_STATE_BAND = typer.Option(
    None,
    "--state-ambiguity",
    metavar="LOW HIGH",
    help="Treat scores in this inclusive band as unknown (default 0.25 to 0.75).",
    rich_help_panel="State features",
)
_STATE_WEIGHT = typer.Option(
    None,
    "--state-weight",
    metavar="WEIGHT",
    help="Choose a weight from 0 to 1 or pooled (default).",
    rich_help_panel="State features",
)
_STRICT_STATE = typer.Option(
    None,
    "--strict-state",
    help="Require identical nonempty binary tags.",
    rich_help_panel="State features",
)
_CONTRADICTIONS = typer.Option(
    None,
    "--max-contradictions",
    metavar="N",
    min=0,
    help="Limit opposite signs per pair with --state-ambiguity. Zero forbids conflicts.",
    rich_help_panel="State features",
)
_EMBEDDING_MODEL = typer.Option(
    None,
    "--embedding-model",
    help="Gateway embedding alias for tool definitions.",
    rich_help_panel="Clustering",
)
_ERRORS = typer.Option(
    None,
    "--errors",
    metavar="local|decision|off",
    help="Review requests with clef (default), keep only local checks (local), "
    "or skip all checks (off).",
    rich_help_panel="Actor errors",
)
_ERROR_AMBIGUITY = typer.Option(
    None,
    "--error-ambiguity",
    metavar="LOW HIGH",
    help="Inclusive unknown band for request verdicts (default 0.2 to 0.8).",
    rich_help_panel="Actor errors",
)
_TOOL_SIMILARITY = typer.Option(
    None,
    "--tool-similarity",
    help="Minimum cosine similarity for tool neighbors.",
    min=0,
    max=1,
    rich_help_panel="Clustering",
)
_TOOL_MIN_NEIGHBORS = typer.Option(
    None,
    "--tool-min-neighbors",
    min=2,
    help="Minimum tool definitions per DBSCAN neighborhood (default 2, counting the tool itself).",
    rich_help_panel="Clustering",
)
_FAMILY_SIMILARITY = typer.Option(
    None,
    "--family-similarity",
    help="Jaccard similarity threshold for family clustering.",
    rich_help_panel="Clustering",
    min=0,
    max=1,
)
_FAMILY_MIN_NEIGHBORS = typer.Option(
    None,
    "--family-min-neighbors",
    min=2,
    help="Minimum requests per DBSCAN neighborhood (default 2, counting the request itself).",
    rich_help_panel="Clustering",
)
_MIN_FAMILY_SIZE = typer.Option(
    None,
    "--min-family-size",
    help="Minimum independent leakage groups per family (default 6).",
    rich_help_panel="Clustering",
    min=1,
)
_MAX_USD = typer.Option(
    None, "--max-usd", help="Hard cumulative spend limit, including resumed work.", min=0
)
_BUNDLE_OUT = typer.Option(None, "--bundle-out", help="Write a new private bundle of both stages.")
_RESTORE = typer.Option(None, "--restore", help="Verify and restore a private analysis bundle.")
_YES = typer.Option(
    False, "--yes", help="Authorize the displayed estimate including budget warnings."
)


def analyze(
    project: str = PROJECT,
    root: Path = ROOT_OPTION,
    dry_run: bool = DRY_RUN,
    checkpoint: str | None = _CHECKPOINT,
    reuse_features: str | None = _REUSE,
    config: Path | None = _CONFIG,
    embedding_model: str | None = _EMBEDDING_MODEL,
    tool_clustering: str | None = _TOOL_METHOD,
    family_clustering: str | None = _FAMILY_METHOD,
    decision_model: str | None = _DECISION_MODEL,
    state_enabled: bool | None = _STATE,
    state_vocabulary: Path | None = _STATE_VOCABULARY,
    error_vocabulary: Path | None = _ERROR_VOCABULARY,
    state_depth: int | None = _STATE_DEPTH,
    state_route_threshold: float | None = _STATE_ROUTE,
    state_threshold: float | None = _STATE_THRESHOLD,
    state_ambiguity: tuple[float, float] | None = _STATE_BAND,
    state_weight: str | None = _STATE_WEIGHT,
    strict_state: bool | None = _STRICT_STATE,
    max_state_contradictions: int | None = _CONTRADICTIONS,
    errors: str | None = _ERRORS,
    error_ambiguity: tuple[float, float] | None = _ERROR_AMBIGUITY,
    tool_similarity: float | None = _TOOL_SIMILARITY,
    tool_min_neighbors: int | None = _TOOL_MIN_NEIGHBORS,
    family_similarity: float | None = _FAMILY_SIMILARITY,
    family_min_neighbors: int | None = _FAMILY_MIN_NEIGHBORS,
    min_family_size: int | None = _MIN_FAMILY_SIZE,
    max_usd: float | None = _MAX_USD,
    bundle_out: Path | None = _BUNDLE_OUT,
    restore: Path | None = _RESTORE,
    yes: bool = _YES,
    verbose: bool = VERBOSE,
) -> None:
    """Group requests by tools and optional state tags, then check actor decisions."""
    from exp.cli.build.analysis import dispatch_analysis

    dispatch_analysis(
        project,
        root=root,
        checkpoint=checkpoint,
        reuse_features=reuse_features,
        config=config,
        overrides={
            "embedding_model": embedding_model,
            "errors": errors,
            "state_vocabulary": str(state_vocabulary) if state_vocabulary else None,
            "error_vocabulary": str(error_vocabulary) if error_vocabulary else None,
            "decision_model": decision_model,
            "error_ambiguity": list(error_ambiguity) if error_ambiguity else None,
            "tool_similarity": tool_similarity,
            "tool_clustering": tool_clustering,
            "min_neighbors": tool_min_neighbors,
            "family_similarity": family_similarity,
            "family_clustering": family_clustering,
            "family_min_neighbors": family_min_neighbors,
            "min_family_size": min_family_size,
            "max_usd": max_usd,
            "state_enabled": state_enabled,
            "state_depth": state_depth,
            "state_route_threshold": state_route_threshold,
            "state_threshold": state_threshold,
            "state_ambiguity": list(state_ambiguity) if state_ambiguity else None,
            "state_weight": state_weight,
            "strict_state": strict_state,
            "max_state_contradictions": max_state_contradictions,
        },
        bundle_out=bundle_out,
        restore=restore,
        yes=yes,
        verbose=verbose,
        dry_run=dry_run,
    )
