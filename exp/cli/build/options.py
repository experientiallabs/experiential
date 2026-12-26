"""Shared arguments for environment build commands."""

import typer

PROJECT = typer.Argument(..., metavar="PROJECT", help="Local project name.")
TRACES = typer.Option(
    None, "--traces", help="Local JSON/JSONL export (repeatable), or one gateway database."
)
SOURCE = typer.Option(None, "--source", help="Format per file, or gateway for retained traffic.")
IDENTITY = typer.Option(
    None,
    "--identity",
    help="Read retained traffic for this identity with --source gateway.",
)
IMPORT_ID = typer.Option(
    None, "--import-id", help="Read a saved trace import associated with this project."
)
SOURCE_ID = typer.Option(
    None, "--source-id", help="Nonsecret label per file in order. Required for multiple files."
)
NAMESPACE = typer.Option(
    None,
    "--identity-namespace",
    help="Shared origin for verified copies. Omit for independent sources.",
)
REDACTION = typer.Option(
    None,
    "--redaction",
    help="B selected categories (default), C automatic pseudonyms, D remove detected values.",
)
REDACT = typer.Option(
    None,
    "--redact",
    help="Mode B category. Repeat for email, phone, name, order, account, ip or address.",
)
VERBOSE = typer.Option(
    False, "--verbose", help="Show safe record dispositions and transformation counts."
)
DRY_RUN = typer.Option(False, "--dry-run", help="Preview stage readiness and estimated cost.")

INPUT = typer.Option(
    None, "--input", help="Exact predecessor checkpoint ID, optionally with @SHA256."
)
CONFIG = typer.Option(None, "--config", help="Trusted TOML settings for this command.")
BUNDLE_OUT = typer.Option(
    None, "--bundle-out", help="Write a private bundle including all dependencies."
)
RESTORE = typer.Option(None, "--restore", help="Verify or restore a private checkpoint bundle.")
YES = typer.Option(
    False, "--yes", help="Authorize the displayed estimates including budget warnings."
)
OUT = typer.Option(None, "--out", help="Private Harbor dataset directory. Defaults to the project.")
ARCHIVE = typer.Option(None, "--archive", help="Also write the private Harbor dataset as a ZIP.")
SEED = typer.Option(None, "--seed", min=0, help="Override the configured seed.")
LIMIT = typer.Option(None, "--limit", min=1, help="Maximum number of recorded requests to select.")
REVIEW_MODE = typer.Option(None, "--review-mode", help="disabled (default), advisory or blocking.")
SIMULATOR = typer.Option(None, "--simulator-model", help="Experiential chat alias for simulation.")
FAMILY = typer.Option(None, "--family", help="Approved family ID. Repeat to select a subset.")
MAX_USD = typer.Option(None, "--max-usd", min=0, help="Hard cumulative grounding spend limit.")
