"""Shared arguments for environment build commands."""

import typer

PROJECT = typer.Argument(..., metavar="PROJECT", help="Local project name.")
TRACES = typer.Option(None, "--traces", help="Local UTF-8 JSON/JSONL source export.")
SOURCE = typer.Option(
    None, "--source", help="Declared source format, for example chat-json or otlp."
)
DRY_RUN = typer.Option(False, "--dry-run", help="Preview stage readiness and estimated cost.")
