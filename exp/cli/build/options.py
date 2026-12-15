"""Shared arguments for environment build commands."""

import typer

PROJECT = typer.Argument(..., metavar="PROJECT", help="Local project name.")
TRACES = typer.Option(None, "--traces", help="Local UTF-8 JSON/JSONL export. Repeat per file.")
SOURCE = typer.Option(
    None, "--source", help="Format for each file in order, for example chat-json or otlp."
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
