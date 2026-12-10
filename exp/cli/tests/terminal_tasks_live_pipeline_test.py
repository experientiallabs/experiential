"""Live trace-build and judge-calibration coverage against real OpenAI providers.

The module skips itself unless ``EXP_RUN_LIVE_TESTS=1`` and ``OPENAI_API_KEY`` are both set.
It configures the catalog, builds evidence from the pinned terminal-tasks export, and calibrates
the judge. Provider budgets are explicit, and no credential is written to disk.
"""

from __future__ import annotations

import hashlib
import json
import os
import urllib.error
import urllib.request
from pathlib import Path

import pytest
from typer.testing import CliRunner

from exp.cli.app import app
from exp.common.judging import Rubric
from exp.common.judging.provenance import read_artifact_json
from exp.common.models.catalog import load_model_catalog
from exp.common.project import ProjectStore
from exp.common.traces.ingest.environment_capture import canonicalize_environment_capture_payloads
from exp.optimize.evaluation.judging.service import prepare_manual_judge_calibration
from exp.runtime.models.registry import RuntimeModelCatalog

TRACES_URL = (
    "https://huggingface.co/datasets/experiential-labs/wmo-terminal-tasks-traces/resolve/"
    "540883e451dc13d34fb50fdd36b143cb0f1fb0db/traces.otel.jsonl"
)
TRACES_SHA256 = "21c62cba7e3372cbf03df051dc2408699fbf8ea3561ba661b599e4949f0e5d42"
_PROJECT = "terminal-tasks"
_OBSERVED_MODEL_ALIAS = "mini"
_CALIBRATION_SAMPLE_SIZE = 10
_CALIBRATION_CEILING_USD = "8"
_COMMAND_BUDGET_USD = "75"
_MODELS: tuple[dict[str, object], ...] = (
    {
        "alias": "world",
        "connection": "openai",
        "model": "gpt-5.6-luna",
        "capabilities": {
            "supports_completions": True,
            "supports_temperature": False,
            "supports_reasoning": True,
            "reasoning_effort": "xhigh",
            "supports_tools": True,
            "supports_structured_output": True,
            "maximum_output_tokens": 16000,
            "context_window_tokens": 400000,
            "input_cost_per_million_tokens_usd": 1.25,
            "output_cost_per_million_tokens_usd": 10.0,
            "cached_input_cost_per_million_tokens_usd": 0.125,
            "cache_write_cost_per_million_tokens_usd": 0.0,
        },
    },
    {
        "alias": "judge",
        "connection": "openai",
        "model": "gpt-5.6-luna",
        "capabilities": {
            "supports_completions": True,
            "supports_temperature": False,
            "supports_reasoning": True,
            "reasoning_effort": "xhigh",
            "supports_structured_output": True,
            "maximum_output_tokens": 32000,
            "context_window_tokens": 400000,
            "input_cost_per_million_tokens_usd": 1.25,
            "output_cost_per_million_tokens_usd": 10.0,
            "cached_input_cost_per_million_tokens_usd": 0.125,
            "cache_write_cost_per_million_tokens_usd": 0.0,
        },
    },
    {
        "alias": "mini",
        "connection": "openai",
        "model": "gpt-5.4-mini",
        "capabilities": {
            "supports_completions": True,
            "supports_temperature": False,
            "supports_tools": True,
            "supports_structured_output": True,
            "maximum_output_tokens": 64000,
            "context_window_tokens": 400000,
            "input_cost_per_million_tokens_usd": 0.25,
            "output_cost_per_million_tokens_usd": 2.0,
            "cached_input_cost_per_million_tokens_usd": 0.025,
            "cache_write_cost_per_million_tokens_usd": 0.0,
        },
    },
    {
        "alias": "nano",
        "connection": "openai",
        "model": "gpt-5.4-nano",
        "capabilities": {
            "supports_completions": True,
            "supports_temperature": False,
            "supports_tools": True,
            "supports_structured_output": True,
            "maximum_output_tokens": 64000,
            "context_window_tokens": 400000,
            "input_cost_per_million_tokens_usd": 0.05,
            "output_cost_per_million_tokens_usd": 0.4,
            "cached_input_cost_per_million_tokens_usd": 0.005,
            "cache_write_cost_per_million_tokens_usd": 0.0,
        },
    },
    {
        "alias": "embed",
        "connection": "openai",
        "model": "text-embedding-3-small",
        "capabilities": {
            "supports_embeddings": True,
            "input_cost_per_million_tokens_usd": 0.02,
        },
    },
)

pytestmark = pytest.mark.skipif(
    os.environ.get("EXP_RUN_LIVE_TESTS") != "1" or not os.environ.get("OPENAI_API_KEY"),
    reason="set EXP_RUN_LIVE_TESTS=1 and OPENAI_API_KEY to run the live OpenAI pipeline",
)


@pytest.fixture(name="pinned_traces")
def _pinned_traces(request: pytest.FixtureRequest) -> Path:
    """Return the hash-verified pinned public export, downloading it once per cache."""
    cache = Path(str(request.config.cache.mkdir("exp-public-fixtures")))
    path = cache / "terminal-tasks-traces.otel.jsonl"
    if not path.is_file() or _sha256(path) != TRACES_SHA256:
        headers = {}
        token = os.environ.get("HF_TOKEN")
        if token:
            headers["Authorization"] = f"Bearer {token}"
        fetch = urllib.request.Request(TRACES_URL, headers=headers)
        with urllib.request.urlopen(fetch, timeout=120) as response:
            path.write_bytes(response.read())
    assert _sha256(path) == TRACES_SHA256
    return path


def _sha256(path: Path) -> str:
    """Return the hex digest of one local file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _configure_providers(runner: CliRunner, root: Path) -> None:
    """Write the OpenAI catalog through the locked config providers surface."""
    arguments = [
        "config",
        "providers",
        "--root",
        str(root),
        "--non-interactive",
        "--replace",
        "--connection-json",
        json.dumps({"name": "openai", "provider": "openai", "api_key_env": "OPENAI_API_KEY"}),
    ]
    for model in _MODELS:
        arguments += ["--model-json", json.dumps(model)]
    arguments += ["--world-model", "world", "--judge", "judge", "--embedder", "embed"]
    result = runner.invoke(app, arguments)
    assert result.exit_code == 0, result.output


def _walk_telemetry(runner: CliRunner, root: Path) -> None:
    """Walk the telemetry status, enable, and disable paths."""
    for action, expectation in (
        ("status", "telemetry"),
        ("enable", "enabled"),
        ("disable", "disabled"),
    ):
        result = runner.invoke(app, ["config", "telemetry", action, "--root", str(root)])
        assert result.exit_code == 0, result.output
        assert expectation in result.output.lower()


def _attribute_export(root: Path, export: Path, destination: Path) -> None:
    """Write a copy of the export whose agent spans declare the incumbent identity.

    The public export intentionally carries no model identity, so trace provenance correctly
    fails closed on it. This derives a live-test-only attributed copy by declaring the
    configured incumbent on every canonical ``invoke_agent`` span.
    """
    catalog = RuntimeModelCatalog(load_model_catalog(root / "models.toml"))
    snapshot, _ = catalog.snapshot(_OBSERVED_MODEL_ALIAS)
    payloads = [json.loads(raw) for raw in export.read_text().splitlines()]
    canonical = canonicalize_environment_capture_payloads(payloads)
    assert canonical is not None, "pinned export no longer matches the capture profile"
    lines: list[str] = []
    for span in canonical:
        assert isinstance(span, dict)
        attributes = span["attributes"]
        assert isinstance(attributes, list)
        operations: set[str] = set()
        for item in attributes:
            assert isinstance(item, dict)
            if item["key"] != "gen_ai.operation.name":
                continue
            item_value = item["value"]
            assert isinstance(item_value, dict)
            string_value = item_value["stringValue"]
            assert isinstance(string_value, str)
            operations.add(string_value)
        if "invoke_agent" in operations:
            attributes.extend(
                [
                    {"key": "gen_ai.provider.name", "value": {"stringValue": snapshot.provider}},
                    {"key": "gen_ai.request.model", "value": {"stringValue": snapshot.model_id}},
                    {
                        "key": "exp.model.capabilities_sha256",
                        "value": {"stringValue": snapshot.capabilities_sha256},
                    },
                    {
                        "key": "exp.model.connection_sha256",
                        "value": {"stringValue": snapshot.connection_sha256},
                    },
                ]
            )
        lines.append(json.dumps(span))
    destination.write_text("\n".join(lines) + "\n")


def _calibrate_judge(runner: CliRunner, root: Path) -> None:
    """Label representative traces programmatically and calibrate with a bounded ceiling."""
    store = ProjectStore(root, _PROJECT)
    plan = prepare_manual_judge_calibration(store, sample_size=_CALIBRATION_SAMPLE_SIZE)
    rubric, _ = read_artifact_json(
        store,
        artifact_id=plan.setup.rubric.artifact_id,
        expected_artifact_type="rubric",
        relative_path="rubric.json",
        model_type=Rubric,
    )
    top_score = rubric.axis("task-success").max_score
    labels = [
        argument
        for trace in plan.traces
        for argument in (
            "--label",
            f"{trace.trace_id}:task-success={top_score}",
            "--judgment",
            f"{trace.trace_id}:task-success=Live calibration label pinned to the top score.",
        )
    ]
    result = runner.invoke(
        app,
        [
            "config",
            "judge",
            "calibrate",
            _PROJECT,
            "--root",
            str(root),
            "--sample-size",
            str(_CALIBRATION_SAMPLE_SIZE),
            "--input-usd-per-million",
            "1.25",
            "--output-usd-per-million",
            "10",
            "--maximum-cost-usd",
            _CALIBRATION_CEILING_USD,
            "--yes",
            "--approve",
            "--non-interactive",
            *labels,
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Approved judge calibration" in result.output


def test_live_openai_build_and_judge_pipeline(pinned_traces: Path, tmp_path: Path) -> None:
    """Walk provider setup, telemetry, trace build, and judge calibration live."""
    root = tmp_path / ".exp"
    root.mkdir()
    runner = CliRunner()

    _configure_providers(runner, root)
    providers = runner.invoke(
        app, ["config", "providers", "--root", str(root), "--non-interactive"]
    )
    assert providers.exit_code == 0, providers.output
    budget = runner.invoke(app, ["config", "budget", _COMMAND_BUDGET_USD, "--root", str(root)])
    assert budget.exit_code == 0, budget.output
    _walk_telemetry(runner, root)

    attributed = tmp_path / "traces.attributed.jsonl"
    _attribute_export(root, pinned_traces, attributed)
    build = runner.invoke(
        app,
        ["build", _PROJECT, str(attributed), "--root", str(root), "--yes"],
    )
    assert build.exit_code == 0, build.output

    setup = runner.invoke(
        app, ["config", "judge", "setup", _PROJECT, "--root", str(root), "--approve"]
    )
    assert setup.exit_code == 0, setup.output
    _calibrate_judge(runner, root)
