"""Deterministic prepare publication, redaction, failure and exact-replay regressions."""

import json
import sqlite3
from pathlib import Path

import pytest

from exp.build.base.checkpoints import load_checkpoint
from exp.build.base.contracts import BuildStage
from exp.build.base.errors import StageUnavailableError
from exp.build.prepare import service as prepare
from exp.build.prepare.contracts import PrepareInput, PreparePlan, PreparePreview, PrepareReport
from exp.build.prepare.service import (
    REPORT_PATH,
    execute_prepare,
    load_prepared_corpus,
    plan_prepare,
)
from exp.build.service import execute_build, plan_build
from exp.common.core.artifacts import ArtifactInput, JsonObject, canonical_json_bytes, sha256_json
from exp.common.project import ArtifactStore, ProjectConfig, ProjectStore, artifact_input
from exp.common.traces.ingest.braintrust_test import _rows
from exp.common.traces.ingest.otlp_test import _payload
from exp.common.traces.ingest.persistence import read_ingested_traces
from exp.common.traces.ingest.posthog_canonical_test import _posthog_events
from exp.common.traces.ingest.sources_test import _MINIMAL_VENDOR_EXPORTS


@pytest.fixture(autouse=True)
def fixed_revision(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin producer provenance without hashing unrelated installed runtime resources per test."""
    monkeypatch.setattr(prepare, "installed_execution_revision", lambda: "prepare-tests-v1")


def conversation(identity: str = "conversation-1", *, secret: bool = False) -> JsonObject:
    """Provide repeated real tool actions with distinct call IDs and a recorded failure."""
    arguments = {"query": "same lookup", **({"password": "sensitive-value"} if secret else {})}
    messages: list[JsonObject] = [{"role": "user", "content": "Find the order twice"}]
    for index in range(2):
        messages.extend(
            [
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": f"call-{index}",
                            "type": "function",
                            "function": {
                                "name": "lookup",
                                "arguments": json.dumps(arguments),
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": f"call-{index}",
                    "content": "failed lookup",
                    "tool_is_error": True,
                },
            ]
        )
    messages.append({"role": "assistant", "content": "Neither attempt found it."})
    return {"id": identity, "messages": list(messages)}


def source_file(tmp_path: Path, records: list[JsonObject]) -> PrepareInput:
    """Write only a caller-owned source, leaving the separate project root absent."""
    path = tmp_path / "source.jsonl"
    path.write_bytes(b"".join(canonical_json_bytes(record) + b"\n" for record in records))
    return PrepareInput(path=path, source="chat-json")


def execute(root: Path, inputs: PrepareInput) -> tuple[ProjectStore, ArtifactInput]:
    """Execute the actual shared build entry point and require a completed handoff."""
    (reference,) = execute_build(
        "support", root=root, stage=BuildStage.PREPARE, prepare_input=inputs
    )
    return ProjectStore(root, "support"), reference


def report_for(store: ProjectStore, reference: ArtifactInput) -> PrepareReport:
    """Read the immutable quality report through its verified checkpoint output."""
    checkpoint = load_checkpoint(store.artifacts, reference, stage=BuildStage.PREPARE)
    return PrepareReport.model_validate_json(
        store.artifacts.read_bytes(checkpoint.output.artifact_id, REPORT_PATH)
    )


def test_preview_execution_replay_preserve_actions_and_exclusions(tmp_path: Path) -> None:
    """Transport repeats collapse while real actions and invalid evidence remain explicit."""
    record = conversation(secret=True)
    inputs = source_file(
        tmp_path, [record, record, {"messages": [{"role": "system", "content": "x"}]}]
    )
    root = tmp_path / "root"
    preview = plan_build("support", root=root, stage=BuildStage.PREPARE, prepare_input=inputs)
    item = preview.stages[0]
    assert item.estimated_cost_usd == 0.0 and not item.blockers
    assert isinstance(item, PreparePlan)
    assert item.preview.report.source_records == 3
    assert item.preview.report.duplicate_records == 1
    assert item.preview.report.accepted_traces == 1
    assert item.preview.report.exclusion_diagnostics == 1
    assert not root.exists()
    store, reference = execute(root, inputs)
    output = load_prepared_corpus(store, reference)
    imported = read_ingested_traces(root, output.import_id)
    assert len(imported.traces) == 1
    trace = imported.traces[0]
    assert len(trace.spans) == 5
    assert [span.attributes.get("gen_ai.tool.call.id") for span in trace.spans[:4]] == [
        "call-0",
        "call-0",
        "call-1",
        "call-1",
    ]
    assert "sensitive-value" not in trace.model_dump_json()
    assert "password" in trace.model_dump_json()
    assert "failed lookup" in trace.model_dump_json()
    assert trace.spans[1].attributes["gen_ai.tool.is_error"] is True
    assert trace.spans[3].attributes["gen_ai.tool.is_error"] is True
    assert report_for(store, reference) == item.preview.report
    assert execute(root, inputs)[1] == reference
    assert plan_prepare(store, inputs).checkpoint == reference
    assert len(store.artifacts.list_ids()) == 2
    for path in root.rglob("*"):
        if path.is_file():
            assert b"sensitive-value" not in path.read_bytes()


def test_identical_source_at_another_path_reuses_exact_result(tmp_path: Path) -> None:
    """File paths never become immutable evidence identity or duplicate a completed result."""
    inputs = source_file(tmp_path, [conversation()])
    root = tmp_path / "root"
    store, reference = execute(root, inputs)
    moved = tmp_path / "moved.jsonl"
    moved.write_bytes(inputs.path.read_bytes())
    moved_inputs = PrepareInput(path=moved, source=inputs.source)
    assert plan_prepare(store, moved_inputs).checkpoint == reference
    assert execute(root, moved_inputs)[1] == reference


def test_anonymous_equal_conversations_remain_distinct(tmp_path: Path) -> None:
    """Content equality without declared identity never removes source multiplicity."""
    record = conversation()
    del record["id"]
    inputs = source_file(tmp_path, [record, record])
    store, reference = execute(tmp_path / "root", inputs)
    report = report_for(store, reference)
    assert report.accepted_traces == 2
    assert report.duplicate_records == 0
    assert report.synthetic_identities == 2


@pytest.mark.parametrize("payload", [b"not JSON", b'{"messages":[]}', b"[]"])
def test_wholly_invalid_source_never_creates_project_state(tmp_path: Path, payload: bytes) -> None:
    """No empty completed corpus or project is published for unusable evidence."""
    source = tmp_path / "bad.json"
    source.write_bytes(payload)
    root = tmp_path / "root"
    inputs = PrepareInput(path=source, source="chat-json")
    with pytest.raises(ValueError, match="no accepted traces|Cannot prepare"):
        execute(root, inputs)
    assert not root.exists()


def test_jsonl_syntax_error_is_diagnostic_not_loss_of_valid_records(tmp_path: Path) -> None:
    """Malformed lines remain accounted for beside complete accepted conversations."""
    inputs = source_file(tmp_path, [conversation()])
    inputs.path.write_bytes(inputs.path.read_bytes() + b"{invalid json}\n")
    store, reference = execute(tmp_path / "root", inputs)
    report = report_for(store, reference)
    assert report.accepted_traces == 1 and report.exclusion_diagnostics == 1
    assert report.issues[0].source_record == "line-2"


def test_changed_source_after_preview_stops_before_state(tmp_path: Path) -> None:
    """Execution cannot substitute newly read bytes under an earlier local preview."""
    inputs = source_file(tmp_path, [conversation()])
    root = tmp_path / "root"
    store = ProjectStore(root, "support")
    preview = plan_prepare(store, inputs)
    inputs.path.write_bytes(canonical_json_bytes(conversation("changed")))
    with pytest.raises(ValueError, match="changed after preview"):
        execute_prepare(store, inputs, preview)
    assert not root.exists()


def test_changed_evidence_produces_new_handoff_without_selecting_old_build(tmp_path: Path) -> None:
    """The explicit project can retain multiple prepared inputs without repointing configuration."""
    root = tmp_path / "root"
    inputs = source_file(tmp_path, [conversation()])
    store = ProjectStore(root, "support")
    config = ProjectConfig(project_id="support")
    store.initialize(config)
    first = execute(root, inputs)[1]
    inputs.path.write_bytes(canonical_json_bytes(conversation("second")))
    second = execute(root, inputs)[1]
    assert first != second
    assert store.load_project() == config
    load_prepared_corpus(store, first)
    load_prepared_corpus(store, second)


def test_changed_policy_produces_new_immutable_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Preparation policy belongs to result identity independently of source bytes."""
    inputs = source_file(tmp_path, [conversation()])
    root = tmp_path / "root"
    first = execute(root, inputs)[1]
    monkeypatch.setattr(prepare, "PREPARATION_POLICY", "canonical-records-redaction-test-v2")
    second = execute(root, inputs)[1]
    assert first != second


def test_checkpoint_requires_its_project_import_association(tmp_path: Path) -> None:
    """Another project's retained import cannot hide a missing association for this handoff."""
    inputs = source_file(tmp_path, [conversation()])
    store, reference = execute(tmp_path / "root", inputs)
    output = load_prepared_corpus(store, reference)
    with sqlite3.connect(store.paths.root / "gateway" / "traffic.db") as database:
        database.execute(
            "INSERT INTO trace_project_imports(project_id,import_id) VALUES (?,?)",
            ("another-project", output.import_id),
        )
        database.execute(
            "DELETE FROM trace_project_imports WHERE project_id=? AND import_id=?",
            (store.paths.project_id, output.import_id),
        )
    with pytest.raises(ValueError, match="not associated with this project"):
        load_prepared_corpus(store, reference)


def test_whole_run_preflight_blocks_prepare_publication(tmp_path: Path) -> None:
    """Even a valid source cannot start prepare when downstream stage execution is unavailable."""
    inputs = source_file(tmp_path, [conversation()])
    root = tmp_path / "root"
    with pytest.raises(StageUnavailableError, match="analyze: not implemented"):
        execute_build("support", root=root, prepare_input=inputs)
    assert not root.exists()


def test_partial_publication_reuses_import_without_false_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed artifact write leaves only sanitized reusable import state, then retry completes."""
    inputs = source_file(tmp_path, [conversation(secret=True)])
    root = tmp_path / "root"
    original = ArtifactStore.write_or_replay

    def fail(*_args: object, **_kwargs: object) -> None:
        """Inject a publication interruption after the trace import commits."""
        raise OSError("simulated output disk failure")

    monkeypatch.setattr(ArtifactStore, "write_or_replay", fail)
    with pytest.raises(ValueError, match="Cannot stage trace import"):
        execute(root, inputs)
    assert ProjectStore(root, "support").artifacts.list_ids() == ()
    with sqlite3.connect(root / "gateway" / "traffic.db") as database:
        assert database.execute("SELECT COUNT(*) FROM trace_imports").fetchone() == (1,)
    monkeypatch.setattr(ArtifactStore, "write_or_replay", original)
    store, reference = execute(root, inputs)
    load_prepared_corpus(store, reference)
    with sqlite3.connect(root / "gateway" / "traffic.db") as database:
        assert database.execute("SELECT COUNT(*) FROM trace_imports").fetchone() == (1,)


def test_normalization_issue_redaction_preserves_original_digest(tmp_path: Path) -> None:
    """Excluded source identities cannot leak credentials into reports or durable metadata."""
    secret = "sk-" + "z" * 28
    bad = conversation(secret)
    # A conflicting repeated call identity forces a trace-scoped diagnostic carrying source ID.
    messages = bad["messages"]
    assert isinstance(messages, list)
    messages.insert(2, messages[1])
    inputs = source_file(tmp_path, [conversation("good"), bad])
    store, reference = execute(tmp_path / "root", inputs)
    report = report_for(store, reference)
    assert report.exclusion_diagnostics >= 1
    assert secret not in report.model_dump_json()
    assert report.source_sha256 == prepare.sha256_bytes(inputs.path.read_bytes())
    checkpoint = load_checkpoint(store.artifacts, reference, stage=BuildStage.PREPARE)
    records = store.artifacts.read_bytes(checkpoint.output.artifact_id, prepare.RECORDS_PATH)
    assert sha256_json(bad).encode() in records
    assert secret.encode() not in records


def test_source_mapping_binds_declared_identity_and_original_record(tmp_path: Path) -> None:
    """Mapping rows connect redacted traces to original record content through stable digests."""
    record = conversation(secret=True)
    inputs = source_file(tmp_path, [record])
    store, reference = execute(tmp_path / "root", inputs)
    checkpoint = load_checkpoint(store.artifacts, reference, stage=BuildStage.PREPARE)
    records = json.loads(
        store.artifacts.read_bytes(checkpoint.output.artifact_id, prepare.RECORDS_PATH)
    )
    traces = json.loads(
        store.artifacts.read_bytes(checkpoint.output.artifact_id, prepare.TRACES_PATH)
    )
    assert records["original_record_sha256"] == sha256_json(record)
    assert records["source_trace_id_sha256"] == traces["source_trace_id_sha256"]
    assert records["mapping_status"] == "accepted"
    assert traces["observed_tools_without_schema"] == ["lookup"]
    assert traces["tool_calls_without_results"] == 0


def test_declared_credential_parameter_schema_remains_valid(tmp_path: Path) -> None:
    """Prepare preserves tool declarations and required keys despite redacting arguments."""
    record = conversation(secret=True)
    schema: JsonObject = {
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "password": {"type": "string", "default": "hidden-default"},
        },
        "required": ["query", "password"],
        "additionalProperties": False,
    }
    record["tools"] = [
        {
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "Look up an order",
                "parameters": schema,
            },
        }
    ]
    inputs = source_file(tmp_path, [record])
    store, reference = execute(tmp_path / "root", inputs)
    output = load_prepared_corpus(store, reference)
    (trace,) = read_ingested_traces(store.paths.root, output.import_id).traces
    assert trace.tools[0].input_schema["required"] == ["query", "password"]
    assert "hidden-default" not in trace.model_dump_json()
    assert "redacted-field-" not in json.dumps(trace.tools[0].input_schema)
    raw_arguments = trace.spans[0].attributes["gen_ai.tool.call.arguments"]
    assert isinstance(raw_arguments, str)
    arguments = json.loads(raw_arguments)
    assert arguments["password"] == "[REDACTED]"
    assert arguments.keys() == {"query", "password"}


@pytest.mark.parametrize(
    "source", ["braintrust", "langfuse", "langsmith", "mastra", "otel-genai", "phoenix"]
)
def test_prepare_supported_vendor_exports_retain_joinable_source_mapping(
    tmp_path: Path, source: str
) -> None:
    """Public vendor adapters supply the grouping identity used by record-to-trace mappings."""
    path = tmp_path / "source.json"
    path.write_text(json.dumps(_MINIMAL_VENDOR_EXPORTS[source]))
    store, reference = execute(tmp_path / "root", PrepareInput(path=path, source=source))
    _require_joinable_mapping(store, reference)


@pytest.mark.parametrize("source", ["otlp", "braintrust", "posthog", "experiential"])
def test_prepare_nested_and_multispan_records_map_to_actual_trace_groups(
    tmp_path: Path, source: str
) -> None:
    """OTLP resources and multi-span Braintrust inputs join through actual adapter groups."""
    payload = {
        "otlp": _payload(),
        "braintrust": _rows(),
        "posthog": _posthog_events(),
        "experiential": {
            "request": {
                "request_id": "capture-1",
                "protocol": "chat_completions",
                "context": {"messages": [{"role": "user", "content": "hello"}]},
            },
            "response": {
                "kind": "json",
                "status": 200,
                "body": {
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": "hello"},
                        }
                    ]
                },
            },
        },
    }[source]
    path = tmp_path / "source.json"
    path.write_text(json.dumps(payload))
    store, reference = execute(tmp_path / "root", PrepareInput(path=path, source=source))
    _require_joinable_mapping(store, reference)

    if source == "braintrust":
        assert report_for(store, reference).unmapped_source_records == 1


def _require_joinable_mapping(store: ProjectStore, reference: ArtifactInput) -> None:
    """Every accepted original record maps to a retained canonical trace through the same digest."""
    checkpoint = load_checkpoint(store.artifacts, reference, stage=BuildStage.PREPARE)
    records = [
        json.loads(line)
        for line in store.artifacts.read_bytes(
            checkpoint.output.artifact_id, prepare.RECORDS_PATH
        ).splitlines()
    ]
    traces = [
        json.loads(line)
        for line in store.artifacts.read_bytes(
            checkpoint.output.artifact_id, prepare.TRACES_PATH
        ).splitlines()
    ]
    identities = {identity for row in traces for identity in row["source_trace_id_sha256"]}
    assert records and identities
    assert any(record["mapping_status"] == "accepted" for record in records)
    for record in records:
        if record["source_trace_id_sha256"]:
            assert record["mapping_status"] == "accepted"
            assert set(record["source_trace_id_sha256"]) <= identities
        else:
            # Canonical adapters may omit bookkeeping-only records, such as Braintrust task rows.
            assert record["mapping_status"] == "unmapped"


@pytest.mark.parametrize("mutation", ["policy", "source_format", "report_count", "report_policy"])
def test_prepared_loader_rejects_semantically_inconsistent_handoffs(
    tmp_path: Path, mutation: str
) -> None:
    """Valid manifests cannot hide a report/import/output policy or source mismatch."""
    inputs = source_file(tmp_path, [conversation()])
    store, reference = execute(tmp_path / "root", inputs)
    checkpoint = load_checkpoint(store.artifacts, reference, stage=BuildStage.PREPARE)
    output = load_prepared_corpus(store, reference)
    files = {
        path: store.artifacts.read_bytes(checkpoint.output.artifact_id, path)
        for path in (
            prepare.OUTPUT_PATH,
            prepare.REPORT_PATH,
            prepare.RECORDS_PATH,
            prepare.TRACES_PATH,
        )
    }
    if mutation == "policy":
        output = output.model_copy(update={"policy": "unknown-policy"})
    elif mutation == "source_format":
        output = output.model_copy(update={"source_format": "otlp"})
    else:
        report = report_for(store, reference)
        report = report.model_copy(
            update=(
                {"accepted_spans": report.accepted_spans + 1}
                if mutation == "report_count"
                else {"policy": "different-policy"}
            )
        )
        files[prepare.REPORT_PATH] = canonical_json_bytes(report)
        output = output.model_copy(
            update={"report_sha256": prepare.sha256_bytes(files[prepare.REPORT_PATH])}
        )
    files[prepare.OUTPUT_PATH] = canonical_json_bytes(output)
    manifest = store.artifacts.write(
        artifact_id="altered-output",
        artifact_type=prepare.OUTPUT_TYPE,
        envelope=output,
        files=files,
    )
    output_ref = artifact_input(manifest)
    altered = checkpoint.model_copy(update={"output": output_ref, "inputs": (output_ref,)})
    saved = store.artifacts.write(
        artifact_id="altered-checkpoint",
        artifact_type=prepare.CHECKPOINT_TYPE,
        envelope=altered,
        files={prepare.CHECKPOINT_PATH: canonical_json_bytes(altered)},
    )
    with pytest.raises(ValueError, match="policy|format|report differs"):
        load_prepared_corpus(store, artifact_input(saved))


def test_native_phoenix_duplicate_export_prepares_one_usable_trace(tmp_path: Path) -> None:
    """A repeated native Phoenix transport record is removed before duplicate-span validation."""
    payload = _MINIMAL_VENDOR_EXPORTS["phoenix"]
    assert isinstance(payload, list)
    path = tmp_path / "phoenix.json"
    path.write_text(json.dumps([*payload, *payload]))
    store, reference = execute(tmp_path / "root", PrepareInput(path=path, source="phoenix"))
    report = report_for(store, reference)
    assert report.source_records == 2
    assert report.duplicate_records == 1
    assert report.accepted_traces == 1 and report.exclusion_diagnostics == 0


def test_malformed_schema_shaped_metadata_cannot_publish_a_credential_value(tmp_path: Path) -> None:
    """Arbitrary trace metadata gets credential redaction even when it resembles a tool schema."""
    record = conversation()
    record["metadata"] = {
        "named_payload": {
            "name": "metadata",
            "input_schema": {"properties": {"password": "synthetic-unrecognized-value"}},
        }
    }
    inputs = source_file(tmp_path, [record])
    root = tmp_path / "root"
    store, reference = execute(root, inputs)
    output = load_prepared_corpus(store, reference)
    (trace,) = read_ingested_traces(root, output.import_id).traces
    assert "synthetic-unrecognized-value" not in trace.model_dump_json()
    assert "[REDACTED]" in trace.model_dump_json()
    assert report_for(store, reference).accepted_traces == 1
    for path in root.rglob("*"):
        if path.is_file():
            assert b"synthetic-unrecognized-value" not in path.read_bytes()


def test_source_change_during_pipeline_preflight_blocks_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A file replacement between initial and exact planning must stop before execution."""
    inputs = source_file(tmp_path, [conversation()])
    root = tmp_path / "root"
    original = prepare.plan_prepare

    def replace_after_preview(store: ProjectStore, inputs: PrepareInput) -> PreparePreview:
        """Swap the source after the stage has computed its first immutable output identity."""
        preview = original(store, inputs)
        inputs.path.write_bytes(canonical_json_bytes(conversation("changed")))
        return preview

    monkeypatch.setattr(prepare, "plan_prepare", replace_after_preview)
    with pytest.raises(ValueError, match="changed during preflight"):
        execute(root, inputs)
    assert not root.exists()
