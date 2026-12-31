# Local trace input

Use `exp build prepare PROJECT --traces FILE --source FORMAT` to normalize and redact a
local export. The command saves the sanitized corpus in `<root>/gateway/traffic.db` and
publishes a quality report, mappings and an immutable checkpoint. The default root is `.exp`.

| `--source` | Supported JSON records and upstream references |
|---|---|
| `otlp` | [OTLP JSON](https://opentelemetry.io/docs/specs/otlp/) with GenAI attributes on direct spans or `resourceSpans[].scopeSpans[].spans[]`. |
| `otel-genai` | Flat span records with identity, timestamps and an attribute map. The same [GenAI message and tool conventions](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/non-normative/examples-llm-calls.md) apply. |
| `posthog` | [Generations](https://posthog.com/docs/ai-observability/generations) and [spans](https://posthog.com/docs/ai-observability/spans) with event properties. Include `$ai_tools` for advertised tools. |
| `braintrust` | [Log events](https://docs.braintrust.dev/api-reference/logs/insert-project-logs-events) with span attributes, inputs, outputs, metrics and metadata. Accepts rows or an `events`, `rows`, `data`, `results`, or `items` envelope. |
| `langfuse` | [Traces with observations](https://langfuse.com/faq/all/export-single-trace-or-session) or individual observations with `traceId`. Generation input may be a message list or a request containing `messages`. |
| `langsmith` | [Runs](https://docs.langchain.com/langsmith/run-data-format) or a `runs` envelope. Reads message outputs and generation records. [Thread metadata](https://docs.langchain.com/langsmith/threads) identifies conversations. The top-level run session can cover a whole project. |
| `mastra` | [Span records](https://mastra.ai/reference/observability/tracing/advanced-queries) or a `spans` envelope. Supports `spanType`, `startedAt` and `endedAt`, and model and tool attributes. |
| `phoenix` | Native nested, flat dotted or OTLP-encoded [OpenInference spans](https://openinf.dev/spec/content/tool-calling.html), including numbered message, call and tool schema attributes. |
| `chat-json` | A transcript of [Chat Completions messages](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create). Use a conversation object, an array of conversations, or a bare message array. |
| `experiential` | Experiential's completed JSON Chat Completions capture records with a `request.context.messages` array and one `response.body.choices` entry. For native streamed captures use the gateway database. |

These are supported input shapes. Vendor dashboards, binary transports and arbitrary
SDK objects may need conversion. Only supply the fields observed for each request.
A tool name in a result alone cannot establish which schemas the actor could use.

### Interpreting calls and history

For chat transcripts, prefer one complete history per recording. Each assistant turn
in a transcript is evidence. A sequence of snapshots can include the same turn many
times. An identical record with a declared source ID is counted once. A shared prefix,
a reused tool ID or a session ID alone cannot establish that two records are copies.

For native gateway and Experiential captures, Prepare keeps submitted history so a
tool result remains available even when its earlier exchange was never captured.
`--verbose` reports the model turns and tool calls supplied as history separately.
The graph totals include these occurrences. Use the accepted capture count for the
number of recorded exchanges. The current response's model and usage apply only to
that response. A tool call can have no result in its own exchange and appear with a
result in a later prompt. A missing result does not prove failure.

OpenTelemetry can record an assistant's `tool_call` inside `gen_ai.output.messages`
and a separate `execute_tool` span carrying its call ID. Parallel parts belong to one
invocation. A matching execution can provide `gen_ai.tool.call.result` directly or
a later linked tool message can supply the visible result. An execution record alone
cannot establish that a model chose the action. A trace also needs recorded user text.

Every file source accepts JSON or JSONL. A malformed JSONL line is never skipped silently: it is
retained as an explicit normalization issue. Every normalized trace keeps the immutable source
identity and the exact source-byte digest, the original source trace and span identifiers in
`exp.source.trace.id` and `exp.source.span.id`, declared parent relationships when they are
unambiguous, and declared model evidence. Opaque vendor identifiers map to deterministic
W3C-shaped identifiers, so the canonical identity is stable while the source identity stays
readable. Provider and model identity resolves only when the export declares both; a model named
without a provider stays as `gen_ai.request.model` evidence and is never completed by inference.
Tool results pair with tool calls by explicit call identifier. When a vendor export declares no
identifier, pairing by tool name requires exactly one outstanding call to that tool. Multiple
outstanding calls make the result ambiguous: the trace is excluded with a normalization issue,
and the export needs call identifiers before it can supply trustworthy action/reply evidence.

A Python caller selects a file source by name through shared ingestion:

```python
from pathlib import Path
from exp.common.traces.ingest import CANONICAL_TRACE_SOURCES, load_trace_source

result = load_trace_source("langfuse", Path("export.jsonl"))
```

The file-source table is explicit, so an undeclared name fails closed rather than being detected.
File parsing, normalization, provenance and persistence live in `exp/common/traces/ingest/` and
are independent of the runtime. The Python gateway adapter lives in
`exp/runtime/gateway/ingest/`.

## Database inputs

Choose one of these inputs for `exp build prepare` or `exp build run`. Both use the
same redaction, evidence and checkpoint checks as local exports. Preview with
`--dry-run` before publishing or authorizing downstream work.

```bash
exp build prepare support --source gateway --identity default --dry-run
exp build prepare support --source gateway --identity default --traces ./traffic.db
exp build prepare support --import-id "$IMPORT_ID" --redact email
exp build run support --import-id "$IMPORT_ID" --dry-run
```

- `--source gateway` reads a snapshot of the selected identity's unexpired captures
  from `<root>/gateway/traffic.db`. Use one `--traces` path to select a different
  database. Supply `--identity` explicitly. The record inventory and byte digest
  cover only that identity's retained exchanges, including conversion exclusions.
- `--import-id` requires the exact import ID associated with this project and root.
  It reads the verified canonical traces and saved diagnostics without opening the
  original file or consulting live captures. Each retained trace counts as one input
  record for a raw import. Preparation writes a sanitized derivative and leaves the
  original intact. If the ID already identifies a sanitized import, Prepare reuses
  its verified checkpoint, including the original input identities and redaction
  policy. To change that policy, start from the original source. To continue directly
  after Prepare, use `exp build run support --input "$PREPARE_CHECKPOINT"`.

File labels and `--identity-namespace` apply only to file exports. Use `--restore`
separately to restore a portable bundle. Python callers can pass
`GatewayInput(identity="default")` or `ImportInput(import_id=receipt.import_id)`
from `exp.build.prepare.contracts` as the `prepare_input` to `plan_build` or `execute_build`.

## Stored evidence

The ingestion stage writes canonical traces and provenance into the same SQLite content database as
local gateway capture. Source files stay at the caller's path. The database owns normalized trace
records, immutable imports, ordered import membership and project associations. The same database
also owns project configuration and checkpoint manifests. The lower-level Python import API
can ingest traces without a project configuration.

Canonical content is hashed independently of per-import source provenance, so overlapping exports
can share identical normalized records. An import ID binds the source format, source digest,
ordered trace records, normalization exclusions and model identity evidence. Repeat ingestion is
idempotent. Changed evidence creates another immutable import, including changes to a trace that
reuses its original ID. Imported evidence survives native capture expiry and count/byte pruning.
Deleting the shared database also deletes those imports; preserve it when clearing raw captures.

Ingest snapshots and parses source archives incrementally into private temporary disk storage,
groups interleaved spans there, and normalizes one complete trace at a time. Payload memory follows
the largest source record or trace, not the total archive. Compact exclusion and model-identity
metadata is collected separately and still grows with record count. Temporary disk space is needed
for the source snapshot, indexed records and normalized output; it is removed on ordinary completion
or exception. An abruptly killed process can leave temporary files for operating-system cleanup.

Canonical records and import membership are written in short transactions targeting at most
64 records or 1 MiB of serialized records per batch. These are buffer targets, not input limits:
a larger individual trace is accepted intact. The final transaction publishes the completed import
through its project association. Unlinked staging is invisible to import readers. An interrupted
write retains verified staging that an identical retry can complete; changed source evidence gets
a different import identity. Published evidence is never repaired silently. Raw SQL inspection can
see staging, so consumers must use the store's read methods.

Gateway collection can acquire the writer lock between batches. Reads use their own SQLite
snapshot. Unsupported database schemas fail before any settings or table changes.

Use `exp build prepare PROJECT --traces FILE --source FORMAT --dry-run` to parse the
file locally and preview the inventory. It writes no durable state and costs $0. Publication
requires at least one valid trace. The lower-level Python import API also accepts
`dry_run=True`.

Python callers can restore complete normalized evidence after the original export disappears:

```python
from pathlib import Path
from exp.common.traces.sqlite import SQLiteTraceStore
from exp.common.traces.sqlite_schema import trace_database_path
from exp.common.traces.ingest.persistence import ingest_traces, read_ingested_traces

root = Path(".exp")
summary, receipt = ingest_traces(
    "powerset", root=root, path=Path("rollouts.jsonl"), source_format="chat-json"
)
assert receipt is not None
store = SQLiteTraceStore(trace_database_path(root))
import_ids = store.list_imports("powerset")
restored = read_ingested_traces(root, receipt.import_id)
assert len(restored.traces) == summary.trace_count
assert restored.issues == summary.issues
assert restored.source == summary.source
```

Python callers ingest gateway captures through the explicitly scoped runtime adapter, which uses
the same shared normalization workspace and SQLite import writer:

```python
from pathlib import Path
from exp.runtime.gateway.ingest import ingest_gateway_capture

summary, receipt = ingest_gateway_capture(
    "powerset", root=Path(".exp"), path=Path(".exp/gateway/traffic.db"), identity_id="default"
)
```

## Authorized PostHog HogQL pull

The CLI reads local evidence. An authorized Python caller may instead import
`PostHogPullRequest` and `pull_posthog_traces` from `exp.common.traces.ingest`. The request defaults to
a bounded 1,000-row query and may set another positive limit through 10,000. The caller may inject a
deterministic HTTP client; otherwise the function owns one bounded `httpx.Client`. The HTTPS host
and credential are explicit request values or resolved from the focused PostHog environment
settings. The query orders by `timestamp, uuid`, applies the same canonical converter as local
export ingestion, and returns normalized traces plus retained issues. This does not weaken the
`exp build` local-file boundary and requires separate authorization for the customer PostHog
project.
