"""Auditable deterministic record cleanup and secret redaction for prepared imports."""

from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass

from pydantic import JsonValue, TypeAdapter, ValidationError

from exp.common.core.artifacts import (
    JsonObject,
    assert_secret_free,
    canonical_json_bytes,
    redact_recorded_json,
    sha256_bytes,
    sha256_json,
)
from exp.common.traces import Trace, TraceSpan
from exp.common.traces.ingest.chat_json import CHAT_TRACE_ID_KEYS
from exp.common.traces.ingest.otlp import TraceNormalizationIssue
from exp.common.traces.ingest.streaming import NormalizedSource
from exp.common.traces.ingest.vendor_records import first_text
from exp.common.traces.ingest.vendor_trace import (
    DECLARED_TRACE_ATTRIBUTE,
    SOURCE_SPAN_ATTRIBUTE,
    SOURCE_TRACE_ATTRIBUTE,
)

PREPARATION_POLICY = "canonical-records-redaction-v3"
_IDENTITIES = TypeAdapter(tuple[str, ...])


@dataclass
class PreparationInventory:
    """Counters for one source snapshot, separate from normalized trace/span counts.

    Attributes:
        normalized: Private normalization workspace owning inventory tables.
        records: Number of decoded source records seen before cleanup.
        duplicates: Exact declared-identity records removed, never repeated actions.
        synthetic_identities: Anonymous chat/capture records assigned positional identities.
        redactions: Replaced credential fields or text occurrences across published evidence.
    """

    normalized: NormalizedSource
    records: int = 0
    duplicates: int = 0
    synthetic_identities: int = 0
    redactions: int = 0

    def __post_init__(self) -> None:
        """Keep record-sized mapping evidence in the existing private ingestion workspace."""
        self.normalized.database.executescript(
            "CREATE TABLE prepare_records(ordinal INTEGER, digest TEXT, identity TEXT, "
            "duplicate_of INTEGER, synthetic INTEGER, source_trace TEXT);"
            "CREATE INDEX prepare_record_identity ON prepare_records(identity,digest);"
            "CREATE TABLE prepare_conflicts(group_id TEXT PRIMARY KEY,declared_id TEXT);"
            "CREATE TABLE prepare_traces(payload BLOB);"
            "CREATE TABLE prepare_trace_ids(digest TEXT PRIMARY KEY);"
        )

    def record(self, payload: JsonValue, ordinal: int) -> JsonValue | None:
        """Collapse only equal records with a source-declared transport identity.

        Anonymous chat records receive positional IDs so identical conversations remain
        separate evidence. Payload digests always describe the original decoded record.
        """
        self.records += 1
        digest = sha256_json(payload)
        identity = _record_identity(self.normalized.source_format, payload)
        identity_digest = sha256_json(identity) if identity is not None else None
        previous = None
        if identity_digest is not None:
            previous = self.normalized.database.execute(
                "SELECT ordinal,source_trace FROM prepare_records WHERE identity=? AND digest=? "
                "AND duplicate_of IS NULL ORDER BY ordinal LIMIT 1",
                (identity_digest, digest),
            ).fetchone()
        synthetic = False
        if (
            previous is None
            and self.normalized.source_format == "chat-json"
            and isinstance(payload, dict)
            and isinstance(identity, str)
            and self.normalized.database.execute(
                "SELECT 1 FROM prepare_records WHERE identity=? LIMIT 1", (identity_digest,)
            ).fetchone()
        ):
            # Chat records are complete histories. Grouping two unequal
            # histories as one vendor trace would exclude both of them.
            group_id = f"prepare-conflict-{ordinal}-{digest[:20]}"
            self.normalized.database.execute(
                "INSERT INTO prepare_conflicts VALUES (?,?)", (group_id, identity)
            )
            payload = {**payload, "trace_id": group_id}
        elif previous is None and identity is None:
            source = self.normalized.source_format
            if source == "chat-json":
                if isinstance(payload, list):
                    payload = {"messages": payload}
                if isinstance(payload, dict):
                    payload = {**payload, "trace_id": f"prepare-record-{ordinal}-{digest[:20]}"}
                    synthetic = True
            elif source == "experiential" and isinstance(payload, dict):
                request = payload.get("request")
                if isinstance(request, dict):
                    payload = {
                        **payload,
                        "request": {
                            **request,
                            "request_id": f"prepare-record-{ordinal}-{digest[:20]}",
                        },
                    }
                    synthetic = True
        self.normalized.database.execute(
            "INSERT INTO prepare_records VALUES (?,?,?,?,?,?)",
            (
                ordinal,
                digest,
                identity_digest,
                previous[0] if previous else None,
                synthetic,
                previous[1] if previous else "[]",
            ),
        )
        self.synthetic_identities += int(synthetic)
        if previous is not None:
            self.duplicates += 1
            return None
        return payload

    def add_snapshot_record(
        self, identity: str, payload: bytes, *, trace_digests: tuple[str, ...] | None = None
    ) -> None:
        """Index a snapshot record, defaulting to one trace with the record's identity."""
        digest = sha256_json(identity)
        self.records += 1
        self.normalized.database.execute(
            "INSERT INTO prepare_records VALUES (?,?,?,NULL,0,?)",
            (
                self.records,
                sha256_bytes(payload),
                digest,
                _IDENTITIES.dump_json(trace_digests if trace_digests is not None else (digest,)),
            ),
        )

    def add_imported_trace(self, trace: Trace, payload: bytes) -> None:
        """Inventory one stored record and stage it with the snapshot's safe source label."""
        self.add_snapshot_record(trace.trace_id, payload, trace_digests=self._trace_ids(trace))
        identity = self.normalized.source.model_copy(update={"kind": trace.source.identity.kind})
        source = trace.source.model_copy(update={"identity": identity})
        self.normalized.add_trace(trace.model_copy(update={"source": source}).compact())

    def _trace_ids(self, trace: Trace) -> tuple[str, ...]:
        """Derive the same opaque trace links for source records and sanitized output."""
        identities = {
            sha256_json(identity)
            for span in trace.spans
            if (identity := span.attributes.get(SOURCE_TRACE_ATTRIBUTE)) is not None
        }
        if not identities and self.normalized.source_format in {"otlp", "otel-genai", "import"}:
            identities.add(sha256_json(trace.trace_id))
        return tuple(sorted(identities))

    def observe(self, ordinal: int, identities: tuple[str, ...]) -> None:
        """Map raw records through the canonical adapter's actual trace grouping identities."""
        self.normalized.database.execute(
            "UPDATE prepare_records SET source_trace=? WHERE ordinal=?",
            (_IDENTITIES.dump_json(tuple(sha256_json(item) for item in identities)), ordinal),
        )

    def sanitize(
        self,
        *,
        redact: Callable[[JsonValue], tuple[JsonValue, int]] = redact_recorded_json,
        on_accepted: Callable[[Trace, Trace], None] | None = None,
    ) -> None:
        """Replace all canonical payloads and diagnostics before any durable publication.

        Redaction that makes canonical structure invalid excludes that trace explicitly.
        Original trace and source-ID digests retain attribution without saving removed text.

        Args:
            redact: Corpus-wide policy including mandatory credential scrubbing.
            on_accepted: Optional in-memory observer of each accepted original
                and its sanitized counterpart in canonical order.
        """
        database = self.normalized.database
        self.records, self.duplicates, self.synthetic_identities = database.execute(
            "SELECT COUNT(*),COALESCE(SUM(duplicate_of IS NOT NULL),0),"
            "COALESCE(SUM(synthetic),0) FROM prepare_records"
        ).fetchone()
        for rowid, payload in database.execute(
            "SELECT rowid,payload FROM normalized ORDER BY started,trace_id"
        ):
            original = Trace.model_validate_json(payload)
            origin = original.spans[0].attributes.get(SOURCE_TRACE_ATTRIBUTE)
            if isinstance(origin, str) and origin.startswith("prepare-conflict-"):
                conflict = database.execute(
                    "SELECT declared_id FROM prepare_conflicts WHERE group_id=?", (origin,)
                ).fetchone()
                if conflict:
                    original.spans[0].attributes[DECLARED_TRACE_ATTRIBUTE] = conflict[0]
            sanitized, count = redact(original.model_dump(mode="json"))
            self.redactions += count
            try:
                trace = Trace.model_validate(sanitized)
                assert_secret_free(trace)
            except (ValueError, ValidationError):
                database.execute("DELETE FROM normalized WHERE rowid=?", (rowid,))
                self.normalized.issues.append(
                    TraceNormalizationIssue(
                        f"trace-sha256-{sha256_json(original)}",
                        "redaction prevents a valid canonical trace; review credentials in "
                        "identifiers or tool schemas and export again",
                    )
                )
                continue
            if on_accepted is not None:
                on_accepted(original, trace)
            database.execute(
                "UPDATE normalized SET payload=?,trace_id=? WHERE rowid=?",
                (trace.model_dump_json(), trace.trace_id, rowid),
            )
            attributes = tuple(span.attributes for span in trace.spans)
            declared = sorted(tool.name for tool in trace.tools)
            observed = sorted(
                {
                    name
                    for item in attributes
                    if isinstance(name := item.get("gen_ai.tool.name"), str)
                }
            )
            source_identities = self._trace_ids(original)
            database.executemany(
                "INSERT OR IGNORE INTO prepare_trace_ids VALUES (?)",
                ((identity,) for identity in source_identities),
            )
            mapping: JsonObject = {
                "trace_id": trace.trace_id,
                "original_trace_sha256": sha256_json(original),
                "canonical_trace_sha256": sha256_json(trace),
                "source_trace_id_sha256": list(source_identities),
                "span_ids": [span.span_id for span in trace.spans],
                "conversation_id": trace.conversation_id,
                "declared_tools": declared,
                "observed_tools_without_schema": [
                    name for name in observed if name not in declared
                ],
                "redactions": count,
                "failed_spans": sum(span.failure is not None for span in trace.spans),
                "tool_error_spans": sum(
                    bool(item.get("gen_ai.tool.is_error")) for item in attributes
                ),
                "redacted_tool_schemas": [
                    clean.name
                    for raw, clean in zip(original.tools, trace.tools, strict=True)
                    if raw.input_schema != clean.input_schema
                ],
                "synthetic_time_spans": sum(
                    bool(item.get("exp.source.time.synthetic")) for item in attributes
                ),
                "outcome": trace.outcome.status if trace.outcome else "unknown",
                "tool_calls_without_results": _unpaired_calls(trace),
            }
            assert_secret_free(mapping)
            database.execute(
                "INSERT INTO prepare_traces VALUES (?)", (canonical_json_bytes(mapping),)
            )
        issues = []
        for issue in self.normalized.issues:
            location, location_count = redact(issue.source_record)
            message, message_count = redact(issue.message)
            assert isinstance(location, str) and isinstance(message, str)
            self.redactions += location_count + message_count
            issues.append(TraceNormalizationIssue(location, message))
        self.normalized.issues[:] = issues
        database.commit()

    @property
    def unmapped_records(self) -> int:
        """Count source records for which the adapter emitted no trace identity."""
        return self.normalized.database.execute(
            "SELECT COUNT(*) FROM prepare_records WHERE CAST(source_trace AS TEXT)='[]'"
        ).fetchone()[0]

    def record_mapping(self) -> Iterator[JsonObject]:
        """Yield source record ordinals and digests, with exact duplicate ancestry."""
        for (
            ordinal,
            digest,
            identity,
            duplicate,
            synthetic,
            trace,
        ) in self.normalized.database.execute("SELECT * FROM prepare_records ORDER BY ordinal"):
            identities = _IDENTITIES.validate_json(trace)
            mapped = sum(
                self.normalized.database.execute(
                    "SELECT 1 FROM prepare_trace_ids WHERE digest=?", (identity,)
                ).fetchone()
                is not None
                for identity in identities
            )
            status = (
                "duplicate"
                if duplicate is not None
                else "unmapped"
                if not identities
                else "accepted"
                if mapped == len(identities)
                else "partially-excluded"
                if mapped
                else "excluded"
            )
            yield {
                "record": ordinal,
                "original_record_sha256": digest,
                "declared_identity_sha256": identity,
                "source_trace_id_sha256": list(identities),
                "mapping_status": status,
                "duplicate_of": duplicate,
                "synthetic_identity": bool(synthetic),
            }

    def trace_mapping(self) -> Iterator[bytes]:
        """Yield sanitized trace mapping and quality rows in canonical preparation order."""
        for (payload,) in self.normalized.database.execute("SELECT payload FROM prepare_traces"):
            yield payload


def tool_observations(trace: Trace) -> dict[str, TraceSpan]:
    """Index explicit result links using the original identifiers before redaction."""
    owners: dict[str, str] = {}
    for span in trace.spans:
        source = span.attributes.get(SOURCE_SPAN_ATTRIBUTE)
        if (
            isinstance(source, str)
            and span.attributes.get("gen_ai.operation.name") != "execute_tool"
            and "gen_ai.tool.name" in span.attributes
        ):
            owners[span.span_id] = source
    counts = Counter(owners.values())
    paired: dict[str, TraceSpan] = {}
    pending: dict[str, str] = {}
    for span in trace.spans:
        call_id = span.attributes.get("gen_ai.tool.call.id")
        if span.attributes.get("gen_ai.operation.name") != "execute_tool":
            if isinstance(call_id, str):
                pending[call_id] = span.span_id
            continue
        parent = pending.pop(call_id, None) if isinstance(call_id, str) else span.parent_span_id
        if not isinstance(call_id, str) and parent in owners and counts[owners[parent]] > 1:
            continue
        if parent is not None and parent not in paired:
            paired[parent] = span
    return paired


def _unpaired_calls(trace: Trace) -> int:
    """Count action requests lacking an observed result under the canonical pairing rules."""
    paired = tool_observations(trace)
    return sum(
        "gen_ai.tool.name" in span.attributes
        and span.attributes.get("gen_ai.operation.name") != "execute_tool"
        and span.span_id not in paired
        for span in trace.spans
    )


def _record_identity(source: str, payload: JsonValue) -> JsonValue | None:
    """Read only explicit source identities; payload equality alone is never identity."""
    if not isinstance(payload, dict):
        return None
    if source == "chat-json":
        return first_text(payload, CHAT_TRACE_ID_KEYS)
    if source in {"otlp", "otel-genai", "phoenix"} and isinstance(
        resources := payload.get("resourceSpans"), list
    ):
        if len(resources) == 1 and isinstance(resource := resources[0], dict):
            scopes = resource.get("scopeSpans")
            if (
                isinstance(scopes, list)
                and len(scopes) == 1
                and isinstance(scope := scopes[0], dict)
            ):
                spans = scope.get("spans")
                if isinstance(spans, list) and len(spans) == 1:
                    return _record_identity("otel-genai", spans[0])
        return None
    if source == "phoenix" and isinstance(context := payload.get("context"), dict):
        nested = _record_identity("otel-genai", context)
        if nested is not None:
            return nested
    if source == "experiential":
        request = payload.get("request")
        identity = request.get("request_id") if isinstance(request, dict) else None
        return identity if isinstance(identity, str) and identity else None
    keys = {
        "posthog": ("uuid",),
        "langfuse": ("id",),
        "langsmith": ("id",),
        "braintrust": ("id", "span_id"),
        "mastra": ("spanId", "span_id", "id"),
        "phoenix": ("span_id", "context.span_id", "spanId"),
        "otel-genai": ("spanId", "span_id"),
        "otlp": ("spanId", "span_id"),
    }.get(source, ())
    for key in keys:
        identity = payload.get(key)
        if isinstance(identity, str) and identity:
            # Span IDs are only unique inside their declared trace namespace.
            trace = payload.get("traceId", payload.get("trace_id"))
            return [trace, identity]
    return None
