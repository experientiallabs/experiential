"""Portable, private evaluation evidence and bounded JSON ingestion."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import Field, JsonValue, StrictBool, StrictInt, StringConstraints, model_validator

from exp.common.core.artifacts import (
    ContractModel,
    JsonObject,
    Sha256,
    assert_secret_free,
    canonical_json_bytes,
    sha256_json,
)
from exp.common.traces.ingest.json_strict import reject_duplicate_json_keys
from exp.eval.contracts import StopReason
from exp.eval.export import RolloutArtifact

type Identifier = Annotated[str, StringConstraints(pattern=r"^\S(?:.*\S)?$", max_length=512)]
# Check names are rubric text. The enclosing file and record limits bound
# their size independently of the identifiers used to address rollouts.
type CheckText = Annotated[str, StringConstraints(pattern=r"(?s)^\S(?:.*\S)?$")]
type Money = Annotated[float, Field(strict=True, ge=0, allow_inf_nan=False)]
type Reward = Annotated[float, Field(strict=True, ge=0, le=1, allow_inf_nan=False)]
type EvidenceKind = Literal["answer", "messages", "tools", "state"]
MAX_RECORD_BYTES = 8 * 1024 * 1024
MAX_BATCH_BYTES = 128 * 1024 * 1024
MAX_RECORDS = 10_000


def _number(value: str) -> float:
    """Reject non-finite JSON numbers, including overflowed exponents."""
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Use finite JSON numbers.")
    return number


def decode_json(data: bytes, *, rollout_batch: bool = False) -> JsonValue:
    """Decode bounded UTF-8 JSON with distinct keys, without disclosing input on failure."""
    if len(data) > MAX_BATCH_BYTES:
        raise ValueError("JSON batch exceeds 128 MiB. Split the input.")
    if len(data) > MAX_RECORD_BYTES and not (rollout_batch and data.lstrip().startswith(b"[")):
        raise ValueError("JSON record exceeds 8 MiB. Split the input.")
    return _decode_document(data, rollout_batch=rollout_batch)


def decode_judgment(data: bytes) -> JsonValue:
    """Read verdicts and assessments under the same bound as the published judgment file."""
    if len(data) > MAX_BATCH_BYTES:
        raise ValueError("Judgment exceeds 128 MiB. Split the rubric.")
    return _decode_document(data, rollout_batch=False)


def _decode_document(data: bytes, *, rollout_batch: bool) -> JsonValue:
    """Apply strict decoding after the caller has checked its document size limit."""
    try:
        value: JsonValue = json.loads(
            data.decode("utf-8"),
            object_pairs_hook=reject_duplicate_json_keys,
            parse_float=_number,
            parse_constant=_number,
        )
        if rollout_batch and isinstance(value, list):
            # Validate the original records before projecting an exported trial
            # onto the smaller set of fields needed for offline grading.
            oversized = any(len(canonical_json_bytes(row)) > MAX_RECORD_BYTES for row in value)
        else:
            canonical_json_bytes(value)
            oversized = False
    except (ValueError, RecursionError):
        raise ValueError("Supply valid UTF-8 JSON with unique keys and finite numbers.") from None
    if oversized:
        raise ValueError("JSON record exceeds 8 MiB. Split the input.")
    return value


def read_input(path: Path, limit: int = MAX_RECORD_BYTES) -> bytes:
    """Read one bounded regular file without treating input as executable code."""
    if not path.is_file():
        raise ValueError(f"Expected a regular input file at {path}.")
    with path.open("rb") as handle:
        data = handle.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"Input exceeds {limit} bytes. Split the file.")
    return data


class Finding(ContractModel):
    """Verdict for one check.

    Attributes:
        met: True or false when judged, null when unavailable.
        reason: Optional explanation or reason for abstaining.
        evidence: Zero-based indices into the recorded messages.
    """

    met: StrictBool | None
    reason: str | None = Field(default=None, max_length=4000)
    evidence: tuple[StrictInt, ...] = ()


class Verdicts(ContractModel):
    """Complete output of a check evaluator.

    Attributes:
        checks: Check IDs mapped to their individual findings.
        overall: Required for a score if all checks are supporting.
    """

    checks: dict[CheckText, Finding] = Field(min_length=1)
    overall: StrictBool | None = None


class RecordedVerdicts(Verdicts):
    """Original per-check findings supplied by a trusted evidence producer.

    Attributes:
        rubric_sha256: Exact effective rubric identity.
        rollout_sha256: Digest of the evidence excluding these findings.
        grader_revision: Identity of the original grader.
    """

    rubric_sha256: Sha256
    rollout_sha256: Sha256
    grader_revision: Identifier


class RolloutTooLarge(ValueError):
    """A single trial cannot fit in the retained rollout record."""


class RecordedRollout(ContractModel):
    """An observed trajectory or a content-free attempt receipt.

    Attributes:
        rollout_id: Unique identity in the batch.
        task_id: Task identity when known.
        task_revision: Exact task content digest when available.
        model: Candidate alias, absent for unattributed external attempts.
        repeat: Zero-based repeat within a task and candidate.
        messages: Ordered visible conversation, including observed tool turns.
        final_answer: Separate final text when it is not the last assistant message.
        state: Optional observed state, never synthesized from private setup.
        unavailable: Evidence kinds withheld, truncated or redacted.
        stop_reason: Original terminal reason when supplied.
        status: Completion, unscored attempt or infrastructure error.
        error_code: Content-free failure reason for an unsuccessful attempt.
        reward: Original verifier reward, independent of subsequent judgments.
        passed: Original verifier pass flag if reported.
        usage: Observed nonnegative token counts, absent when unmeasured.
        cost_usd: Original trial cost if measured.
        latency_seconds: Observed wall time, absent when unmeasured.
        verdicts: Optional original findings bound to this record and a rubric.
    """

    rollout_id: Identifier
    task_id: Identifier | None = None
    task_revision: Sha256 | None = None
    model: Identifier | None = None
    repeat: int = Field(default=0, ge=0, strict=True)
    messages: tuple[JsonObject, ...] = Field(default=(), repr=False, max_length=8192)
    final_answer: str | None = Field(default=None, repr=False)
    state: JsonObject | None = Field(default=None, repr=False)
    unavailable: tuple[EvidenceKind, ...] = ()
    stop_reason: Identifier | None = None
    status: Literal["completed", "unscored", "error"] = "completed"
    error_code: Identifier | None = None
    reward: Reward | None = None
    passed: StrictBool | None = None
    usage: dict[Identifier, Annotated[int, Field(ge=0, strict=True)]] | None = None
    cost_usd: Money | None = None
    latency_seconds: float | None = Field(default=None, ge=0, strict=True, allow_inf_nan=False)
    verdicts: RecordedVerdicts | None = Field(default=None, repr=False)

    @property
    def digest(self) -> Sha256:
        """Identify only the original evidence, independently of subsequent assessments."""
        return sha256_json(self.model_dump(mode="json", exclude={"verdicts"}))

    @property
    def answer(self) -> str | None:
        """Find an explicit final answer or the final assistant text, never earlier replies."""
        if self.final_answer is not None:
            return self.final_answer
        if self.messages and "messages" not in self.unavailable:
            last = self.messages[-1]
            if last.get("role") == "assistant" and not last.get("tool_calls"):
                text = last.get("content")
                if isinstance(text, str):
                    return text
        return None

    @model_validator(mode="after")
    def _validate_record(self) -> Self:
        """Check receipt consistency, chronological tool linkage and evidence identity."""
        if self.status != "completed" and (self.reward is not None or self.passed is not None):
            raise ValueError("An unsuccessful attempt cannot carry a score.")
        if self.status == "error" and not self.error_code:
            raise ValueError("Supply an error code for a failed attempt.")
        if self.status == "error" and self.verdicts:
            raise ValueError("Failed trials cannot carry recorded judgments.")
        pending: set[str] = set()
        seen: set[str] = set()
        for message in self.messages:
            role = message.get("role")
            if role not in ("system", "developer", "user", "assistant", "tool"):
                raise ValueError("Supply ordered chat messages with recognized roles.")
            if pending and role != "tool" and "tools" not in self.unavailable:
                raise ValueError("Finish each set of tool observations before advancing.")
            if role == "tool":
                link = message.get("tool_call_id")
                if not isinstance(link, str) or link not in pending:
                    raise ValueError("Link every tool response to an earlier unique call ID.")
                pending.remove(link)
            if "tool_calls" in message and message["tool_calls"] is not None:
                calls = message["tool_calls"]
                if role != "assistant" or not isinstance(calls, list):
                    raise ValueError("Tool calls require an assistant message and an array.")
                for call in calls:
                    if not isinstance(call, dict):
                        raise ValueError("Expected a tool call object.")
                    key = call.get("id")
                    function = call.get("function")
                    if (
                        not isinstance(key, str)
                        or not key
                        or key in seen
                        or not isinstance(function, dict)
                        or not isinstance(function.get("name"), str)
                        or not function["name"]
                    ):
                        raise ValueError("Use distinct tool IDs and named functions.")
                    pending.add(key)
                    seen.add(key)
        if pending and "tools" not in self.unavailable:
            raise ValueError("Supply the missing tool results or mark tools unavailable.")
        if self.verdicts and self.verdicts.rollout_sha256 != self.digest:
            raise ValueError("Recorded findings belong to different evidence.")
        if len(canonical_json_bytes(self)) > MAX_RECORD_BYTES:
            raise RolloutTooLarge("Reduce the rollout size to at most 8 MiB.")
        assert_secret_free(self)
        return self


def _read_attempt(row: JsonValue) -> RecordedRollout:
    """Accept either public evaluation export, preserving omissions in prepared trials."""
    if not isinstance(row, dict) or "candidate" not in row:
        return RecordedRollout.model_validate(row)
    attempt = RolloutArtifact.model_validate(row)
    completed = attempt.stop_reason == StopReason.COMPLETED
    action = attempt.final_output
    answer = action.content if completed and action and not action.tool_calls else None
    return RecordedRollout(
        rollout_id=attempt.rollout_id,
        task_id=attempt.task_id,
        model=attempt.candidate.model_id,
        repeat=attempt.repeat,
        final_answer=answer,
        unavailable=("messages", "tools", "state"),
        stop_reason=attempt.stop_reason.value,
        status="error" if attempt.error else "completed" if completed else "unscored",
        error_code=attempt.error.code.value if attempt.error else None,
        cost_usd=attempt.cost_usd,
    )


def read_rollouts(path: Path) -> tuple[RecordedRollout, ...]:
    """Read a single JSON record, a JSON array, or an ordered JSONL batch.

    Args:
        path: Private evidence file. JSONL uses one record per line.

    Raises:
        ValueError: Invalid, empty, duplicate, credential-bearing or excessive evidence.
        OSError: The input could not be read.
    """
    data = read_input(path, MAX_BATCH_BYTES)
    if path.suffix.lower() == ".jsonl":
        lines = [line for line in data.splitlines() if line.strip()]
        if len(lines) > MAX_RECORDS:
            raise ValueError("Split the input into batches of at most 10000 rollouts.")
        rows = [decode_json(line) for line in lines]
    else:
        raw = decode_json(data, rollout_batch=True)
        rows = raw if isinstance(raw, list) else [raw]
    if not 1 <= len(rows) <= MAX_RECORDS:
        raise ValueError("Supply between 1 and 10000 rollouts.")
    records = tuple(_read_attempt(row) for row in rows)
    if len({item.rollout_id for item in records}) != len(records):
        raise ValueError("Use a distinct rollout_id for each attempt.")
    return records
