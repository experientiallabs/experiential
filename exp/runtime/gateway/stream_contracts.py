"""Provider-neutral stream outcome contracts: usage, events, and failures.

Split from :mod:`exp.runtime.gateway.contracts` for the module line budget;
that module re-exports every name here, so import paths are unchanged.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Literal

from pydantic import Field, PrivateAttr, TypeAdapter, model_validator

from exp.common.core.artifacts import ContractModel, JsonObject
from exp.common.models.catalog_prices import MAXIMUM_UNIT_VARIANT_CHARACTERS, BilledUnitKind
from exp.common.models.model import MAXIMUM_TOOL_CALL_ID_CHARACTERS, ToolCall

ByteValue = Annotated[int, Field(strict=True, ge=0, le=255)]
"""One byte from a provider token representation."""

LogProbability = Annotated[float, Field(strict=True, allow_inf_nan=False)]
"""One finite natural-log probability."""


class LogprobCandidate(ContractModel):
    """One alternate token and its provider probability.

    Attributes:
        token: Provider token text, never normalized.
        logprob: Finite natural-log probability.
        bytes: Provider bytes, or None when omitted or null.
    """

    token: str
    logprob: LogProbability
    bytes: tuple[ByteValue, ...] | None = None


class TokenLogprob(LogprobCandidate):
    """The selected token probability and bounded alternate candidates.

    Attributes:
        top_logprobs: Ordered alternatives, including an explicitly empty tuple.
    """

    top_logprobs: tuple[LogprobCandidate, ...] = Field(max_length=20)


class ChoiceLogprobs(ContractModel):
    """Probability records for one Chat choice.

    Attributes:
        content: Content records; None differs from an observed empty sequence.
        refusal: Refusal records; None differs from an observed empty sequence.
    """

    content: tuple[TokenLogprob, ...] | None = None
    refusal: tuple[TokenLogprob, ...] | None = None


class ChoiceLogprobsDelta(ContractModel):
    """One ordered probability observation scoped to a Chat choice.

    Attributes:
        choice_index: The provider choice index.
        logprobs: Observed channels, or None for a null observation.
    """

    choice_index: int = Field(strict=True, ge=0, le=2**32 - 1)
    logprobs: ChoiceLogprobs | None


class BilledUnits(ContractModel):
    """Non-token units one attempt consumed or produced, priced by a unit card.

    ``quantity_milli`` counts thousandths of a unit so fractional seconds of
    audio or video stay exact integers (12.5 s is ``12_500``); characters and
    images are whole units times 1000. ``variant`` selects the priced SKU on
    the deployment's :class:`~exp.common.models.catalog_prices.GatewayUnitPrices`
    (``""`` for the flat rate).

    ``input_quantity_milli`` is a second leg of the same kind for a provider
    that bills what the request consumed beside what it produced (an xAI image
    edit's source images), priced at the card's ``input_rates``; None on every
    attempt without one.

    Attributes:
        kind: What one billed unit measures.
        variant: The priced SKU on the deployment's unit card.
        quantity_milli: Thousandths of a unit consumed or produced.
        input_quantity_milli: Thousandths of a consumed unit billed at the
            card's input rate, or None when the attempt bills none.
    """

    kind: BilledUnitKind
    variant: str = Field(default="", max_length=MAXIMUM_UNIT_VARIANT_CHARACTERS)
    quantity_milli: int = Field(ge=0)
    input_quantity_milli: int | None = Field(default=None, ge=0)


class GatewayUsage(ContractModel):
    """Normalized token counts and invoked tool names from one provider attempt.

    Cached-input, cache-write, and reasoning counts are disjoint subsets of
    the total input and output counts when present. They identify differently
    priced portions of those totals and must not be added a second time by
    callers. ``cache_creation_input_tokens`` is the provider cache-write
    surcharge leg; it is disjoint from ``cached_input_tokens`` inside
    ``input_tokens``, so ``fresh = input - cached - cache_creation``.

    A terminal event may carry partial token totals, only ``tool_names``, or
    only ``billed_units`` (a per-character or per-second media call).
    Missing totals remain unknown, never zero. Live usage events require both
    totals; terminal accounting retains an observed leg without pricing the
    missing leg or treating a partial report as a final meter.

    ``web_search_requests`` and ``tool_search_requests`` ride along with either shape but never
    make usage on their own: a count with neither token totals nor tool names is still rejected.

    Attributes:
        input_tokens: Total input tokens, or None when unreported.
        output_tokens: Total output tokens, or None when unreported.
        cached_input_tokens: Cache-read subset of the input.
        cache_creation_input_tokens: Cache-write subset of the input.
        cache_creation_1h_input_tokens: One-hour subset of the cache writes.
        cache_creation_12h_input_tokens: OpenAI 12-hour subset of the cache writes,
            disjoint from the one-hour subset, or None when no split was reported.
        reasoning_tokens: Reasoning subset of the output.
        image_output_tokens: Generated-image subset of the output (Gemini's IMAGE
            modality count, OpenRouter's ``image_tokens``), or None when unreported.
        image_input_tokens: Image-modality subset of the input (OpenAI Images'
            ``input_tokens_details.image_tokens``: an edit's source images), or
            None when the provider reported no input breakdown; a reported 0 is 0.
        tool_names: Invoked tool names in first-use order.
        web_search_requests: Gateway-executed web searches billed to the attempt.
        web_search_results: Results those searches returned (each billed by the
            vendor as one contents page), or None when the settlement named none.
        web_search_cost_nano_usd: The search vendor's own reported cost for those
            searches in whole nano-USD, or None when it reported none.
        provider_reported_cost_nano_usd: What the model provider itself reported
            charging for this attempt in whole nano-USD, rounded up, or None when it
            reported none. Only OpenRouter reports one (its ``usage.cost`` on a
            non-BYOK answer); every other provider leaves it None.
        tool_search_requests: Gateway-executed tool-search rounds billed to the attempt.
        provider_web_search_calls: Web searches the PROVIDER ran inside this attempt and
            bills per call (OpenAI Responses ``web_search_call`` search actions), or None
            when it reported none. Priced at the lane card's
            ``web_search_call_nano_usd``; distinct from ``web_search_requests``.
        billed_units: Media units priced by the deployment's unit card (characters,
            audio or video seconds, images), beside or instead of tokens; None on
            every token-priced attempt.
    """

    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    cached_input_tokens: int | None = Field(default=None, ge=0)
    cache_creation_input_tokens: int | None = Field(default=None, ge=0)
    cache_creation_1h_input_tokens: int | None = Field(default=None, ge=0)
    cache_creation_12h_input_tokens: int | None = Field(default=None, ge=0)
    reasoning_tokens: int | None = Field(default=None, ge=0)
    image_output_tokens: int | None = Field(default=None, ge=0)
    image_input_tokens: int | None = Field(default=None, ge=0)
    tool_names: tuple[str, ...] = ()
    web_search_requests: int = Field(default=0, ge=0)
    web_search_results: int | None = Field(default=None, ge=0)
    web_search_cost_nano_usd: int | None = Field(default=None, ge=0)
    provider_reported_cost_nano_usd: int | None = Field(default=None, ge=0)
    tool_search_requests: int = Field(default=0, ge=0)
    provider_web_search_calls: int | None = Field(default=None, ge=0)
    billed_units: BilledUnits | None = None

    @model_validator(mode="after")
    def _require_complete_tokens_or_tool_names(self) -> GatewayUsage:
        """Require observed tokens or tools and validate available covering totals.

        Returns:
            This validated token or tool-only usage record.

        Raises:
            ValueError: No token, billed unit, or tool was observed, or a subset
                contradicts its total.
        """
        totals = (self.input_tokens, self.output_tokens)
        if totals == (None, None) and not self.tool_names and self.billed_units is None:
            raise ValueError("usage requires token totals, billed units, or invoked tool names")
        if self.cache_creation_1h_input_tokens is not None and (
            self.cache_creation_input_tokens is None
            or self.cache_creation_1h_input_tokens > self.cache_creation_input_tokens
        ):
            raise ValueError("1-hour cache writes require a covering cache-creation total")
        if self.cache_creation_12h_input_tokens is not None and (
            self.cache_creation_input_tokens is None
            or self.cache_creation_12h_input_tokens + (self.cache_creation_1h_input_tokens or 0)
            > self.cache_creation_input_tokens
        ):
            raise ValueError("12-hour cache writes require a covering cache-creation total")
        if self.image_output_tokens is not None and (
            self.output_tokens is None or self.image_output_tokens > self.output_tokens
        ):
            raise ValueError("image output tokens require a covering output total")
        if self.image_input_tokens is not None and (
            self.input_tokens is None or self.image_input_tokens > self.input_tokens
        ):
            raise ValueError("image input tokens require a covering input total")
        return self

    @property
    def has_token_counts(self) -> bool:
        """Return whether both provider token totals are known."""
        return self.input_tokens is not None and self.output_tokens is not None


class GatewayEventKind(StrEnum):
    """Provider-neutral semantic and terminal stream event categories."""

    TEXT_DELTA = "text_delta"
    REFUSAL_DELTA = "refusal_delta"
    CHOICE_LOGPROBS_DELTA = "choice_logprobs_delta"
    PROVIDER_RESPONSES_LOGPROBS = "provider_responses_logprobs"
    REASONING_SUMMARY_DELTA = "reasoning_summary_delta"
    THINKING_DELTA = "thinking_delta"
    THINKING_SIGNATURE = "thinking_signature"
    REDACTED_THINKING = "redacted_thinking"
    ENCRYPTED_REASONING = "encrypted_reasoning"
    TOOL_CALL_STARTED = "tool_call_started"
    TOOL_ARGUMENTS_DELTA = "tool_arguments_delta"
    TOOL_CALL_COMPLETED = "tool_call_completed"
    USAGE = "usage"
    COMPLETED = "completed"
    INCOMPLETE = "incomplete"
    FAILED = "failed"


class GatewayEvent(ContractModel):
    """One ordered provider-neutral stream event, including raw tool fragments.

    Attributes:
        choice_logprobs_delta: Optional typed Chat token probabilities for this event.
        responses_output_index: Optional nonnegative Responses output-item index.
        responses_item_id: Optional nonempty Responses item identity, at most 256 characters.
        responses_content_index: Optional nonnegative index within one output item.
        responses_logprobs_phase: Optional delta or completion phase for native probability records.
        responses_logprobs_records: Optional ordered native probability objects, preserving content.
        kind: Stream event type that determines which payload fields are valid.
        sequence_number: Order of this event in the stream. At least 0.
        text_delta: Text added by this event.
        reasoning_summary_output_index: Position of the reasoning item in the output. At least 0.
        reasoning_summary_index: Position of the summary part within the reasoning item. At least
            0.
        reasoning_item_id: Identifier of the provider reasoning item. Minimum length 1, maximum
            length 256.
        reasoning_block_index: Provider content-block (or output-item) index grouping reasoning
            events.
        thinking_signature: Signature to retain with the thinking block.
        redacted_thinking_data: Opaque data carried by a redacted thinking block.
        encrypted_content: Encrypted reasoning data returned by the provider.
        tool_call_index: Position of the tool call in the assistant turn. At least 0.
        tool_call_id: Identifier joining a tool call to its result. Minimum length 1.
        tool_name: Name of the invoked tool. Minimum length 1, maximum length 256.
        raw_arguments_delta: Incremental tool argument text before JSON parsing.
        tool_call: Completed tool invocation carried by the event.
        usage: Token usage reported for the operation.
        failure: Failure evidence for an unsuccessful operation.
        usage_incomplete_due_to_disconnect: Trusted evidence of caller loss after dispatch but
            before an observed provider terminal. Observed usage remains evidence, not a claim that
            the provider's bill is complete. Hosted ledgers retain unresolved exposure for later
            resolution; the local monthly budget uses the full reserved bound as an unknown-cost
            estimate. Neither policy treats the partial meter as a final provider bill. This marker
            never joins public serialized events or replay identity.
        usage_unreported_truncation: Trusted evidence that a capped request's budget truncation
            arrived without a usage meter. The provider generated the whole output budget yet sent
            no usage report (a usage-less ``stop`` the data plane read as ``length``), so the meter
            is estimated at no less than that budget rather than settled as unknown. This marker
            never joins public serialized events or replay identity.
        usage_estimated: The usage is the gateway's own tokenizer estimate of an unreported meter.
            Set only by the accounting registry, after a dispatched, opened attempt lost its caller
            before the provider's final meter, or truncated at its output budget without one: the
            prompt count and the generated text observed replace the legs the provider never
            reported, so the work the provider billed settles at its estimated cost instead of an
            unknown one. Observed legs are kept; never a public field.
        decision_provider_rejected: Internal decision settlement evidence that an HTTP rejection
            preceded execution. False leaves unmetered decision work financially unresolved. This
            is not provider token usage and never joins serialized events or replay identity.
    """

    kind: GatewayEventKind
    sequence_number: int = Field(ge=0)
    _accounting_recovery: bool = PrivateAttr(default=False)
    _accounting_release_reservation: bool = PrivateAttr(default=False)
    _attempt_stream_opened: bool | None = PrivateAttr(default=None)
    _attempt_paid_prework: bool | None = PrivateAttr(default=None)
    text_delta: str | None = None
    reasoning_summary_output_index: int | None = Field(default=None, ge=0)
    reasoning_summary_index: int | None = Field(default=None, ge=0)
    reasoning_item_id: str | None = Field(default=None, min_length=1, max_length=256)
    reasoning_block_index: int | None = Field(default=None, ge=0)
    thinking_signature: str | None = None
    redacted_thinking_data: str | None = None
    encrypted_content: str | None = None
    tool_call_index: int | None = Field(default=None, ge=0)
    tool_call_id: str | None = Field(
        default=None, min_length=1, max_length=MAXIMUM_TOOL_CALL_ID_CHARACTERS
    )
    tool_name: str | None = Field(default=None, min_length=1, max_length=256)
    raw_arguments_delta: str | None = None
    tool_call: ToolCall | None = None
    usage: GatewayUsage | None = None
    failure: GatewayFailure | None = None
    choice_logprobs_delta: ChoiceLogprobsDelta | None = None
    usage_incomplete_due_to_disconnect: bool = Field(default=False, exclude=True, strict=True)
    usage_unreported_truncation: bool = Field(default=False, exclude=True, strict=True)
    usage_estimated: bool = Field(default=False, exclude=True, strict=True)
    decision_provider_rejected: bool = Field(default=False, exclude=True, strict=True)

    responses_output_index: int | None = Field(default=None, ge=0, alias="output_index")
    responses_item_id: str | None = Field(
        default=None, min_length=1, max_length=256, alias="item_id"
    )
    responses_content_index: int | None = Field(default=None, ge=0, alias="content_index")
    responses_logprobs_phase: (
        Literal["delta", "text_done", "content_part_done", "item_done", "terminal"] | None
    ) = Field(default=None, alias="phase")
    responses_logprobs_records: tuple[JsonObject, ...] | None = Field(default=None, alias="records")

    @property
    def attempt_stream_opened(self) -> bool | None:
        """Whether a provider stream opened; this does not classify HTTP error responses."""
        return self._attempt_stream_opened

    @property
    def attempt_paid_prework(self) -> bool | None:
        """Whether the admitted request may have paid prework, independent of its meter."""
        return self._attempt_paid_prework

    def with_attempt_observation(self, *, stream_opened: bool, paid_prework: bool) -> GatewayEvent:
        """Attach execution facts privately without deciding a host's billing policy."""
        event = self.model_copy()
        event._attempt_stream_opened = stream_opened
        event._attempt_paid_prework = paid_prework
        return event

    @property
    def accounting_recovery(self) -> bool:
        """Whether trusted local cleanup created this provisional, unmetered terminal."""
        return self._accounting_recovery

    @property
    def accounting_release_reservation(self) -> bool:
        """Whether trusted recovery explicitly waives the customer charge, not provider usage."""
        return self._accounting_recovery and self._accounting_release_reservation

    @classmethod
    def for_accounting_recovery(
        cls, *, failure: GatewayFailure, release_reservation: bool = False
    ) -> GatewayEvent:
        """Mark an internal unknown-liability write without accepting provenance from JSON.

        The private attribute is absent from both the serialized event and its
        input fields. Only recovery callers use this constructor; ordinary
        provider terminal observations never acquire this capability.

        Args:
            failure: The locally inferred delivery outcome, without a provider meter.
            release_reservation: Explicit customer waiver required by the recovery policy.
                Provider usage stays unknown and a late exact meter cannot revoke the waiver.
        """
        event = cls(kind=GatewayEventKind.FAILED, sequence_number=0, failure=failure)
        event._accounting_recovery = True
        event._accounting_release_reservation = release_reservation
        return event

    @model_validator(mode="after")
    def _require_event_payload(self) -> GatewayEvent:
        """Require each event kind to carry its one relevant payload.

        Returns:
            The validated stream event.

        Raises:
            ValueError: The selected event kind lacks its required payload.
        """
        if self.usage_incomplete_due_to_disconnect and (
            self.kind is not GatewayEventKind.FAILED
            or self.failure is None
            or self.failure.failure_class is not GatewayFailureClass.CANCELLED
        ):
            raise ValueError("incomplete disconnect usage requires a cancelled terminal")
        if self.usage_unreported_truncation and self.kind is not GatewayEventKind.INCOMPLETE:
            raise ValueError("an unreported truncation requires an incomplete terminal")
        if self.usage_estimated and (
            not (self.usage_incomplete_due_to_disconnect or self.usage_unreported_truncation)
            or self.usage is None
            or not self.usage.has_token_counts
        ):
            raise ValueError("estimated usage requires an unreported meter with both token totals")
        if self.kind in {GatewayEventKind.TEXT_DELTA, GatewayEventKind.REFUSAL_DELTA}:
            if self.text_delta is None:
                raise ValueError("text and refusal deltas require text_delta")
        elif self.kind == GatewayEventKind.CHOICE_LOGPROBS_DELTA:
            if self.choice_logprobs_delta is None:
                raise ValueError("choice logprobs deltas require their payload")
        elif self.kind == GatewayEventKind.PROVIDER_RESPONSES_LOGPROBS:
            if (
                self.responses_output_index is None
                or self.responses_item_id is None
                or self.responses_content_index is None
                or self.responses_logprobs_phase is None
                or "responses_logprobs_records" not in self.model_fields_set
            ):
                raise ValueError(
                    "Responses probability events require identity, phase, and records"
                )
            if self.responses_logprobs_records is None and self.responses_logprobs_phase in {
                "delta",
                "text_done",
            }:
                raise ValueError("Responses delta and text-done probabilities require arrays")
            _validate_responses_probability_records(
                self.responses_logprobs_records, self.responses_logprobs_phase
            )
        elif self.kind == GatewayEventKind.REASONING_SUMMARY_DELTA:
            if (
                self.text_delta is None
                or self.reasoning_summary_output_index is None
                or self.reasoning_summary_index is None
                or self.reasoning_item_id is None
            ):
                raise ValueError("reasoning summary deltas require item, output, summary, and text")
        elif self.kind == GatewayEventKind.THINKING_DELTA:
            if self.text_delta is None or self.reasoning_block_index is None:
                raise ValueError("thinking deltas require block index and text")
        elif self.kind == GatewayEventKind.THINKING_SIGNATURE:
            if self.thinking_signature is None or self.reasoning_block_index is None:
                raise ValueError("thinking signatures require block index and signature")
        elif self.kind == GatewayEventKind.REDACTED_THINKING:
            if self.redacted_thinking_data is None or self.reasoning_block_index is None:
                raise ValueError("redacted thinking requires block index and data")
        elif self.kind == GatewayEventKind.ENCRYPTED_REASONING:
            if (
                self.encrypted_content is None
                or self.reasoning_block_index is None
                or self.reasoning_item_id is None
            ):
                raise ValueError("encrypted reasoning requires item, block index, and content")
        elif self.kind == GatewayEventKind.TOOL_CALL_STARTED:
            if self.tool_call_index is None or self.tool_call_id is None or self.tool_name is None:
                raise ValueError("tool-call start requires index, ID, and name")
        elif self.kind == GatewayEventKind.TOOL_ARGUMENTS_DELTA:
            if self.tool_call_index is None or self.raw_arguments_delta is None:
                raise ValueError("tool argument delta requires index and raw fragment")
        elif self.kind == GatewayEventKind.TOOL_CALL_COMPLETED and self.tool_call is None:
            raise ValueError("tool-call completion requires the complete tool call")
        elif self.kind == GatewayEventKind.USAGE:
            if self.usage is None or not self.usage.has_token_counts:
                raise ValueError("usage event requires complete normalized token usage")
        elif self.kind == GatewayEventKind.FAILED and self.failure is None:
            raise ValueError("failed event requires a normalized failure")
        return self


class GatewayFailureClass(StrEnum):
    """Stable failure classes shared by provider execution and the public protocol."""

    INVALID_REQUEST = "invalid_request"
    UNSUPPORTED_CAPABILITY = "unsupported_capability"
    AUTHENTICATION = "authentication"
    AUTHORIZATION = "authorization"
    QUOTA_EXCEEDED = "quota_exceeded"
    THROTTLED = "throttled"
    TRANSPORT = "transport"
    TIMEOUT = "timeout"
    PROVIDER_AUTHENTICATION = "provider_authentication"
    PROVIDER_NOT_FOUND = "provider_not_found"
    # The provider ACCOUNT cannot pay for the request (trial quota exhausted,
    # billing not enabled): operator-actionable deadness that fails over in
    # every mode. Distinct from QUOTA_EXCEEDED, the CALLER's gateway credit.
    PROVIDER_QUOTA = "provider_quota"
    REFUSAL = "refusal"
    # The provider closed the turn as complete and delivered nothing the caller
    # can receive (an OpenAI empty assistant message; a reasoning-only turn on a
    # rung whose reasoning the gateway strips). The model's answer to the
    # request content, like REFUSAL: never a deployment-circuit failure, and a
    # 400 the SDKs do not auto-retry.
    EMPTY_COMPLETION = "empty_completion"
    MALFORMED_RESPONSE = "malformed_response"
    PROVIDER_INTERNAL = "provider_internal"
    CANCELLED = "cancelled"
    GUARDRAIL = "guardrail"
    INTERNAL = "internal"
    # A transient control-plane condition (a rolling deploy building the
    # authorized catalog revision) that the caller should simply retry. Unlike
    # INTERNAL it is not a bug signal and does not page; unlike a provider class
    # it never opens a deployment circuit.
    UNAVAILABLE = "unavailable"


class GatewayRefusalReason(StrEnum):
    """The bounded category of a provider refusal, mirroring the native ``RefusalReason``.

    A refusal answer names WHICH policy declined the content as a closed
    vocabulary, so a client can branch on it and the control plane can count
    refusals by reason without parsing the free-form provider detail. The
    caller never sees the provider's own prose, only the fixed category.
    """

    CYBER_POLICY = "cyber_policy"
    CBRN = "cbrn"
    CONTENT_POLICY = "content_policy"
    RECITATION = "recitation"
    DATA_INSPECTION = "data_inspection"
    UNSPECIFIED = "unspecified"


class GatewayCapacityReason(StrEnum):
    """Which limit refused a ``lane_saturated`` 429, as a closed vocabulary.

    The caller's answer is the same "at capacity" sentence whatever bound
    refused it; this category rides the failure to the host ledger so an
    operator reads which limit was hit (a fleet-wide lane cap, a worker bound,
    a rate window) without reconstructing it from counters. Never public.
    """

    FLEET_CONCURRENCY = "fleet_concurrency"
    FLEET_RATE = "fleet_rate"
    LANE_SHARE = "lane_share"
    PRIORITY_CEILING = "priority_ceiling"
    DEFAULT_BOUND = "default_bound"
    WORKER_BOUND = "worker_bound"
    RATE_WINDOW = "rate_window"
    FAIR_SHARE = "fair_share"
    UNSPECIFIED = "unspecified"


class GatewayHeaderTimeout(StrEnum):
    """Deadline responsible for ending the response header wait.

    Which bound ended a dial waiting for response headers, mirroring the
    native ``HeaderTimeout``.

    ``allowance``: the rung's own first-byte allowance expired, a hung-lane
    strike. ``budget``: the request's shared pre-first-byte budget (or its
    deadline) expired first, so a fallback dialed late is not blamed.
    """

    ALLOWANCE = "allowance"
    BUDGET = "budget"


class GatewayFailure(ContractModel):
    """Sanitized failure with retry and failover eligibility already classified.

    Attributes:
        tenant_origin: The failure came from a customer-addressed origin. Its
            class and message settle as they are; the caller-facing answer
            collapses to the data plane's opaque custom-endpoint error, so the
            gateway never replays it as a specific provider failure.
        context_window_rejected: The provider refused the request as longer
            than its own context window. The class stays the caller's
            ``INVALID_REQUEST``, but a lane may serve less than the window the
            model advertises, so the ladder may advance once, only to a rung
            whose advertised window is larger (``native_context_window``).
        context_window_limit_tokens: The window the rejecting provider's
            sentence states, when it names one.
        provider_content_filter: A ``REFUSAL`` the provider's own content
            filter raised (Azure's content management system), not the model
            declining in its own words and never the gateway's guardrail
            class. The data plane makes it failover-eligible once per request,
            and only an untried rung of another provider may take it
            (``native_content_filter``).
        malformed_tool_call: A ``MALFORMED_RESPONSE`` for a streamed client
            tool call whose arguments never became one valid JSON object. The
            data plane reports it only while nothing reached the caller and
            makes the first one per request both failover-eligible and
            redialable; like ``TRANSPORT``, an untried sibling is preferred
            over the redial (``native_retry.next_route_candidate``).
        provider_account_suspended: A ``PROVIDER_AUTHENTICATION`` failure on which the
            provider said it SUSPENDED the account behind the rung (Google's
            ``TOS_VIOLATION``): never redialed, and the host pulls the account instead of
            waiting for it to recover.
        provider_appeal_url: Where the suspended account's owner appeals, when the
            provider said (an https URL of at most 200 characters).
        failure_class: Failure category used to determine retry behavior.
        safe_message: Diagnostic safe to return to the caller. Minimum length 1, maximum length
            2048.
        retryable_same_deployment: Whether the same deployment may be retried safely. Defaults to
            False.
        failover_eligible: Whether another deployment may handle the request. Defaults to False.
        safe_details: Sanitized context for the public error. Empty by default.
        rejected_parameter: Validated provider-named parameter path; never provider prose.
        provider_detail: Provider explanation of a client error, relayed only for that class.
        retry_after_seconds: Known wait before a retry, returned as ``Retry-After`` on throttling.
        customer_owned: The caller's provider credential was rejected or its account exhausted.
            The gateway preserves failover behavior and reports a terminal failure as a 400.
        refusal_reason: The bounded refusal category, present only on a ``REFUSAL`` failure. Set
            from the provider's own code and sentence and carried on the public error and the
            settlement argument, so the caller reads the category and the control plane counts
            refusals by reason without parsing detail.
        capacity_reason: Limit behind a ``lane_saturated`` 429, recorded only in the host ledger.
        header_timeout: Set only on a header-phase timeout: which bound expired (lane ejection
            counts only ``allowance``).
    """

    failure_class: GatewayFailureClass
    safe_message: str = Field(min_length=1, max_length=2_048)
    retryable_same_deployment: bool = False
    failover_eligible: bool = False
    safe_details: JsonObject = Field(default_factory=dict)
    rejected_parameter: str | None = Field(default=None, min_length=1, max_length=128)
    provider_detail: str | None = Field(default=None, min_length=1, max_length=240)
    retry_after_seconds: int | None = Field(default=None, ge=1)
    customer_owned: bool = False
    refusal_reason: GatewayRefusalReason | None = None
    capacity_reason: GatewayCapacityReason | None = None
    header_timeout: GatewayHeaderTimeout | None = None
    tenant_origin: bool = False
    context_window_rejected: bool = False
    context_window_limit_tokens: int | None = Field(default=None, ge=1)
    provider_content_filter: bool = False
    malformed_tool_call: bool = False
    provider_account_suspended: bool = False
    provider_appeal_url: str | None = Field(default=None, min_length=1, max_length=200)


def _validate_responses_probability_records(
    records: tuple[JsonObject, ...] | None, phase: str
) -> None:
    """Validate phase-shaped provider observations without filling optional fields."""
    if records is None:
        return
    optional_alternatives = phase in {"delta", "text_done"}
    for record in records:
        LogprobCandidate.model_validate(
            {key: record[key] for key in ("token", "logprob", "bytes") if key in record}
        )
        if "top_logprobs" not in record:
            continue
        alternatives = record["top_logprobs"]
        if alternatives is None and optional_alternatives:
            continue
        candidates = TypeAdapter(tuple[JsonObject, ...]).validate_python(alternatives)
        if len(candidates) > 20:
            raise ValueError("Responses probabilities allow at most 20 alternatives")
        for candidate in candidates:
            if optional_alternatives:
                if candidate.get("token") is not None and not isinstance(candidate["token"], str):
                    raise ValueError("Responses alternative token must be text or null")
                if candidate.get("logprob") is not None:
                    TypeAdapter(LogProbability).validate_python(candidate["logprob"])
                if "bytes" in candidate:
                    TypeAdapter(tuple[ByteValue, ...]).validate_python(candidate["bytes"])
            else:
                LogprobCandidate.model_validate(candidate)
