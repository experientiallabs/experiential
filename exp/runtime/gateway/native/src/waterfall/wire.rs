//! The admitted route's wire facts: one deployment's dispatch configuration,
//! the frozen retry policy, and everything one waterfall run carries beside
//! its request guard.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde::Deserialize;
use serde_json::Value;

use crate::bridge::Bridge;
use crate::errors::{Failure, HeaderTimeout};
use crate::throttle_backoff::ThrottleRedial;
use crate::tool_search::ToolSearchAdmission;

/// One deployment's wire configuration inside the admitted ordered route.
/// Payloads are built python-side per deployment, since model identities and
/// dialects may differ across one certified pool.
#[derive(Debug, Clone, Deserialize)]
pub struct DeploymentWire {
    pub provider: String,
    /// The upstream whose content filter judges this rung's requests: the
    /// provider kind, or the connection for a generic OpenAI-compatible wire
    /// (python `native_content_filter.rung_upstream`). Required on every wire.
    pub upstream: String,
    pub deployment_id: String,
    /// Canonical identity of this actual stage, not the requested root model.
    #[serde(default)]
    pub exact_model_id: String,
    pub dialect: String,
    pub url: String,
    pub headers: HashMap<String, String>,
    /// Exact provider model identifier the payload carries; a caller-known
    /// word the stream-error detail screen must not redact.
    #[serde(default)]
    pub model_id: String,
    /// Whether this rung dispatches on the customer's own (BYOK) credential.
    /// A rejected credential or exhausted account on such a rung is the
    /// customer's configuration, surfaced as their 400, never operator
    /// deadness that fails over.
    #[serde(default)]
    pub billing_customer_managed: bool,
    /// Whether this rung's origin is customer-addressed (a tenant's own
    /// endpoint). Every upstream failure on it answers one opaque error, and
    /// its socket is held to the tenant destination policy (allowed ports,
    /// never the platform's own infrastructure).
    #[serde(default)]
    pub tenant_origin: bool,
    /// Host-authorized Google explicit-cache execution for this attempt.
    /// The host still reserves and settles each cache operation separately.
    #[serde(default)]
    pub explicit_cache: bool,
    /// Gateway-selected automatic prefix cache the client never asked for. Any
    /// cache failure then falls back to the plain generation instead of failing it.
    #[serde(default)]
    pub automatic_cache: bool,
    /// Prompt tokens this attempt's own automatic create wrote into the cache
    /// its generation reads. Usage then reports them as cache writes read back
    /// in the same call (OpenRouter's shape), priced at the lane's write rate.
    /// Set only on the overlaid wire, never by the host.
    #[serde(skip)]
    pub automatic_cache_written_tokens: Option<u64>,
    pub timeout_seconds: f64,
    /// Structured payload the data plane serializes itself; null for
    /// body-signing dialects, whose route entry carries `upstream_body`.
    /// Shared: rungs whose admission built one payload object point at one
    /// parsed copy (see `upstream_payload_from`).
    #[serde(default)]
    pub upstream_payload: Arc<Value>,
    /// The earlier route index whose `upstream_payload` this rung sends. The
    /// control plane writes a payload several rungs share once, on its first
    /// rung; `Admission::share_payloads` resolves the rest after parsing.
    #[serde(default)]
    pub upstream_payload_from: Option<usize>,
    /// Exact pre-serialized body for body-signing dialects (Bedrock SigV4).
    /// When present it is sent verbatim: the signature covers these exact
    /// bytes, so re-serializing a structured payload here could invalidate
    /// it.
    #[serde(default)]
    pub upstream_body: Option<String>,
    #[serde(default)]
    pub fireworks_reasoning_route_sha256: Option<String>,
    /// Tencent Hunyuan preserved-thinking route identity; like the Fireworks
    /// field it turns on provider reasoning-content capture and stamps each
    /// delta with this exact route, but seals under the Hunyuan carrier scheme.
    #[serde(default)]
    pub hunyuan_reasoning_route_sha256: Option<String>,
    /// When true, this rung returns the model's plaintext `reasoning_content`
    /// to the caller for display (Tencent/DeepSeek think mode). The sealed
    /// round-trip carrier is emitted independently; elsewhere reasoning stays
    /// stripped. Defaults false so every other provider is unchanged.
    #[serde(default)]
    pub reasoning_output_exposed: bool,
    /// When true, this rung never renders the model's reasoning text to the
    /// caller (an operator opt-out or the process-wide kill switch). Defaults
    /// false: every rung returns the reasoning its provider streams, as
    /// display copy beside the content (Chat `reasoning`, Messages unsigned
    /// thinking, Responses summary text). Display never changes replay or the
    /// sealed carrier, which `reasoning_output_exposed` alone governs.
    #[serde(default)]
    pub reasoning_output_hidden: bool,
    /// Caller stop sequences the data plane enforces on this rung's stream
    /// because the provider wire has no stop field (OpenAI Responses). The
    /// relay cuts visible text at the first match and terminates with
    /// `Event::StoppedAtSequence`. Empty when the payload carries `stop`.
    #[serde(default)]
    pub stop_sequences: Vec<String>,
    /// The caller sent `parallel_tool_calls: false` and this rung's wire has
    /// no such control: the relay serializes the turn to one tool call.
    #[serde(default)]
    pub serialize_tool_calls: bool,
    /// This rung's provider reports Chat Completions cache writes as a subset
    /// of cache reads: it created the cache and read the written tokens back
    /// in the same call. Usage normalization separates the two legs.
    #[serde(default)]
    pub cache_writes_within_reads: bool,
    /// Codex native-tool inversion map for this request (provider-facing
    /// mangled name -> origin name, namespace, is-custom). Empty unless the
    /// request carried translated Codex native tools; see
    /// `codex_native_inversion`.
    #[serde(default)]
    pub native_tool_translation: std::collections::HashMap<String, (String, Option<String>, bool)>,
    /// The served model emits images (`emits_images` on the lane -- never the
    /// Images-API claim `supports_image_generation`, whose reuse admitted
    /// image generations onto OpenRouter chat lanes on 2026-09-15) that the
    /// chat normalizers carry no event for, so a turn with no
    /// renderable output is the EXPECTED shape of an image generation, not a
    /// transient empty answer: the waterfall neither redials nor advances the
    /// ladder on it (each attempt bills the house a whole image -- $0.24 list
    /// for one doubled gpt-5.4-image-2 request, 2026-09-15) and the caller
    /// receives the typed empty answer at once. Absent on older admissions.
    #[serde(default)]
    pub image_output: bool,
    pub idempotency_key: String,
    /// Deployment override for the flat first-byte allowance; the serving
    /// configuration's default applies when absent.
    #[serde(default)]
    pub time_to_first_byte_base_seconds: Option<f64>,
    /// Deployment override for the input-scaled first-byte allowance in
    /// seconds per million approximate input tokens; the serving
    /// configuration's default applies when absent.
    #[serde(default)]
    pub time_to_first_byte_seconds_per_million_input_tokens: Option<f64>,
    /// Deployment override for the flat first-TOKEN allowance (the wait from
    /// the dial to the first semantic event); the serving configuration's
    /// default applies when absent. Absent or null on older admissions.
    #[serde(default)]
    pub time_to_first_token_base_seconds: Option<f64>,
    /// How many post-backoff redials a throttle on this rung is worth on
    /// this request: the pool's `throttle_redial` schedule scaled by the
    /// requesting organization's cache at stake here (the full schedule at
    /// or above any authored threshold, a proportional share below it). The
    /// waterfall backs off and re-dials this rung that many times before the
    /// ladder advances; zero keeps the rung's throttle failover-only.
    #[serde(default)]
    pub throttle_redial_budget: u32,
    /// Stage-local schedule; its budget is zero when this stage disables redial.
    #[serde(default)]
    pub throttle_redial: Option<ThrottleRedial>,
    /// The rung's payload was tightened to OpenRouter's zero-data-retention
    /// routing constraint at admission; an answer it serves carries
    /// `x-gateway-zdr-constrained: true` so the host can attest it.
    #[serde(default)]
    pub zdr_constrained: bool,
    /// An Antigravity plan rung: the Cloud Code Assist backend nests every
    /// streamed Gemini response under a top-level `response` object, which
    /// the normalizer unwraps before reading it. Absent on every other rung.
    #[serde(default)]
    pub code_assist_envelope: bool,
    /// Failure tokens this rung serves as a failover for (see
    /// `fallback_rules`): a rung carrying a set is never the first dial and
    /// is dialed as a successor only when the failure being failed over from
    /// spells one of them. Absent or null on an unrestricted rung, which
    /// behaves exactly as before.
    #[serde(default)]
    pub failover_only_on: Option<Vec<String>>,
    /// The control plane judged this rung able to return Chat probabilities
    /// the caller did not request (an OpenAI-compatible wire whose model
    /// verifiably supports them, on the platform's own credential). The data
    /// plane injects them only when the collector also captures this request
    /// with `capture_logprobs` on. An omitted flag is the off state, never a
    /// widening (the same convention as the other per-rung flags here).
    #[serde(default)]
    pub capture_logprobs: bool,
    /// This rung's family within the route: the route index of the first
    /// deployment dialing the same upstream offering on the same kind of
    /// credential (`native_fallback_rules.route_rung_families`). A throttle
    /// redial waits only while the attempts left can still reach every
    /// undialed family (`fallback_rules::fresh_family_reserved`). Absent on
    /// older admissions, which never reserve.
    #[serde(default)]
    pub rung_family: Option<u32>,
    /// The host's provider name for this rung's `x-gateway-provider` header.
    /// Absent: the header names `provider`. Present: the header carries this
    /// label, or no header at all when it is empty or not one header-safe
    /// token (a host that relabels a route never wants the provider id it
    /// meant to hide). Presentation only; attempts and settlement keep
    /// `provider`.
    #[serde(default)]
    pub public_provider: Option<String>,
}

/// The longest provider label a host may put on `x-gateway-provider`.
const MAXIMUM_PUBLIC_PROVIDER_BYTES: usize = 64;

impl DeploymentWire {
    /// The value of this rung's `x-gateway-provider` header, or None to omit it.
    pub fn header_provider(&self) -> Option<&str> {
        let Some(label) = self.public_provider.as_deref() else {
            return Some(&self.provider);
        };
        let valid = label.len() <= MAXIMUM_PUBLIC_PROVIDER_BYTES
            && label
                .bytes()
                .next()
                .is_some_and(|b| b.is_ascii_alphanumeric())
            && label
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'));
        valid.then_some(label)
    }
}

/// The frozen retry-policy facts returned by admission.
#[derive(Debug, Clone, Copy)]
pub struct RoutePolicy {
    pub maximum_total_attempts: u32,
    pub maximum_same_deployment_attempts: u32,
    pub refusal_failover: bool,
    /// The pool's backoff-and-redial schedule for throttled rungs, when
    /// authored.
    pub throttle_redial: Option<ThrottleRedial>,
    pub physical_route_cap: Option<u32>,
    pub backoff: Option<crate::request_policy::Backoff>,
}

impl RoutePolicy {
    /// Every dispatch must fit the server caps and any explicit caller cap.
    pub fn permits(self, total: u32, physical_at_route: u32) -> bool {
        total < self.maximum_total_attempts.min(8)
            && self
                .physical_route_cap
                .is_none_or(|cap| physical_at_route < cap.min(4))
    }

    /// Reject a malformed internal admission rather than silently widening it.
    pub fn valid(self) -> bool {
        (1..=8).contains(&self.maximum_total_attempts)
            && (1..=4).contains(&self.maximum_same_deployment_attempts)
            && self
                .physical_route_cap
                .is_none_or(|cap| (1..=4).contains(&cap))
            && self.backoff.is_none_or(|backoff| backoff.valid())
    }
}

/// Everything one waterfall run needs besides its request guard.
#[derive(Clone)]
pub struct WaterfallContext<'a> {
    pub bridge: &'a Arc<Bridge>,
    pub http: &'a crate::upstream::UpstreamClient,
    pub request_id: &'a str,
    /// The presented virtual key, forwarded so hosted budget-error policy
    /// can shape a rejected reservation for the caller.
    pub raw_key: &'a str,
    /// The caller's stable identity from admission, scoping the per-caller
    /// replay-repair memory; `None` disables that memory for the request.
    pub caller_scope: Option<&'a str>,
    pub route: &'a [DeploymentWire],
    pub policy: RoutePolicy,
    pub deadline: Instant,
    /// Absolute bound on everything before the caller's first byte, across
    /// every attempt and failover (`None`: the request deadline alone). Kept
    /// under the edge proxy's origin timeout so a chain of slow dials ends in
    /// our own retryable error instead of the proxy's 504 page.
    pub pre_first_byte_deadline: Option<Instant>,
    /// Fail-fast flat bound on the wait for each physical attempt's first
    /// provider byte. Applied per attempt (each redial and each failover
    /// advance gets a fresh window); it bounds the connect/header/first-byte
    /// phase only and never caps generation once the provider has started
    /// answering. Deployments may override it per wire entry.
    pub time_to_first_byte: Duration,
    /// Default input-scaled first-byte allowance in seconds per million
    /// approximate input tokens, so a very large prompt whose prefill
    /// legitimately takes longer than the flat bound is not misread as a
    /// dead lane. Deployments may override it per wire entry.
    pub time_to_first_byte_slope_seconds_per_million_input_tokens: f64,
    /// Fail-fast flat bound on the wait for each physical attempt's first
    /// TOKEN (the first semantic event), absolute from the dial and sharing
    /// the slope above; keepalive comments and role-only frames do not
    /// satisfy it. Deployments may override it per wire entry.
    pub time_to_first_token: Duration,
    /// Approximate input tokens for this request: the raw body's bytes
    /// divided by four. An allowance heuristic only, never a billing
    /// quantity.
    pub approximate_input_tokens: f64,
    pub chat_logprobs: bool,
    /// The collector captures this request and the host enabled gateway-requested
    /// probabilities; eligible rungs then dial with `logprobs: true` for capture only.
    pub capture_logprobs: bool,
    /// The bridge `remember` argument retaining an output-less turn: a
    /// successful terminal reached before any semantic output still answers
    /// the caller with a response id, and a response id the caller received
    /// must stay continuable (api.openai.com persists `incomplete` responses
    /// too). Only the Responses route carries one; it runs ahead of the
    /// attempt's settlement so the control plane can still resolve the
    /// request's continuation context.
    pub output_less_retention: Option<String>,
    /// The caller's output cap when the request carries one. A `stop` with
    /// no semantic output and NO usage report on a capped request is read
    /// as the budget exhausted before the first visible token (the provider
    /// mislabelled a truncation; Meta's muse-spark lanes do this whenever
    /// hidden reasoning eats `max_tokens`, 2026-09-15) and answers
    /// `Incomplete`; the same shape on an uncapped request is the provider
    /// delivering nothing at all and takes the ladder.
    pub output_token_cap: Option<u64>,
    /// The gateway-run tool search admitted for this request: the relay
    /// withholds every call to its tool and the waterfall runs at most
    /// `max_rounds` search rounds. `None` withholds nothing.
    pub tool_search: Option<&'a ToolSearchAdmission>,
    /// Frozen output policy execution for preambles and terminal responses.
    pub output_guardrails: Option<super::OutputGuardrailContext<'a>>,
    /// Per route depth, whether the surface assembles the whole answer before
    /// sending the caller any byte (a non-streaming request, or a stream an
    /// output guardrail buffers): the waterfall then drains a committed
    /// attempt itself, and a connection-level failure mid-body restarts on
    /// the ladder instead of answering with an error the caller never had to
    /// see. Empty (or `false` at a depth) keeps the live relay for the
    /// surface to drain.
    pub buffered: &'a [bool],
}

impl WaterfallContext<'_> {
    /// The deadline that governs the pre-commit phase: the request deadline,
    /// pulled in to the pre-first-byte budget when one is configured.
    pub(crate) fn pre_commit_deadline(&self) -> Instant {
        self.pre_first_byte_deadline
            .map_or(self.deadline, |budget| budget.min(self.deadline))
    }

    /// Cap one attempt's first-byte or first-token instant at the budget.
    pub(crate) fn capped(&self, at: Instant) -> Instant {
        self.pre_first_byte_deadline
            .map_or(at, |budget| at.min(budget))
    }
}

/// The bound on one dial's open (request/response-header) phase: the
/// remaining request deadline or the remaining first-byte allowance,
/// whichever is nearer. The deployment's per-chunk `timeout_seconds` is
/// deliberately NOT a term: it paces body reads after the first byte, and
/// letting it cap the open phase made every authored first-byte allowance
/// above it a silent no-op.
pub(crate) fn open_phase_bound(
    deadline_remaining: Duration,
    first_byte_remaining: Duration,
) -> Duration {
    deadline_remaining.min(first_byte_remaining)
}

/// The effective first-byte allowance for one attempt: the deployment's (or
/// serving default's) flat base plus its input-scaled allowance.
pub(crate) fn first_byte_allowance(
    wire: &DeploymentWire,
    default_base: Duration,
    default_slope_seconds_per_million: f64,
    approximate_input_tokens: f64,
) -> Duration {
    let base = wire
        .time_to_first_byte_base_seconds
        .unwrap_or(default_base.as_secs_f64());
    let slope = wire
        .time_to_first_byte_seconds_per_million_input_tokens
        .unwrap_or(default_slope_seconds_per_million);
    let scaled = slope * (approximate_input_tokens.max(0.0) / 1_000_000.0);
    Duration::from_secs_f64((base + scaled).max(0.001))
}

/// The default of what the pre-first-byte budget keeps beyond the slowest
/// authored header allowance (`ServeConfig::pre_first_byte_reserve_seconds`),
/// so a rung that stalls out its whole allowance still leaves a successor
/// time to answer its own headers.
pub(crate) const PRE_FIRST_BYTE_RESERVE: Duration = Duration::from_secs(15);

/// One request's pre-first-byte budget: the configured budget, raised to the
/// longest AUTHORED first-byte allowance on the route (base plus the input
/// slope for this request) plus `reserve`.
///
/// The configured budget also caps every dial's header wait
/// (`WaterfallContext::capped`), so a self-hosted lane authoring 300 s for
/// long prompts was cut at the budget instead: the authored value must win.
/// Every rung counts, not only route index 0, because the control plane may
/// dial another rung first (a lead shed at its bound, an open circuit) and a
/// slow rung reached by failover deserves its allowance too. A rung that
/// authors neither its base nor its slope adds nothing, so a route of
/// unauthored lanes keeps the configured budget exactly. `None` (budget
/// disabled) stays disabled. `ceiling` (`ServeConfig::pre_first_byte_max_seconds`)
/// bounds how far an authored allowance may raise the budget, so one rung
/// authoring an hour cannot hold every request before its first byte that
/// long; it never lowers the configured budget itself.
pub(crate) fn pre_first_byte_budget(
    configured: Option<Duration>,
    reserve: Duration,
    ceiling: Option<Duration>,
    route: &[DeploymentWire],
    default_base: Duration,
    default_slope_seconds_per_million: f64,
    approximate_input_tokens: f64,
) -> Option<Duration> {
    let configured = configured?;
    let authored = route
        .iter()
        .filter(|wire| {
            wire.time_to_first_byte_base_seconds.is_some()
                || wire
                    .time_to_first_byte_seconds_per_million_input_tokens
                    .is_some()
        })
        .map(|wire| {
            first_byte_allowance(
                wire,
                default_base,
                default_slope_seconds_per_million,
                approximate_input_tokens,
            ) + reserve
        })
        .max();
    let floor = authored.map(|floor| ceiling.map_or(floor, |ceiling| floor.min(ceiling)));
    Some(floor.map_or(configured, |floor| configured.max(floor)))
}

/// Attribute a header-phase timeout to the bound that actually expired.
///
/// The open phase waits until the nearer of the rung's own allowance and the
/// request's shared budget (`WaterfallContext::capped`, and the request
/// deadline). When the shared bound is already spent at the failure, the
/// budget cut the wait and the timeout is no strike against the lane: a
/// healthy fallback dialed after a hung lead gets only the reserve, and must
/// not be ejected for running out of someone else's time.
///
/// `allowance_deadline` is when the rung's own allowance expired (capped at
/// the shared budget). A sole rung waits past it to the budget
/// (`run_attempt`), and a timeout there is still the lane's strike whenever
/// its own allowance ran out first, exactly as when the wait was cut at it.
pub(crate) fn attribute_header_timeout(
    ctx: &WaterfallContext<'_>,
    mut failure: Failure,
    allowance_deadline: Instant,
) -> Failure {
    let budget = ctx.pre_commit_deadline();
    if failure.header_timeout == Some(HeaderTimeout::Allowance)
        && crate::relay::remaining(budget).is_zero()
        && allowance_deadline >= budget
    {
        failure.header_timeout = Some(HeaderTimeout::Budget);
    }
    failure
}

/// The default `ceiling` of `pre_first_byte_budget`.
pub(crate) const PRE_FIRST_BYTE_MAX: Duration = Duration::from_secs(600);

/// Approximate input tokens of a raw request body, for every first-byte and
/// first-token allowance and for the budget floor: bytes over four, with
/// base64 data-URL payloads (inline images, audio, files) left out. A timeout
/// heuristic only, never a billing quantity.
///
/// Bytes over four overestimates a body carrying base64 media (a 4 MB image
/// reads as a million tokens, raising the floor by the full input slope) and,
/// more mildly, large tool schemas (JSON punctuation tokenizes densely). Media
/// is cheap and safe to exclude: the payload runs from `;base64,` inside a
/// `data:` URL to the string's closing quote, and base64 has no quote. Tool
/// schemas stay counted; the ceiling bounds what they can add.
pub(crate) fn approximate_input_tokens(body: &str) -> f64 {
    const MARK: &str = ";base64,";
    let mut excluded = 0usize;
    let mut rest = body;
    while let Some(at) = rest.find(MARK) {
        let head = &rest[..at];
        let start = at + MARK.len();
        let in_data_url = head
            .rfind("data:")
            .is_some_and(|data| at - data <= 128 && !head[data..].contains('"'));
        let end = rest[start..]
            .find('"')
            .map_or(rest.len(), |end| start + end);
        if in_data_url {
            excluded += end - start;
        }
        rest = &rest[end..];
    }
    (body.len().saturating_sub(excluded) as f64) / 4.0
}

/// The effective first-TOKEN allowance for one attempt: the deployment's (or
/// serving default's) flat first-token base plus the same input-scaled
/// allowance the header bound uses (prefill delays both).
pub(crate) fn first_token_allowance(
    wire: &DeploymentWire,
    default_base: Duration,
    default_slope_seconds_per_million: f64,
    approximate_input_tokens: f64,
) -> Duration {
    let base = wire
        .time_to_first_token_base_seconds
        .unwrap_or(default_base.as_secs_f64());
    let slope = wire
        .time_to_first_byte_seconds_per_million_input_tokens
        .unwrap_or(default_slope_seconds_per_million);
    let scaled = slope * (approximate_input_tokens.max(0.0) / 1_000_000.0);
    Duration::from_secs_f64((base + scaled).max(0.001))
}
