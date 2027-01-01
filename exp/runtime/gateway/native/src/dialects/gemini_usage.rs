//! Gemini's declared finish freezes output before the transport finishes its meter.

use std::collections::BTreeSet;
use std::time::Instant;

use serde_json::Value;

use super::super::{malformed, Normalizer, MAXIMUM_RETAINED_PROVIDER_ENTRIES};
use crate::errors::Failure;
use crate::events::{
    bounded_ledger_sum, count_if_present, gemini_output_covering_image, gemini_usage, Event, Usage,
};

/// Parsed cumulative evidence is independent of the last publishable meter.
/// Missing protobuf scalar fields are zero defaults, never resets of evidence.
#[derive(Clone, Copy, Default)]
struct MeterFields {
    input: u64,
    candidates: u64,
    thoughts: Option<u64>,
    image: Option<u64>,
}

#[derive(Default)]
pub(in crate::dialects) struct StreamState {
    pub(super) finish: Option<Event>,
    pub(super) finished_at: Option<Instant>,
    pub(super) fallback_call_token: Option<String>,
    fields: MeterFields,
    // Largest publishable reported cache count; kept apart from the published
    // meter, whose read leg may be lowered by this attempt's own cache writes.
    cache: u64,
    pending_cache: BTreeSet<u64>,
}

impl StreamState {
    /// Check retained unresolved counts before any primary or cache state changes.
    fn reserve_pending_cache(&self, cache: u64, input: u64) -> Result<(), Failure> {
        if cache > input
            && !self.pending_cache.contains(&cache)
            && self.pending_cache.len() >= MAXIMUM_RETAINED_PROVIDER_ENTRIES
            && self.pending_cache.range((input + 1)..).count() >= MAXIMUM_RETAINED_PROVIDER_ENTRIES
        {
            return Err(malformed(
                "Gemini pending cache counts exceed the size limit",
            ));
        }
        Ok(())
    }
}

impl Normalizer {
    /// Accumulate validated numeric fields before deciding whether their cache
    /// subset is publishable. Withholding a meter never drops its output legs.
    pub(super) fn observe_gemini_usage(&mut self, raw: &Value) -> Result<(), Failure> {
        let parsed = gemini_usage(raw).map_err(|message| malformed(&message))?;
        let object = raw.as_object().expect("gemini_usage validated the object");
        let count = |key| {
            count_if_present(object, key, "Gemini usageMetadata")
                .map_err(|message| malformed(&message))
        };
        let input = count("promptTokenCount")?;
        let reported_cache = count("cachedContentTokenCount")?.unwrap_or(0);
        let candidates = count("candidatesTokenCount")?;
        let previous = self.gemini.fields;
        // Two explicit counts in the same report contradict its own subset
        // relation. Retain cache evidence for reconciliation, but do not trust
        // that report's primary/output fields, even after an empty suffix.
        if input.is_some_and(|input| reported_cache > input) {
            self.gemini.reserve_pending_cache(reported_cache, 0)?;
            self.gemini.pending_cache.insert(reported_cache);
            return Ok(());
        }
        let fields = MeterFields {
            input: previous.input.max(input.unwrap_or(0)),
            candidates: previous.candidates.max(candidates.unwrap_or(0)),
            thoughts: previous.thoughts.max(parsed.reasoning_tokens),
            image: previous.image.max(parsed.image_output_tokens),
        };
        let output = gemini_output_covering_image(
            bounded_ledger_sum(
                &[fields.candidates, fields.thoughts.unwrap_or(0)],
                "Gemini output",
            )
            .map_err(|message| malformed(&message))?,
            fields.image,
        )
        .map_err(|message| malformed(&message))?;
        self.gemini
            .reserve_pending_cache(reported_cache, fields.input)?;
        self.gemini.fields = fields;
        let mut cache = self.gemini.cache;
        // Promote actual observed subsets, never a clamped pending maximum.
        // Removing reconciled entries bounds state to distinct unresolved counts.
        while let Some(value) = self.gemini.pending_cache.first().copied() {
            if value > fields.input {
                break;
            }
            self.gemini.pending_cache.pop_first();
            cache = cache.max(value);
        }
        if reported_cache <= fields.input {
            cache = cache.max(reported_cache);
        } else {
            self.gemini.pending_cache.insert(reported_cache);
        }
        self.gemini.cache = cache;
        // An empty baseline is not evidence that pending output had zero input.
        if fields.input == 0 && !self.gemini.pending_cache.is_empty() {
            return Ok(());
        }
        // Reads of the cache this attempt created are writes read back in-call:
        // they leave the read leg (settlement keeps reads and writes disjoint).
        // The gateway's automatic cache has a fixed five-minute horizon, so the
        // observed one-hour split is zero: settlement prices the writes at the
        // five-minute write rate instead of leaving an unknown TTL unpriced.
        let writes = self.gemini_cache_writes.map(|written| written.min(cache));
        self.usage = Some(Usage {
            input_tokens: Some(fields.input),
            output_tokens: Some(output),
            cached_input_tokens: Some(cache - writes.unwrap_or(0)),
            cache_creation_input_tokens: writes,
            cache_creation_1h_input_tokens: writes.map(|_| 0),
            cache_creation_12h_input_tokens: None,
            reasoning_tokens: fields.thoughts,
            billed_units: None,
            cache_writes_read_back: writes.is_some(),
            image_output_tokens: fields.image,
            image_input_tokens: None,
            provider_reported_cost_nano_usd: None,
            provider_web_search_calls: None,
        });
        Ok(())
    }

    /// The absolute start of the metadata-only phase. Transport bytes and
    /// downstream backpressure never renew this window.
    pub(crate) fn metadata_drain_started(&self) -> Option<Instant> {
        self.gemini.finished_at.filter(|_| !self.terminal)
    }

    /// Finish an already declared Gemini outcome once transport closes, times
    /// out, fails, or is cancelled. No further provider read is needed, and the
    /// shared settlement owner receives exactly one terminal after the meter.
    pub(crate) fn finish_metadata_drain(&mut self) -> Vec<Event> {
        let Some(terminal) = self.gemini.finish.take() else {
            return Vec::new();
        };
        self.terminal = true;
        let mut events = Vec::new();
        if let Some(usage) = self.usage.as_ref() {
            events.push(Event::Usage(usage.clone()));
        }
        events.push(terminal);
        events
    }
}
