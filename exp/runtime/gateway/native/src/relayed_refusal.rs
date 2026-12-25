//! A relay's passed-on content verdict, whichever provider issued it.
//!
//! A relay (OpenRouter) forwards an upstream provider's own content verdict
//! under an HTTP status that otherwise means an outage or a credential
//! failure. Each provider's verdict has its own exact-match rule
//! (`relayed_gemini_block`, `relayed_alibaba_block`); this is the one place
//! the dialects, the stream classifier and the HTTP-body reader ask.

use crate::errors::RefusalReason;

/// The refusal a relayed content verdict names, from the code and the raw
/// envelope message, or `None` when neither provider rule matches exactly.
pub(crate) fn relayed_refusal(code: Option<&str>, message: Option<&str>) -> Option<RefusalReason> {
    crate::relayed_gemini_block::relayed_gemini_refusal(code, message)
        .or_else(|| crate::relayed_alibaba_block::relayed_alibaba_refusal(code, message))
}

/// The refusal and raw verdict sentence a relay's HTTP error body names.
pub(crate) fn relayed_refusal_body(body: &str) -> Option<(RefusalReason, String)> {
    crate::relayed_gemini_block::relayed_gemini_refusal_body(body)
        .or_else(|| crate::relayed_alibaba_block::relayed_alibaba_refusal_body(body))
}
