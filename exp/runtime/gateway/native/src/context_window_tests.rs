use super::*;

fn openai(message: &str) -> String {
    serde_json::json!({"error": {"message": message, "type": "invalid_request_error"}}).to_string()
}

fn verdict(body: &str) -> Option<Option<u32>> {
    rejected_context_window(Dialect::OpenAiCompatible, None, body)
}

#[test]
fn a_context_window_verdict_names_the_window_the_lane_serves() {
    // vLLM's context-length 400.
    let vllm = r#"{"object":"error","message":"This model's maximum context length is 16384 tokens. However, you requested 8192 output tokens and your prompt contains at least 8193 input tokens, for a total of at least 16385 tokens.","type":"BadRequestError","param":null,"code":400}"#;
    assert_eq!(verdict(vllm), Some(Some(16_384)));
    let openai_body = r#"{"error":{"message":"This model's maximum context length is 128,000 tokens.","type":"invalid_request_error","param":"messages","code":"context_length_exceeded"}}"#;
    assert_eq!(
        rejected_context_window(
            Dialect::OpenAiCompatible,
            Some("context_length_exceeded"),
            openai_body
        ),
        Some(Some(128_000))
    );
    // The code alone decides; a sentence with no figure states no window.
    let bare = r#"{"error":{"message":"Input exceeds the maximum context window.","type":"invalid_request_error"}}"#;
    assert_eq!(verdict(bare), Some(None));
    assert_eq!(
        rejected_context_window(
            Dialect::OpenAiCompatible,
            Some("context_length_exceeded"),
            "{}"
        ),
        Some(None)
    );
    // An ordinary caller error is not one.
    let other = r#"{"error":{"message":"temperature must be at most 2","type":"invalid_request_error","param":"temperature"}}"#;
    assert_eq!(verdict(other), None);
}

#[test]
fn a_relay_that_says_the_request_does_not_fit_its_window_is_a_verdict() {
    // The relay sentence that reached callers terminally on a 393,216-token
    // lane while sibling lanes accepted the full window.
    let body = openai("the request does not fit in this model's context window of 393216 tokens");
    assert_eq!(verdict(&body), Some(Some(393_216)));
}

#[test]
fn every_common_provider_wording_is_a_verdict_with_its_stated_window() {
    let cases: &[(&str, Option<u32>)] = &[
        // OpenAI / Azure / DeepSeek without the code.
        (
            "This model's maximum context length is 128,000 tokens. However, your messages resulted in 130,512 tokens. Please reduce the length of the messages.",
            Some(128_000),
        ),
        // OpenAI's combined messages + completion wording.
        (
            "This model's maximum context length is 4097 tokens. However, you requested 5000 tokens (1000 in the messages, 4000 in the completion). Please reduce the length of the messages or completion.",
            Some(4_097),
        ),
        // vLLM's combined output + input wording.
        (
            "'max_tokens' or 'max_completion_tokens' is too large: 8192. This model's maximum context length is 16384 tokens and your request has 10000 input tokens (8192 > 16384 - 10000).",
            Some(16_384),
        ),
        // "exceeds the model's maximum context length".
        (
            "The request exceeds the model's maximum context length of 32768 tokens.",
            Some(32_768),
        ),
        ("Input exceeds context window of 200000 tokens", Some(200_000)),
        ("Request exceeds the context window.", None),
        ("context length exceeded", None),
        (
            "The prompt exceeds the model's context window (262144 tokens).",
            Some(262_144),
        ),
        // Mistral states the window before the phrase.
        (
            "Prompt contains 140000 tokens and 0 draft tokens, too large for model with 131072 maximum context length",
            Some(131_072),
        ),
        // Fireworks.
        (
            "The prompt is too long: 140000, model maximum context length: 131072",
            Some(131_072),
        ),
        // SGLang.
        (
            "The input (5000 tokens) is longer than the model's context length (4096 tokens).",
            Some(4_096),
        ),
        // llama.cpp server.
        (
            "request (5000 tokens) exceeds the available context size (4096 tokens), try increasing it",
            Some(4_096),
        ),
        // xAI.
        (
            "This model's maximum prompt length is 131072 but the request contains 140000 tokens.",
            Some(131_072),
        ),
        // Text Generation Inference.
        (
            "Input validation error: `inputs` tokens + `max_new_tokens` must be <= 8192. Given: 8000 `inputs` tokens and 500 `max_new_tokens`",
            None,
        ),
        // Cohere.
        (
            "too many tokens: total number of tokens in the prompt cannot exceed 4081 - received 5000. Try using a shorter prompt, or enabling prompt truncating.",
            None,
        ),
        ("Your input has too many tokens for this model.", None),
    ];
    for (message, limit) in cases {
        assert_eq!(verdict(&openai(message)), Some(*limit), "{message}");
    }
}

#[test]
fn anthropic_gemini_and_bedrock_wordings_are_read_from_their_own_message_fields() {
    let anthropic = r#"{"type":"error","error":{"type":"invalid_request_error","message":"prompt is too long: 210000 tokens > 200000 maximum"}}"#;
    assert_eq!(
        rejected_context_window(Dialect::AnthropicMessages, None, anthropic),
        Some(Some(200_000))
    );
    let anthropic_budget = r#"{"type":"error","error":{"type":"invalid_request_error","message":"input length and `max_tokens` exceed context limit: 190000 + 20000 > 200000, decrease input length or `max_tokens` and try again"}}"#;
    assert_eq!(
        rejected_context_window(Dialect::AnthropicMessages, None, anthropic_budget),
        Some(Some(200_000))
    );
    let gemini = r#"{"error":{"code":400,"message":"The input token count (1196265) exceeds the maximum number of tokens allowed (1048576).","status":"INVALID_ARGUMENT"}}"#;
    assert_eq!(
        rejected_context_window(Dialect::GeminiGenerateContent, None, gemini),
        Some(Some(1_048_576))
    );
    let bedrock = r#"{"message":"Input is too long for requested model."}"#;
    assert_eq!(
        rejected_context_window(Dialect::BedrockConverseStream, None, bedrock),
        Some(None)
    );
    let bedrock_anthropic = r#"{"message":"The model returned the following errors: prompt is too long: 205000 tokens > 200000 maximum"}"#;
    assert_eq!(
        rejected_context_window(Dialect::BedrockConverseStream, None, bedrock_anthropic),
        Some(Some(200_000))
    );
}

#[test]
fn throughput_and_output_ceiling_sentences_are_never_verdicts() {
    let negatives = [
        // Rate limits that talk about tokens.
        "Request too large for gpt-4o in organization org-abc on tokens per min (TPM): Limit 30000, Requested 45000. The input or output tokens must be reduced in order to run successfully.",
        "Rate limit reached for gpt-4o on tokens per min (TPM): Limit 30000, Used 29000, Requested 4000. Please try again in 2s.",
        "This request would exceed the rate limit for your organization of 400,000 input tokens per minute.",
        "Too many tokens per minute for this model, please slow down.",
        "You exceeded your current quota of input tokens, please check your plan.",
        // Output-ceiling verdicts.
        "max_tokens is too large: 100000. This model supports at most 16384 completion tokens, whereas you provided 100000.",
        "max_tokens: 100000 > 64000, which is the maximum allowed number of output tokens for this model",
        "The maximum output tokens for this model is 8192.",
        "max_tokens must be less than or equal to the model's context window",
        "max_completion_tokens exceeds the maximum context length",
        // Ordinary caller errors.
        "Invalid 'messages[1].content': string too long. Expected a string with maximum length 10485760, but got a string with length 20000000 instead.",
        "Invalid 'tools[0].function.name': string too long.",
        "Request exceeds the maximum allowed number of bytes.",
        "temperature must be at most 2",
        "messages: roles must alternate between user and assistant",
        "Unsupported parameter: 'context_length' is not supported with this model.",
    ];
    for message in negatives {
        assert_eq!(verdict(&openai(message)), None, "{message}");
    }
}

#[test]
fn only_the_dialects_message_field_is_read() {
    // A window sentence anywhere but the message field (an echoed prompt,
    // a type, a param) never decides.
    let echoed = r#"{"error":{"message":"temperature must be at most 2","type":"invalid_request_error","param":"the prompt is too long and exceeds the context window"}}"#;
    assert_eq!(verdict(echoed), None);
    let wrong_field = r#"{"message":"prompt is too long: 210000 tokens > 200000 maximum"}"#;
    assert_eq!(
        rejected_context_window(Dialect::AnthropicMessages, None, wrong_field),
        None
    );
}

#[test]
fn a_stated_window_is_read_only_where_the_sentence_states_it() {
    assert_eq!(
        stated_context_window("maximum context length is 128,000 tokens"),
        Some(128_000)
    );
    assert_eq!(
        stated_context_window("this model's context window of 393216 tokens"),
        Some(393_216)
    );
    assert_eq!(
        stated_context_window("too large for model with 131072 maximum context length"),
        Some(131_072)
    );
    assert_eq!(
        stated_context_window("prompt is too long: 210000 tokens > 200000 maximum"),
        Some(200_000)
    );
    assert_eq!(
        stated_context_window("exceeds the maximum number of tokens allowed (1048576)."),
        Some(1_048_576)
    );
    // A phrase followed by no figure states none.
    assert_eq!(
        stated_context_window("the request exceeds the context window. please shorten it"),
        None
    );
    assert_eq!(stated_context_window("context length exceeded"), None);
    assert_eq!(
        stated_context_window("maximum context length is 0 tokens"),
        None
    );
}

#[test]
fn a_verdict_marks_the_failure_failover_eligible_and_never_redialed() {
    let failure = crate::errors::Failure::new(
        crate::errors::FailureClass::InvalidRequest,
        "provider rejected the request",
    )
    .with_retry(true, false);
    let marked = mark(failure, Some(393_216));
    assert!(marked.context_window_rejected);
    assert_eq!(marked.context_window_limit_tokens, Some(393_216));
    assert!(marked.failover_eligible);
    assert!(!marked.retryable_same_deployment);
}
