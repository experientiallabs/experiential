# Gateway-executed web search

Gateway-executed web search covers every route that has no provider-native search. A caller
asks for it in any of the public spellings (Chat `web_search_options`, the OpenRouter
`plugins: [{"id": "web"}]` object or `:online` model suffix, a Responses `web_search` /
`web_search_preview` tool, an Anthropic `web_search_*` server tool); each decodes to one
canonical `GatewayRequest.web_search` (`exp/runtime/gateway/web_search/contracts.py`), which
joins replay identity like every other answer-changing field. After the route is admitted
(`exp/runtime/gateway/web_search/plan.py`): a route whose every rung serves the spelling natively
(all-Responses for the Responses tool, all-Anthropic for the server tool) keeps the provider's own
search untouched; otherwise the control plane runs ONE search against the configured backend
(`exp/runtime/gateway/web_search/backend.py`; Exa when `EXA_API_KEY` is set, or a host-supplied
backend on `NativeControlPlane(web_search=...)`), bounded by eight seconds and the request
deadline, for the latest user turn's text. The ranked results are injected as one instruction
`system` turn placed after the leading instructions (never `developer`: a compatible rung may lack
that capability),
so token reservations already count them and every wire dialect carries them; the
provider-native search carriers are stripped so a mixed route answers from the same evidence.
Admission then tells the data plane `{"web_search": {"query", "requests", "results": [{"url",
"title"}]}}`, and the encoders cite every result URL that appears in the final text:
`url_citation` annotations on Chat (`choices[].message.annotations`, one trailing
`delta.annotations` chunk when streaming) and Responses (`output_text.annotations` plus
`response.output_text.annotation.added` events), and synthesized `server_tool_use` /
`web_search_tool_result` blocks ahead of the answer on Messages. The count reaches settlement as
`web_search_requests` (`usage.server_tool_use_details.web_search_requests` on the OpenAI
surfaces, `usage.server_tool_use.web_search_requests` on Messages) so a host can bill the search.
Without a backend, or when the vendor fails or times out, the turn still serves and the drop is
disclosed (`web_search->dropped(search_unavailable|search_failed|no_query)`); a search never
fails a request.

## Request spellings

| Surface | Spelling | Native pass-through when |
|---|---|---|
| Chat Completions | `web_search_options: {search_context_size, user_location}` | never (the gateway always runs it) |
| Chat Completions | `plugins: [{"id": "web", "max_results", "search_prompt", "include_domains", "exclude_domains"}]` | never |
| Chat + Responses | model name suffix `:online` (stripped before alias authorization) | never |
| Responses | `tools: [{"type": "web_search" | "web_search_preview" | dated variants, "search_context_size", "filters": {"allowed_domains"}}]` | every rung is `openai_responses` |
| Messages | `tools: [{"type": "web_search_20250305" (or newer), "name", "max_uses", "allowed_domains" \| "blocked_domains", "user_location"}]` | every rung is `anthropic_messages` |

`search_context_size` maps to 3 / 5 / 8 results (`low` / `medium` / `high`); the plugin's
`max_results` wins when present; the ceiling is 10. Allowed and blocked domains are mutually
exclusive (the provider's rule) and are forwarded to the vendor as include/exclude filters.

## Response shapes

* Chat: `choices[0].message.annotations[]` of `{"type": "url_citation", "url_citation": {"url",
  "title", "start_index", "end_index"}}` (character offsets into the final text, one entry per
  citation: a literal result URL, or a bracketed result number such as `[2]` or `[1, 3]` that
  the injected frame numbers the results with); when streaming, one chunk carrying
  `delta.annotations` precedes the finish chunk. `usage.server_tool_use_details.web_search_requests` counts the search.
* Responses: the message's `output_text` part carries flat `{"type": "url_citation", "url",
  "title", "start_index", "end_index"}` annotations, each announced by a
  `response.output_text.annotation.added` event before `response.output_text.done`;
  `usage.server_tool_use_details.web_search_requests` counts the search.
  When the gateway runs the search, the output leads with a `web_search_call` item (`id`
  `wsgw_...`, `status: "completed"`, `action: {"type": "search", "query"}`), exactly where a
  native route streams its own, and `include: ["web_search_call.action.sources"]` adds
  `action.sources` (`{"type": "url", "url"}` per injected result). On a native Responses route
  the selector is forwarded and the provider's relayed item carries its sources. A replayed
  `wsgw_` item is the gateway's own output, so the decoder drops it before validation on every
  route; a provider's replayed `web_search_call` is never judged against the SDK's action enum
  (Codex echoes action types the SDK does not list) and forwards byte-for-byte to a native
  Responses route, while every other route refuses hosted items by name.
* Messages: a `server_tool_use` block (`name: "web_search"`, `input: {"query"}`) and a
  `web_search_tool_result` block (`web_search_result` entries with `url`, `title`, an empty
  `encrypted_content`, `page_age: null`) precede the answer; `usage.server_tool_use.web_search_requests`
  counts the search.

## Configuration and disclosure

`EXA_API_KEY` binds the Exa backend (`EXA_SEARCH_URL` may point at a proxy or a loopback fixture;
only https or loopback origins are accepted). A host may pass any `WebSearchBackend` to
`NativeControlPlane(web_search=...)`. Without a backend the ask is dropped with
`web_search->dropped(search_unavailable)`; a vendor failure or timeout (8 s, bounded by the request
deadline, enforced by the gateway even for a backend that ignores it) yields
`web_search->dropped(search_failed)`; a request with no user text yields
`web_search->dropped(no_query)`. A search TOOL declaration (the Responses `web_search` tool, the
Anthropic `web_search_*` server tool) is an offer the model may decline, and agents such as Codex and
Claude Code re-declare it on every step of their loop; the gateway therefore pre-searches only on a
turn that opens with caller input, never on a turn whose latest input answers a tool call (a tool
result, or user text split off the same Anthropic tool-result turn), disclosing
`web_search->dropped(tool_loop)`. The plugin, the `:online` suffix and Chat `web_search_options`
promise one search per request and keep it on every turn. A `tool_choice` that named the replaced search tool (or demanded
"any tool" when the search was the only one) is cleared with
`tool_choice->cleared(no_serviceable_tool)`. In every case the turn still serves and no search is billed.

## Settlement

The data plane reports `web_search_requests` on the finalizing settlement only, so a failed rung
followed by the winner never bills the search twice; the hosted ledger receives it through the
feature-probed `finish_attempt(web_search_requests=...)` keyword and prices it. Beside the count the
same settlement carries `web_search_results` (the results the search returned) and, when the vendor
reported it, `web_search_cost_nano_usd` (Exa's `costDollars.total`, parsed by the backend and
discarded when missing, negative, non-finite or above $1); both land on the settled
`GatewayUsage`, absent fields meaning unreported, so a host can measure its search expense. The engine's local
SQLite ledger accepts the count and does not yet price it.

## Provider-run web search

A route with native search runs the provider's own tool instead, and the provider bills each search
per call beside the tokens (OpenAI: $10 per 1,000 calls for `web_search`, $10 or $25 for
`web_search_preview` on reasoning or other models; the search content it feeds the model is
already inside the reported input tokens). The OpenAI Responses normalizer counts the completed
`web_search_call` items whose action is a search (an item without an action is the preview tool's
search; `open_page` and `find_in_page` are not billed) and stamps the count on that attempt's usage
as `provider_web_search_calls`, on completed, incomplete and failed terminals alike. It is a
per-attempt meter, absent at zero, and independent of `web_search_requests`. A host prices it at
the lane card's `GatewayTokenPrices.web_search_call_nano_usd`
(`ledger_valuation.provider_web_search_cost_nano_usd`); a card without the fee prices it at zero.
Chat Completions reports no search count, so search-preview Chat models are not metered here.
