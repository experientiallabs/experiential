# Release scope

The supported surfaces are the CLI, Python package, exp-code and the native gateway.

## Upgrading from 0.7 to 0.8

- Save your original traces before upgrading. Start a fresh project and
  [prepare the traces](usage.md#staged-environment-build) with `exp build prepare`.
  Previous simulation bundles cannot be resumed as build checkpoints.
- Replace imports from `exp.simulation` with the relevant stages in `exp.build`.
  Use [`exp eval run`](usage.md#evaluate-harbor-tasks) for Harbor tasks or
  [`exp eval judge`](usage.md#judge-recorded-attempts) for recorded attempts.
  Python callers can use `exp.eval` with their own trial runtime.
- `exp optimize` and `exp.optimize` have been removed. Finish training or
  router fitting in an isolated 0.7 installation before upgrading. The gateway
  can still execute frozen policies whose inputs pass validation.

## Supported and verified

- Root CLI commands are exactly `build`, `capture`, `code`, `config`, `eval`, `login`, and `run`. An invocation with no subcommand
  opens the default gateway home screen.
- `exp build` exposes `prepare`, `analyze`, `ground`, `sample`, `export`, and `run`.
  `prepare PROJECT --traces FILE --source FORMAT` deterministically normalizes and redacts
  local exports without provider calls. Prepare and Run also accept retained gateway
  captures with an explicit identity or an existing project import by ID. Dry-run quotes $0 for Prepare,
  and creates no durable state. Labeled exports form one corpus containing source mappings,
  requests including unanswered prompts, model inputs and outcomes, tool evidence,
  leakage groups and quality reports. Personal identifier detection is heuristic.
  A private bundle can transfer a verified checkpoint and its sanitized import.
  Source declarations, content, policy and producer govern exact reuse across paths. Usable traces can
  be published with explicit exclusions, but zero accepted traces create no project state.
  Prepare preserves the project configuration and stops after publishing the trace evidence.
  `analyze PROJECT --input PREPARE_CHECKPOINT` groups requests using tool embeddings and
  state decisions by default. A third level supplies Ground with state change hints.
  Actor checks judge whole requests and only tag results needed for compression.
  Actor scores are independent of grouping. All new decision passes use `clef`.
  Analyze supports read-only cost previews, resumable work, selective
  recomputation and private transfer. The loopback integration uses controlled model
  responses. It checks execution and preservation of evidence. Model quality and
  production pricing remain deployment-specific.
  `ground` compiles family rules and indexes recorded transitions. Review is disabled
  by default. Optional advisory and blocking probes measure replay of recorded examples.
  `sample` selects recorded requests and authors private tasks by default. The Python
  SDK accepts supplied scenarios alone or alongside recordings. Callers can add checks
  to generated rubrics or supply complete grading policies. Fully supplied cases require
  no authoring call. Only frozen tasks can proceed to Harbor export. Structural validation
  cannot guarantee simulation or grading accuracy.
- `exp login` opens the Platform approval flow for Experiential Cloud, stores the returned
  organization key in the user-data credential file, and synchronizes the authenticated account's
  hosted provider/model identities into the secret-free project catalog; no credential value is
  written to the project.
- `exp capture` is an experimental foreground macOS HTTPS collector on Python 3.13+ with normal
  Platform login, streamed OpenAI/Anthropic protocol capture, asynchronous trace uploads, and
  bounded private retry files. It uses pinned Experiential mitmproxy forks and defaults to supported
  provider hosts across all apps, with an optional exact-host override. The signed Mitmproxy
  Redirector app and its approved Network Extension own interception. Capture does not edit
  hosts, DNS, or system proxy settings and has no reset subcommand. Each selected host set gets
  a CA with critical certificate-level name constraints and persistent current-user SSL trust.
  Explicit client certificate rejection switches the affected process and
  host to encrypted pass-through for the run; missing process identity or exhausted capacity
  uses an explicit host-wide exclusion. Other capture continues, and the terminal names excluded
  targets and retains a partial-capture indicator. Backend failure still stops Capture. A quiet
  DNS guard checks selected providers before startup, stops after repeated lookup failures, and
  checks recovery after shutdown. The native selector excludes the macOS DNS responder process,
  but app-attributed DNS can still be intercepted. macOS UDP sockets follow application closure
  rather than idle expiry, and native EOF releases their forwarding tasks. A separate watchdog
  is armed before interception and disables it when the owner exits or its heartbeat expires.
  Live Codex capture, idle DNS reuse, owner crash, frozen-owner recovery, restart, and Ctrl+C
  shutdown have been exercised. These tests do not establish universal client compatibility or
  guaranteed network recovery. Fork distributions must be published before a package release;
  development checkouts use immutable source pins.
- The local gateway supports explicit provider references, identities, virtual keys, grants,
  singleton and certified ordered exact-model pools, frozen-project aliases, bounded precommit
  provider fallback, Chat Completions, Responses (over HTTP and as the Responses-over-WebSocket
  transport on the same route), bounded in-memory continuation and replay,
  content-free SQLite accounting, monthly integer nano-USD enforcement, loopback-only health
  and usage views, and optional identity-scoped guardrails that stay off until a policy is
  assigned. The bundled standard classifier pack is also default-off and is enabled only
  when one organization and identity opts in and binds an adapter for every capability.
- Native `POST /v1/systemone` serves TypeSafe decision requests with `noul`, `choice`, and
  `score` questions and typed answers, independently of conversational APIs. Admission requires
  a direct exact-model pool, explicit `gateway.capabilities.supports_decisions`, a known
  nonnegative input token rate, and output token rate zero. Requests are bounded to 32 questions,
  64 choice or 10 score criteria, and 262,144 bytes. Accounting reserves bounded per-question
  estimates, not provider-enforced output limits, and settles only provider-reported usage.
- Native `POST /v1/decisions` serves OpenAI Decisions API requests (`predicate`, `choice`, and
  `score` questions over text or inline base64 images) on the same decisions surface, through
  direct OpenAI deployments that declare decisions support and price output at zero, billed on
  reported input tokens. A Gemini deployment serving `gemini-decision-1` serves the same request
  shape through Google's Decisions API: the body is translated, the answer translated back, and
  what Google cannot express (choice values that are not Google option keys) is a typed 400 before dispatch.
  Real Rust HTTP and SQLite tests cover all answer types, authentication, unsupported inputs,
  missing or invalid usage, certified 401 fallback, cancellation, timeout, and content-free accounting.
- The no-subcommand default gateway launch, the direct `exp run [PROJECT]` form, and the
  `exp --project PROJECT [--ghost]` compatibility form are installed-wheel surfaces. Gateway
  startup is provider-idle and requires explicit authority.
- The installed-wheel gateway lane uses real SQLite, a real subprocess listener, a real loopback
  upstream, and OpenAI `3.0.0`. It covers `OpenAI` and `AsyncOpenAI` across Chat Completions and
  Responses, with both stream and non-stream requests. HTML and JSON usage are checked for the same
  per-identity accounting values. The same lane measures default SDK retries against physical
  attempts, provider-authentication fallback, refusal policy, post-commit no-switch, restart and
  replay behavior, revocation, cancellation, WAL mode, and mixed `host_managed`/
  `customer_managed` cost attribution that remains frozen across restart and catalog replacement.
- Real-SQLite monthly budget evidence covers atomic concurrent reservations, provider-only route
  exhaustion, shared identity quota errors, billable failure and crash retention, retry and
  fallback accounting, keyed replay without duplicate spend, explicit schema migration, and UTC
  month rollover without a reset job. The real loopback waterfall is configured through the
  interactive-capable CLI and returns OpenAI `insufficient_quota` after shared exhaustion.
- Deterministic source-level certification additionally covers selection-only project routing,
  authentication-circuit open/skip/recovery, concurrent multi-identity key revocation and alias
  revision activation, and atomic rollback of a failed legacy SQLite migration.
- One content and secret canary scanner covers the gateway database, live WAL, migration backups
  when present, catalog snapshots, stdout, stderr, logs, usage responses, and HTTP error bodies.
- Python callers can prepare traces through `exp.build.service` and load gateway selectors
  with `exp.load_project_router` and `exp.load_router`.
- `exp eval run` runs single-step Linux Harbor tasks using a separate Harbor 0.25.0
  executable and local Docker. It records simulator revisions, original rewards,
  available actor evidence and per-check findings from portable simulations.
  `exp eval judge` can replay matching findings from a simulation export and grade
  saved JSON or JSONL with local rules or an explicit gateway judge. Scalar receipts
  alone cannot support fresh text judgments. Model quality requires separate testing.
- The Python package `exp.eval` also compares models on supplied tasks. The caller provides
  a versioned trial runtime and grader with per-operation cost bounds. Runs retain completed
  trials and grades for replay and export JSON evidence and JSONL rollouts. Comparisons
  use only task and repeat pairs with a score and a known candidate cost for every model.
- The installed-wheel checks validate the prepare checkpoint and its referenced artifact,
  including the producer revision and input manifest digests.

## Gateway provider evidence matrix

This table separates deterministic protocol evidence from hosted calls that need account
credentials. `Not run` means exactly that; it is not inferred from fixture coverage.

| Provider surface | Deterministic evidence in this release | Credential-gated live evidence |
|---|---|---|
| OpenAI | Native Responses fixtures for text, tool arguments, usage, cancellation, and refusal; all eight official SDK quadrants run against the installed local gateway | Not run; requires an OpenAI credential |
| Anthropic | Native Messages fixtures for text, tool arguments, usage, cancellation, and refusal through both public gateway surfaces | Not run; requires an Anthropic credential |
| Generic OpenAI-compatible | Real loopback upstream through the installed gateway; text, tool arguments, usage, cancellation, and refusal contracts | Not run; requires a compatible hosted endpoint and credential |
| Azure OpenAI | Compatible-adapter fixtures for text, tool arguments, usage, cancellation, and refusal | Not run; requires Azure endpoint and credential |
| OpenRouter | Compatible-adapter fixtures for text, tool arguments, usage, cancellation, and refusal | Not run; requires OpenRouter credential |
| Gemini | Native fixtures for text, structured complete function arguments, usage, cancellation, and refusal | Not run; requires Gemini credential |
| Amazon Bedrock | Native EventStream fixtures for text, incremental tool arguments, usage, bounded cancellation, refusal, and single dispatch | Not run; requires an authorized AWS account and region |
| TypeSafe SystemOne | Real Rust HTTP listener and SQLite with a synthetic loopback upstream; three typed answer forms, exact token settlement, error validation, certified 401 authentication fallback, cancellation, and timeout | Direct TypeSafe API smoke with synthetic input succeeded for all three question types on 2026-09-16; no hosted-gateway or deployed-fleet verification |

The machine-readable dated conversational matrix is
`exp/runtime/gateway/provider_certification.py`. Its live cells remain
`not_run_requires_credentials`; the separate TypeSafe smoke above does not certify those cells.
Gemini complete structured function arguments are explicitly not labeled as provider-byte
incremental tool-argument streaming. A direct TypeSafe success verifies that request and its
reported usage, not account limits, price-invoice agreement, production availability, or latency.

## Explicitly excluded

- System-wide Capture has not been certified against live Codex or Claude Code sessions. Their
  process trust stores and existing connections may require configuration or a restart. The
  signed macOS Network Extension requires user approval; synthetic tests do not establish that
  a real machine has approved it. The feature does not bypass certificate pinning or claim
  complete capture of unselected domains or unsupported protocols.

- There is no budgets dashboard. Monthly allocation management and remaining-allocation reporting
  are explicit interactive or non-interactive CLI operations.

- Model training and router fitting are not supported. Configure a direct alias or a tag-rules
  policy. The gateway checks the immutable inputs of frozen project policies before serving.
  Use a fresh project for configurations that this release rejects.
- Deterministic gateway certification uses a real loopback upstream and local SQLite. The
  conversational provider matrix's live cells did not run. Neither these fixtures nor the one
  direct TypeSafe smoke establishes hosted-gateway availability, account limits, or invoice accuracy.
- SystemOne has no chat or Responses conversion, streaming, tools, generation controls, project
  selection, chat guardrail processing, continuation, or idempotency replay. An inbound
  `Idempotency-Key` is ignored, so a repeat submission is a new request. Execution is capped at
  eight certified deployments and one dispatch each, with no same-rung or throttle redials;
  HTTP 402/429/529, ambiguous transport outcomes, and malformed answers are terminal unknown outcomes
  that keep their monetary hold rather than automatically retrying or failing over. Only HTTP
  400/401/403/404/422 establish a known rejection eligible to release that hold.

These exclusions are product boundaries, not evidence that the corresponding hosted services are
unsafe or unsupported forever. Any future claim requires separately authorized, finite-budget,
denominator-preserving evidence.
