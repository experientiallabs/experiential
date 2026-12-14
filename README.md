# Experiential

[![gateway latency](https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2Fexperientiallabs%2Fexperiential%2Fbadges%2Fgateway-latency.json)](https://github.com/experientiallabs/experiential/actions/workflows/gateway-latency.yml?query=branch%3Amain)

Experiential is an open source gateway and router for agent workflows:

1. Use hosted, BYOK, and local models through one OpenAI-compatible API.
2. Control which users and agents can use which models, for which use cases, and how much they can spend.
3. Prepare local trace exports for inspection and reuse.
4. Work with files, write code, and produce documents with exp-code in the terminal or desktop app.

<p align="center">
  <a href="#exp-code-cli">exp-code CLI</a> |
  🌐 <a href="https://platform.experientiallabs.ai">Platform</a> |
  📚 <a href="https://platform.experientiallabs.ai/docs">Docs</a> |
  <a href="https://discord.gg/B6sM8xTVwU"><img src="https://cdn.simpleicons.org/discord/5865F2" alt="" width="16" height="16"> Discord</a>
</p>

[Commands](#commands) · [Gateway API](#using-the-api) · [Capture](#capture-traffic) ·
[Trace preparation](#prepare-traces) · [Python SDK](#python-sdk)

## Getting Started

![Experiential workspace usage dashboard showing model traffic, identities, and spend](https://raw.githubusercontent.com/experientiallabs/experiential/main/assets/experiential-workflow.png)

Start a local OpenAI-compatible gateway. On first run, the setup wizard uses the shared provider,
model, and reasoning-effort selectors, persists every selected provider connection, then shows
defaults for the public alias, identity, and `$50.00` command budget before printing a one-time key:

```bash
pip install experiential
exp
```

Use Python 3.12 or newer. In an interactive terminal, choose **Run Gateway** from the
`exp` home screen. **Setup Gateway** lets you configure or reconfigure it without starting it.
Keep the server running and use a second terminal for clients.

Choose a public alias such as `opus-5`, capture the issued key, and send a request:

```bash
export EXP_GATEWAY_KEY=...
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Authorization: Bearer $EXP_GATEWAY_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"opus-5","messages":[{"role":"user","content":"Help me"}]}'
```

By default, the gateway saves completed conversations, including prompts and tool output, in plaintext in
`.exp/gateway/traffic.db`. Start with `exp run --ghost` to skip new
[local traffic capture](./docs/reference/local_gateway_traffic.md) while keeping usage accounting.

### exp-code CLI

Run `exp code` in your project folder to start Experiential's open-source coding and cowork agent
in your terminal. It requires Node.js 22.19 or newer. Use your running local gateway or sign in
to the hosted gateway with `exp login`.

```bash
exp code                       # interactive terminal UI
exp code -p "Summarize sales.csv into report.docx"
```

exp-code is built on [Pi](https://github.com/earendil-works/pi). For print, JSON, and RPC modes,
see the [CLI guide](./agent/README.md).

`exp code` forwards arguments to the pinned agent. Use `exp code --help` for options,
`-c` to continue a session, `--model` to pick a model, `--mode json` for events, or
`--mode rpc` for a client over stdin and stdout. Inside the terminal, `/help` lists commands,
`/usage` shows cost and tokens, Ctrl+S stashes a prompt, and `/export` saves the session.

The agent can run [subagents](./agent/README.md#subagents), search the web, and use
[skills](./agent/README.md#the-extension) for documents, spreadsheets, slides, PDFs and analysis.
With a hosted key, it can also generate media and
[inspect your requests, usage, models and evaluation results](./agent/README.md#working-with-your-experiential-data).
Developers can embed the [headless runner](./agent/README.md#headless-runner).

<details>
<summary>Standalone exp-code commands</summary>

You can also [install the agent directly](./agent/README.md#install) or run `npx exp-code`.

| Command | Purpose |
| --- | --- |
| `exp-code help` | List modes, options and commands. |
| `exp-code login` | Sign in and save a key for the standalone agent. Use `--no-browser` for manual approval. |
| `exp-code whoami` or `exp-code login --status` | Check which key the agent uses. |
| `exp-code logout` | Forget the saved key locally. |
| `exp-code update` | [Update the agent](./agent/README.md#updates), extensions or model catalogs. |
| `exp-code install SOURCE`, `exp-code list` | Install an extension or list installed extensions. |
| `exp-code remove SOURCE` or `exp-code uninstall SOURCE` | Remove an extension. |
| `exp-code mcp add SERVER`, `exp-code mcp list`, `exp-code mcp remove SERVER` | Connect a command or URL, inspect tools and errors, or remove a server. See `exp-code mcp --help`. |
| `exp-code mcp login SERVER`, `exp-code mcp logout SERVER` | Sign in to an MCP server or clear its saved authorization. |

</details>

The **exp-code desktop app** is in beta for Apple Silicon Macs and x64 Linux.
[Desktop guide and downloads](./docs/reference/exp-code-desktop.md#download-and-install)

Organize and fork [project chats](./docs/reference/exp-code-desktop.md#chats-and-projects),
preview files, add [custom skills](./docs/reference/exp-code-desktop.md#skills), and approve
[GitHub and Slack tools](./docs/reference/exp-code-desktop.md#github-and-slack-connectors) once or for a chat.

Enable **Browser access** in Settings to work alongside a chat in your regular Chrome window. Either of you can open a tab.
[Use your Chrome tabs from chat](./docs/reference/exp-code-desktop.md#use-a-browser-from-chat)

## Setup / get started with the hosted gateway

`exp login` opens browser approval, saves your key in a local credential file, and syncs the
models you can access to the project's secret-free `.exp/models.toml` catalog.

Prefer a managed gateway to running one locally? The hosted platform at
[platform.experientiallabs.ai](https://platform.experientiallabs.ai) serves the same
OpenAI-compatible (and Anthropic Messages) API at `https://api.experientiallabs.ai/v1`.
See [SETUP.md](./SETUP.md) for copy-paste prompts you hand to your coding agent
(Claude Code, Cursor, Codex, and similar); the agent runs the setup for you. It
collects four prompts:

- Upload your LLM traces as telemetry: create an account instantly from your email, then pull or upload your existing LLM traces onto the platform as telemetry.
- Connect your inference provider keys (BYOK): create an account, then connect your own OpenAI, Anthropic, Gemini, Azure, Bedrock, Fireworks, or OpenRouter keys for free pass-through.
- Start calling models on the gateway: make your first `/v1` call with the OpenAI and Anthropic SDKs using an `xpl_` key, and optionally repoint your existing coding agents.
- Full onboarding: create an account instantly from your email, connect your keys, import your spend, then repoint every coding agent (Claude Code, Cursor, Codex, Aider, and similar) or Conductor at the gateway.

## Using the API

Start the local gateway with `exp` (or `exp run`); the compiled native data plane
serves every route on loopback. Connect an official OpenAI client using the issued virtual key:

```python
import os

from openai import OpenAI

with OpenAI(
    base_url="http://127.0.0.1:8000/v1", api_key=os.environ["EXP_GATEWAY_KEY"]
) as client:
    response = client.chat.completions.create(
        model="opus-5",
        messages=[{"role": "user", "content": "hello"}],
    )
```

### Gateway API

Use the gateway key and a granted alias. Available features depend on the model and its
[provider configuration](./docs/reference/providers.md#supported-providers).

| API | What you can do |
| --- | --- |
| [OpenAI-compatible](./docs/reference/gateway-architecture.md#supported-surface) | Discover aliases with `/v1/models`, stream Chat Completions at `/v1/chat/completions`, or use `/v1/responses` over HTTP or WebSocket. |
| [Anthropic](./docs/reference/gateway-anthropic-protocol.md) | Send Messages to `/v1/messages` and estimate input tokens at `/v1/messages/count_tokens`. |
| [Google Gemini](./docs/reference/gateway-google-protocol.md) | List models at `/v1beta/models` and call `generateContent`, `streamGenerateContent` or `countTokens` on a model. |
| [Embeddings and media](./docs/reference/gateway-media-surfaces.md) | Create vectors at `/v1/embeddings`, generate and edit images under `/v1/images`, synthesize speech and transcribe audio under `/v1/audio`, and manage video jobs at `/v1/videos`. |
| [Decisions](./docs/reference/providers.md#typesafe-systemone-decisions) | Ask typed questions through `/v1/systemone` or the [OpenAI Decisions API](./docs/reference/providers.md#openai-decisions-api) at `/v1/decisions`. |
| Operations | Check `/health/live` and `/health/ready`, inspect usage at `/usage` or `/usage.json`, and collect Prometheus or JSON metrics at `/metrics` or `/metrics.json`. |

For agent workflows, see [tool search](./docs/reference/gateway-tool-search.md),
[web search](./docs/reference/gateway-web-search.md), [images in chat](./docs/reference/gateway-chat-images.md),
[reasoning controls](./docs/reference/gateway-reasoning-display.md) and
[generation limits](./docs/reference/gateway-generation.md). Inspect token probabilities in
[Chat](./docs/reference/chat-logprobs.md) and [Responses](./docs/reference/responses-logprobs.md).
Use `Idempotency-Key` for Chat retries
and `previous_response_id` for Responses continuations. See the
[request and replay policy](./docs/reference/gateway-request-policy.md).

## Commands

Run `exp --help` for the top-level options. Append `--help` to a command for its arguments.
Pass `--root DIR` to the command that reads or writes local state to use a directory other
than `.exp`. See the [CLI guide](./docs/usage.md) for examples and saved files.

| Command | Purpose |
| --- | --- |
| `exp` | Open the interactive home screen. Without a terminal, start the configured gateway directly. |
| `exp run [PROJECT]` | Start on `127.0.0.1:8000`. Supply a project to serve a single frozen policy, also available as `exp --project PROJECT`. Use `--policy ID` to select an exact policy. |
| `exp login` | [Sign in and sync hosted models](#setup--get-started-with-the-hosted-gateway). |
| `exp code [ARGS...]` | [Launch the coding and cowork agent](#exp-code-cli). |
| `exp capture` | [Capture supported macOS app traffic](#capture-traffic) until Ctrl+C. |
| `exp build` | [Prepare a local trace export and preview the build stages](#prepare-traces). |
| `exp config providers` | [Configure connections and model aliases](./docs/reference/providers.md). Repeat `--provider NAME` to select providers, or use `--connection-json` and `--model-json` for scripted setup. |
| `exp config budget [USD]` | Read or set the per-command warning threshold (default $50). Gateway requests have separate monthly limits. |
| `exp config telemetry` | [Check or change aggregate product telemetry](#telemetry). |
| `exp config gateway` | Manage local gateway access, routing and spend, or call a running gateway. |

Use `exp --check` or `exp run --check` to validate readiness without listening for requests. For automation,
add `--non-interactive --json`. Set `--port`, `--max-active-requests`, `--request-timeout`
and `--graceful-timeout` on `exp run` to control the listener, concurrency and time limits.

### Use a running gateway

Set `EXP_GATEWAY_KEY` to the issued virtual key and `EXP_GATEWAY_URL` to the server's
`/v1` URL. These commands accept `--url`, `--timeout` and `--json`. Only `call` sends a
model request, which can incur charges.

```bash
exp config gateway key check                # validate the key without saving it
exp config gateway models                   # list the aliases granted to this key
exp config gateway call opus-5 "Hello"      # stream a reply, or add --json for one response
```

### Manage the local gateway

The setup wizard creates a provider connection, a public model alias, an identity, a
virtual key and a grant. A grant lets that identity use the alias. For manual setup,
start with `init` and create each resource explicitly. The commands below read or update
local state and accept `--json`. For required flags, ask the specific command for help,
such as `exp config gateway pool certify --help`.

<details>
<summary>Setup, providers and routing</summary>

The `exp config providers` picker supports Experiential Cloud, OpenAI, Anthropic, Gemini,
OpenRouter, OpenAI-compatible servers, Azure and Bedrock. For gateway-specific connections,
see the [provider reference](./docs/reference/providers.md#supported-providers) and
[OpenAI-compatible examples](./docs/reference/openai-compatible-recipes.md).

| Command | Purpose |
| --- | --- |
| `exp config gateway init` | Initialize private gateway state without creating keys or routes. |
| `exp config gateway status` | Check initialization and resource counts. |
| `exp config gateway provider add NAME --provider TYPE` | Register a credential reference or [plan sign-in](./docs/reference/providers.md#plan-connections-chatgpt-claude-and-antigravity). |
| `exp config gateway provider list` | Show provider metadata without credentials. |
| `exp config gateway provider update NAME --provider TYPE` | Replace a connection and revalidate active routes. |
| `exp config gateway provider disable NAME` | Remove an unreferenced connection from service. |
| `exp config gateway provider remove NAME` | Remove an unreferenced connection and forget its stored plan sign-in. |
| `exp config gateway alias create ALIAS` | Point an alias at `--deployment CONNECTION:MODEL --exact-model ID` or `--project PROJECT --policy ID`. |
| `exp config gateway alias list` | Show public aliases and their active revisions. |
| `exp config gateway alias update ALIAS` | Activate a new direct or project-backed revision. |
| `exp config gateway alias disable ALIAS` | Stop serving the alias. |
| `exp config gateway pool certify ALIAS` | Certify deployments of the same exact model in [failover order](./docs/usage.md#gateway-operation-and-spending) and activate the pool. |
| `exp config gateway router tags RULES --project PROJECT` | Freeze a [tag-routing policy](./docs/reference/gateway-tag-routing.md) that uses a decision model to select a candidate. Activate it with `alias create`. |

</details>

<details>
<summary>Identities, keys and access</summary>

| Command | Purpose |
| --- | --- |
| `exp config gateway identity create ID` | Create a caller identity with no grants. |
| `exp config gateway identity list` | List local callers. |
| `exp config gateway identity update ID --display-name NAME` | Change the caller's display metadata. |
| `exp config gateway identity disable ID` | Disable the caller and all its keys. |
| `exp config gateway key issue ID --key-id KEY` | Issue a key for the identity. Save it when shown or use `--output FILE` to write a new private file. |
| `exp config gateway key list` | Inspect key metadata, optionally filtered by `--identity ID`. |
| `exp config gateway key revoke KEY` | Revoke a key by its ID. |
| `exp config gateway grant add ID ALIAS` | Allow an identity to use an alias. |
| `exp config gateway grant list` | Inspect grants, optionally filtered by identity. |
| `exp config gateway grant remove ID ALIAS` | Withdraw access to one alias. |

Type `edit` at the setup wizard's defaults screen to opt into the standard
[guardrails](./docs/reference/gateway-guardrails.md) for an identity. You can also
configure [classification checks](./docs/reference/gateway-classification-guardrails.md).
Guardrails are off by default.

</details>

<details>
<summary>Usage and hard monthly limits</summary>

| Command | Purpose |
| --- | --- |
| `exp config gateway usage` | Show aggregate or per-identity usage and estimated spend without conversation content. |
| `exp config gateway budget set` | Set a limit for a team, identity, pool or deployment. Use `--replace` to change an existing limit. |
| `exp config gateway budget list` | List limits for the current UTC month or a specified `--period YYYY-MM`. |
| `exp config gateway budget remaining` | Show reserved, settled and remaining amounts for the month. |
| `exp config gateway budget reconcile` | Assign an explicit cost to each unpriced attempt for a limit. |

Limits use integer nano-USD. For example, `--limit-nano-usd 1000000000` is $1.
Unpriced attempts are allowed by default. Use `--strict-unknown-cost` on `budget set`
to block them. See [monthly budget examples](./docs/usage.md#gateway-operation-and-spending).

</details>

## Capture Traffic

Capture is designed to collect supported traces from the Codex and Claude Code desktop apps using
your existing ChatGPT or Claude subscription, while requests go directly to OpenAI or Anthropic.
It requires macOS, Python 3.13 or newer, and approval for its extension and certificate:

```bash
exp capture
```

Capture is experimental; macOS network reliability is still under investigation.

Capture reuses `exp login` or prompts you to sign in. It uploads supported traces,
including prompts, responses and tool content, across apps on the selected hosts.
Use `exp capture --verbose` for diagnostics or repeat `--domain HOST` to replace the default
hosts. Review [permissions, certificate trust and retention](./docs/usage.md#direct-provider-capture-on-macos)
before starting.

Use Experiential's gateway as middleware to control costs, enforce guardrails, and optimize quality,
costs, and speed. Leave the terminal open while you work. Press Ctrl+C to stop capture.
View your [capture telemetry](https://platform.experientiallabs.ai/api-keys?section=capture).

## Prepare traces

First, collect OpenTelemetry traces from your current agent. If you just want to try it out, grab
the public [terminal-tasks OTLP dataset](https://huggingface.co/datasets/experiential-labs/wmo-terminal-tasks-traces):

```bash
curl -L -o traces.otel.jsonl \
  https://huggingface.co/datasets/experiential-labs/wmo-terminal-tasks-traces/resolve/540883e451dc13d34fb50fdd36b143cb0f1fb0db/traces.otel.jsonl
```

Use the same source and project to preview preparation and save the result.

```bash
exp build --help
exp build prepare support-agent --traces traces.otel.jsonl --source otlp --dry-run
exp build prepare support-agent --traces traces.otel.jsonl --source otlp
```

`prepare` normalizes and redacts the export without provider calls, then saves canonical
evidence, a quality report, and an immutable checkpoint. Dry-run parses locally, quotes $0,
and writes no durable state. Repeating the same source, policy, and implementation reuses
the exact result.

Use `--source` to declare the [JSON or JSONL format](./docs/reference/ingest.md).
Supported sources are `braintrust`, `chat-json`, `experiential`, `langfuse`, `langsmith`,
`mastra`, `otel-genai`, `otlp`, `phoenix` and `posthog`. Redaction targets credentials.
Other sensitive text can remain. The command prints the checkpoint ID and report path.
See [local project state](./docs/usage.md#local-project-state) for storage and backup details.

The remaining commands are stubs. `analyze`, `ground`, `sample`, and `export` report
that they are unavailable. `exp build run` checks all five stages before writing anything.

| Build command | Purpose and availability |
| --- | --- |
| `exp build prepare PROJECT --traces FILE --source FORMAT` | Available. Save cleaned traces, mappings, exclusions and a checkpoint. |
| `exp build analyze PROJECT` | Planned. Tag traces and group shared environments. |
| `exp build ground PROJECT` | Planned. Derive simulation rules, memory and context for each environment. |
| `exp build sample PROJECT` | Planned. Create tasks with objectives and grading rubrics. |
| `exp build export PROJECT` | Planned. Package runnable Harbor tasks. |
| `exp build run PROJECT --traces FILE --source FORMAT` | Preflight only. A blocked stage prevents the entire run from writing checkpoints. |

All six accept `--dry-run` and `--root DIR`. A blocked preview exits with a nonzero status.
Unavailable stages report an unknown cost.

## Python SDK

- Manage model metadata with `exp.ModelCatalog` and construct clients with
  [`exp.RuntimeModelCatalog`](./docs/reference/providers.md).
- Load a frozen router with `exp.load_project_router(project, root)` or use
  `with exp.load_router(project) as client:` for an OpenAI client backed by a private local gateway.
- [Read exports and stored gateway traces](./docs/reference/ingest.md#stored-evidence)
  or [pull authorized PostHog traces](./docs/reference/ingest.md#authorized-posthog-hogql-pull).
- [Plan and execute preparation](./docs/usage.md#staged-environment-build) on a local file
  with `exp.build.service`. Use `exp.ProjectStore` to access saved artifacts.
- Applications embedding the gateway can supply a [capture destination](./docs/reference/gateway_capture.md),
  enable [batch and file APIs](./docs/reference/providers.md#batch-providers-for-embedded-gateways),
  or configure [prefix caching](./docs/reference/gateway-automatic-vertex-cache.md).
  [Cross-model chains](./docs/reference/model-chains.md) require a host that enforces their policies.

## Telemetry

Anonymous aggregate PostHog product telemetry is enabled by default. It never includes prompts,
traces, actions, observations, paths, model names, credentials, or raw customer content.

```bash
exp config telemetry status
exp config telemetry disable
exp config telemetry enable
```

The preference is stored locally in `.exp/settings.toml`.
It is independent of local gateway traffic storage and `exp capture` uploads.
`EXP_TELEMETRY=0` or `DO_NOT_TRACK=1` overrides the preference for the process.

## Development

Use Python 3.13 or newer for the full test suite and a Rust toolchain to build the native
gateway from a checkout. See [release scope](./docs/release-scope.md) for supported features
and [the documentation index](./docs/README.md) for the detailed references.

```bash
uv sync --extra dev
uv run ruff format --check .
uv run ruff check .
uv run ty check
uv run pytest -q
```

Repository and documentation conventions live in [AGENTS.md](./AGENTS.md).
