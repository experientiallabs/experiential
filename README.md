# Experiential

[![gateway latency](https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2Fexperientiallabs%2Fexperiential%2Fbadges%2Fgateway-latency.json)](https://github.com/experientiallabs/experiential/actions/workflows/gateway-latency.yml?query=branch%3Amain)

Experiential is an open source gateway and router for agent workflows:

1. Use hosted, BYOK, and local models through one OpenAI-compatible API.
2. Control which users and agents can use which models, for which use cases, and how much they can spend.
3. Build simulations from production traffic and compare model quality, speed, and cost.

<p align="center">
  <a href="#exp-code-cli">exp-code CLI</a> |
  🌐 <a href="https://platform.experientiallabs.ai">Platform</a> |
  📚 <a href="https://platform.experientiallabs.ai/docs">Docs</a> |
  <a href="https://discord.gg/B6sM8xTVwU"><img src="https://cdn.simpleicons.org/discord/5865F2" alt="" width="16" height="16"> Discord</a>
</p>

## Getting Started

![Experiential workspace usage dashboard showing model traffic, identities, and spend](https://raw.githubusercontent.com/experientiallabs/experiential/main/assets/experiential-workflow.png)

Start a local OpenAI-compatible gateway. On first run, the setup wizard uses the shared provider,
model, and reasoning-effort selectors, persists every selected provider connection, then shows
defaults for the public alias, identity, and `$50.00` command budget before printing a one-time key:

```bash
pip install experiential
exp
```

Choose a public alias such as `opus-5`, capture the issued key, and send a request:

```bash
export EXP_GATEWAY_KEY=...
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Authorization: Bearer $EXP_GATEWAY_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"opus-5","messages":[{"role":"user","content":"Help me"}]}'
```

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

The **exp-code desktop app** is in beta for Apple Silicon Macs and x64 Linux.
[Desktop guide and downloads](./docs/reference/exp-code-desktop.md#download-and-install)

Enable **Browser access** in Settings to work alongside a chat in your regular Chrome window. Either of you can open a tab.
[Use your Chrome tabs from chat](./docs/reference/exp-code-desktop.md#use-a-browser-from-chat)

## Setup / get started with the hosted gateway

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

## Capture Traffic

Capture is designed to collect supported traces from the Codex and Claude Code desktop apps using
your existing ChatGPT or Claude subscription, while requests go directly to OpenAI or Anthropic.
It requires macOS, Python 3.13 or newer, and approval for its extension and certificate:

```bash
exp capture
```

Capture is experimental; macOS network reliability is still under investigation.

Use Experiential's gateway as middleware to control costs, enforce guardrails, and optimize quality,
costs, and speed. Leave the terminal open while you work. Press Ctrl+C to stop capture.
View your [capture telemetry](https://platform.experientiallabs.ai/api-keys?section=capture).

## Evaluate from Traffic

First, collect OpenTelemetry traces from your current agent. If you just want to try it out, grab
the public [terminal-tasks OTLP dataset](https://huggingface.co/datasets/experiential-labs/wmo-terminal-tasks-traces):

```bash
curl -L -o traces.otel.jsonl \
  https://huggingface.co/datasets/experiential-labs/wmo-terminal-tasks-traces/resolve/540883e451dc13d34fb50fdd36b143cb0f1fb0db/traces.otel.jsonl
```

The build pipeline exposes five stages: `prepare`, `analyze`, `ground`, `sample`, and
`export`. Each stage accepts a project name, `--root`, and `--dry-run`; `run` previews or
attempts the complete pipeline:

```bash
exp build --help
exp build prepare support-agent --traces traces.otel.jsonl --source otlp --dry-run
exp build prepare support-agent --traces traces.otel.jsonl --source otlp
exp build run support-agent --traces traces.otel.jsonl --source otlp --dry-run
```

`prepare` normalizes and redacts the export without provider calls, then saves canonical
evidence, a quality report, and an immutable checkpoint. Dry-run parses locally, quotes $0,
and writes no durable state. Repeating the same source, policy, and implementation reuses
the exact result.
The four downstream stages remain unavailable; `run` checks them before writing anything.
A prepare checkpoint alone does not create runnable environments or evaluation scenarios.

For an already prepared project, compare configured models on its saved scenarios:

```bash
exp eval support-agent --models MODEL_A,MODEL_B
```

## Telemetry

Anonymous aggregate PostHog product telemetry is enabled by default. It never includes prompts,
traces, actions, observations, paths, model names, credentials, or raw customer content.

```bash
exp config telemetry status
exp config telemetry disable
exp config telemetry enable
```

The preference is stored locally in `.exp/settings.toml`.

## Development

```bash
uv sync --extra dev
uv run ruff format --check .
uv run ruff check .
uv run ty check
uv run pytest -q
```

Repository and documentation conventions live in [AGENTS.md](./AGENTS.md).
