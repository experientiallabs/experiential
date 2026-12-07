# Experiential

[![gateway latency](https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2Fexperientiallabs%2Fexperiential%2Fbadges%2Fgateway-latency.json)](https://github.com/experientiallabs/experiential/actions/workflows/gateway-latency.yml?query=branch%3Amain)

Experiential is an open source gateway and router for agent workflows:

1. Use hosted, BYOK, and local models through one OpenAI-compatible API.
2. Control which users and agents can use which models, for which use cases, and how much they can spend.
3. Turn production traffic into a custom router or model optimized for quality, speed, and cost.

<p align="center">
  <a href="#exp-code-desktop">Desktop app</a> |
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

### EXP Code desktop

Work with the open-source EXP Code agent in a desktop app. Choose a folder, ask it to read
files, write code, or create documents, and follow its work in chat.

**[Desktop downloads](https://github.com/experientiallabs/experiential/releases?q=EXP+Code+desktop&expanded=true)** · **[Installation guide](./docs/reference/exp-code-desktop.md#download-and-install)**

| Platform | Installer |
| --- | --- |
| macOS, Apple Silicon | `.dmg` (recommended) or `.zip` |
| Linux, x64 | `.deb` for Debian/Ubuntu or `.AppImage` |

Install the app, open **EXP Code**, and choose **Sign in with Experiential**. Then choose a
folder, select a model, and start a conversation. The app includes its runtime; no source
checkout or separate Node.js or Python installation is needed to launch it. Tools your project
uses may need their own installation. Files and commands run on your computer; model requests use the remote
Experiential gateway.

Prefer a terminal? See [the EXP Code CLI](#coding-agent).

## Setup / get started with the hosted gateway

Prefer a managed gateway to running one locally? The hosted platform at
[platform.experientiallabs.ai](https://platform.experientiallabs.ai) serves the same
OpenAI-compatible (and Anthropic Messages) API at `https://api.experientiallabs.ai/v1`.
The platform's playground also has an Agent mode: pick any tool-calling model and it works on its own sandboxed computer (files, code, web search, Word/Excel/PowerPoint/PDF deliverables), built on a fork of the [pi](https://github.com/earendil-works/pi-mono) agent harness.
See [SETUP.md](./SETUP.md) for copy-paste prompts you hand to your coding agent
(Claude Code, Cursor, Codex, and similar); the agent runs the setup for you. It
collects four prompts:

- Upload your LLM traces as telemetry: create an account instantly from your email, then pull or upload your existing LLM traces onto the platform as telemetry.
- Connect your inference provider keys (BYOK): create an account, then connect your own OpenAI, Anthropic, Gemini, Azure, Bedrock, Fireworks, or OpenRouter keys for free pass-through.
- Start calling models on the gateway: make your first `/v1` call with the OpenAI and Anthropic SDKs using an `xpl_` key, and optionally repoint your existing coding agents.
- Full onboarding: create an account instantly from your email, connect your keys, import your spend, then repoint every coding agent (Claude Code, Cursor, Codex, Aider, and similar) or Conductor at the gateway.

## Using the API

Start the local gateway with `exp` (or `exp run`); the compiled native data plane
serves every route on loopback. From Python, load a fitted project router as an
official OpenAI client backed by its own private gateway:

```python
import exp

with exp.load_router("my-project") as client:
    response = client.chat.completions.create(
        model="my-project",
        messages=[{"role": "user", "content": "hello"}],
    )
```

## Coding Agent

`exp code` runs [exp-code](./agent/README.md), Experiential's open-source coding and cowork
agent built on [Pi](https://github.com/earendil-works/pi). It needs Node.js 22.19 or newer and
uses your running local gateway, or the hosted gateway after `exp login`:

```bash
exp code                       # interactive terminal UI
exp code -p "Summarize sales.csv into report.docx"
```

Every argument goes to exp-code, so its print, JSON, and RPC modes work through `exp code` too.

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

## Optimize from Traffic

First, collect OpenTelemetry traces from your current agent. If you just want to try it out, grab
the public [terminal-tasks OTLP dataset](https://huggingface.co/datasets/experiential-labs/wmo-terminal-tasks-traces):

```bash
curl -L -o traces.otel.jsonl \
  https://huggingface.co/datasets/experiential-labs/wmo-terminal-tasks-traces/resolve/540883e451dc13d34fb50fdd36b143cb0f1fb0db/traces.otel.jsonl
```

Then build a project. The build command walks you through providers,
models, and budget, and asks for your trace file:

```bash
# Build simulation from your agent traces and optimize a router against it
exp build support-agent
```

After collecting traces from your router, fine-tune an open source model you own using
[Tinker](https://tinker.thinkingmachines.ai/).

```bash
exp optimize model support-agent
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
