# OpenAI-compatible connection recipes: Fireworks, Modal, and Malibu

The gateway's `openai-compatible` provider family serves every endpoint that speaks the
OpenAI Chat Completions SSE protocol, selected purely by `base_url`. Fireworks,
Modal-deployed endpoints, and Malibu are three such services. They are deliberately
connection recipes rather than new provider names: the provider vocabulary is a frozen
contract shared by catalog validation, provider setup, the certification matrix, and the
CLI, so an endpoint that differs from the generic adapter only by its base URL never widens
that vocabulary.

Every command and constant below is verified against the current tree by
`exp/cli/tests/openai_compatible_recipes_test.py`.

## Fireworks AI

Fireworks serves its hosted models at one fixed base URL:

```text
https://api.fireworks.ai/inference/v1
```

Authentication uses a bearer key. Keep the key in an environment variable (the catalog
stores only the variable name, never the value), and use the Fireworks model ID form
`accounts/fireworks/models/<model-name>`.

```bash
export FIREWORKS_API_KEY=...   # from https://app.fireworks.ai

exp config gateway init --root ROOT --json
exp config gateway provider add fireworks \
  --provider openai-compatible \
  --base-url https://api.fireworks.ai/inference/v1 \
  --credential-env FIREWORKS_API_KEY \
  --root ROOT --non-interactive --json
```

Then bind one exact model as a direct alias. The capability flags are the template for a
current Fireworks chat model: most support tools (streamed as incremental arguments, which
the gateway needs to serve tools on an openai-compatible route) and structured output, and none
require developer messages. Confirm the flags and the nano-USD prices per million tokens against
the Fireworks model page before authoring, because the gateway treats both as frozen
authority for routing and accounting.

The `--deployment` model segment is the exact provider-side spelling with its slashes;
`--exact-model` is your stable logical model identity and must use lowercase components
separated by `.`, `_`, or `-` (for example `llama-v3p1-70b-instruct`).

```bash
exp config gateway alias create coding \
  --deployment fireworks:accounts/fireworks/models/llama-v3p1-70b-instruct \
  --exact-model llama-v3p1-70b-instruct \
  --supports-tools --supports-streaming-tool-arguments --supports-structured-output \
  --input-price 900000 --output-price 900000 \
  --pricing-source "https://fireworks.ai/pricing" \
  --root ROOT --non-interactive --json

exp config gateway identity create default --root ROOT --non-interactive --json
exp config gateway grant add default coding --root ROOT --non-interactive --json
exp config gateway key issue default --key-id key-one --root ROOT --json
exp --root ROOT --check --non-interactive --json
```

`exp --check` proves readiness without a paid call; drop `--check` to serve, then use
the caller loop (`exp config gateway key check`, `models`, and `call`) against the live
gateway.

## Modal

Modal endpoints are org-deployed web apps (for example a vLLM server deployed with
`modal deploy`), so there is no default base URL: every deployment has its own hostname
of the form `https://<workspace>--<app-label>.modal.run`, and the connection fails closed
at startup until an explicit `base_url` is configured. Point `base_url` at the path that
serves the OpenAI protocol, typically the `/v1` suffix, and reference whatever bearer
token the deployment enforces (Modal proxy-auth tokens or an app-defined API key).

```bash
export MODAL_API_KEY=...       # the token your Modal deployment checks

exp config gateway provider add modal-vllm \
  --provider openai-compatible \
  --base-url https://WORKSPACE--APP_LABEL.modal.run/v1 \
  --credential-env MODAL_API_KEY \
  --root ROOT --non-interactive --json

exp config gateway alias create local-serve \
  --deployment modal-vllm:SERVED_MODEL_ID \
  --exact-model served-model-id \
  --input-price 0 --output-price 0 \
  --pricing-source "self-hosted Modal deployment" \
  --root ROOT --non-interactive --json
```

If the served model was started with tool calling (for vLLM, `--enable-auto-tool-choice` and a
tool-call parser), add `--supports-tools --supports-streaming-tool-arguments` to the alias;
without them the gateway refuses every request that carries `tools`, which is every request
from a coding agent.

`SERVED_MODEL_ID` is the model name the deployment reports in its own `GET /v1/models`;
self-hosted deployments usually bill through Modal compute rather than per token, so zero
token prices with an explicit `--pricing-source` keep the accounting honest. If the
served endpoint reports a different model identity than the one requested, pin it during
`exp config providers` setup with `served_model_id` instead of authoring a mismatched
alias.

## Malibu

Malibu serves its models at one fixed base URL:

```text
https://api.malibu.tech/v1
```

Authentication uses a bearer key (`mp_...`). Keep it in `MALIBU_API_KEY`. Model IDs are
the `id` values from `GET https://api.malibu.tech/v1/models`, usually in `<org>/<model>` form.

```bash
export MALIBU_API_KEY=...      # from https://malibu.tech/console/keys/

exp config gateway provider add malibu \
  --provider openai-compatible \
  --base-url https://api.malibu.tech/v1 \
  --credential-env MALIBU_API_KEY \
  --root ROOT --non-interactive --json

exp config gateway alias create malibu-coding \
  --deployment malibu:MODEL_ORG/MODEL_NAME \
  --exact-model model-name \
  --supports-tools --supports-streaming-tool-arguments \
  --input-price INPUT_NANO_USD --output-price OUTPUT_NANO_USD \
  --pricing-source "https://malibu.tech/models" \
  --root ROOT --non-interactive --json
```

Capabilities and prices differ per model, so confirm the flags and the prices on the model's
page at https://malibu.tech/models before authoring. That page lists prices per million tokens;
the flags take nano-USD per million tokens, so $1.25 per million is `1250000000`. Drop
`--supports-tools --supports-streaming-tool-arguments` for a model that does not serve
tool calls. Then run `exp config gateway init` if the root has no gateway yet, and add the
identity, grant, and key exactly as in the Fireworks recipe.

## Build-time equivalents

The same connections work for evidence builds and router optimization through
`exp config providers` by choosing the `openai-compatible` provider with the identical
`base_url` and credential environment variable; see `reference/providers.md` for that
flow.

Any trusted OpenAI-compatible host is usable from that command, including an identity-only
`GET /v1/models` response. Setup lists those identities and labels missing capabilities and
prices as unknown. The operator then declares the minimum fields for the selected role in the
interactive screens, or authors the same configured metadata with `--non-interactive`
`--connection-json` / `--model-json` (or a hand-written `.exp/models.toml` record). Setup never
infers tools, structured output, token limits, or prices.

A hosted Experiential gateway is the same provider family. Point `base_url` at its `/v1` origin
and present a granted virtual key. `GET /v1/models` is identity-only and contains no capability,
limit, pricing, revision, or catalog extension fields. Hosted catalog metadata is available from
the Platform `/api/models` surface. Other compatible providers may expose optional model-list
extensions; setup can read those declarations but leaves unknown anything the provider omits.
The hosted gateway never relies on such extensions in the OpenAI discovery response.

## Experiential Cloud

Experiential Cloud is the first-party hosted Platform lane, not a local gateway recipe. Customers
call `https://api.experientiallabs.ai/v1` with a durable Platform `xpl_` key resolved from
`EXPLABS_API_KEY` or the user-data credential file. Setup does not prompt for a base URL and does not write a local `gateway.db`
authority for this path. Run `exp login` in an interactive terminal to open Platform approval and
store the returned key after the loopback callback completes.

```bash
exp login --root ROOT
```

Login registers the `experiential-cloud` connection and synchronizes every model identity returned
by the hosted `/v1/models` endpoint for the authenticated account. Local gateway setup can select
those models immediately. Use `exp config providers --provider experiential-cloud --root ROOT`
later only when assigning build roles or explicitly refreshing the catalog.

For headless or CI setup, export `EXPLABS_API_KEY` before running the same command. Preview or
staging may replace the browser origin with `EXP_PLATFORM_URL` and the API origin with
`EXP_GATEWAY_URL`. Non-interactive automation uses the frozen catalog provider:

```bash
exp config providers --non-interactive --root ROOT \
  --connection-json '{"name":"experiential-cloud","provider":"openai-compatible","api_key_env":"EXPLABS_API_KEY","base_url":"https://api.experientiallabs.ai/v1"}' \
  --model-json '...'
```

`exp config gateway call`, `models`, and `key check` already accept `--url` / `EXP_GATEWAY_URL`
plus the Platform key. Use those as callers against the hosted gateway. Keep `exp run` and
`exp config gateway` for genuine local or offline serving.
