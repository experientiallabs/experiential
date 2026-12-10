---
name: test-build
description: Run the live Experiential trace build, judge calibration, and model evaluation path on an isolated root. Verify the saved report without repeating provider calls.
---

# Test the build path

Execute the current CLI path on one isolated local root. This is a live provider run, not the
deterministic fixture test. It checks build, judge calibration, model evaluation, and saved-report inspection.
Command completion does not establish model quality.

Every step is an `exp` or standard shell command. Do not edit `models.toml`, project files, or
artifacts by hand. Do not call internal Python APIs. If a step cannot be done through the CLI,
stop and report the UX gap.

Do not use OpenRouter. Do not start E2B sandboxes. Do not commit
`.exp/`, traces, or any generated artifact.

Time every numbered step and report the table at the end.

## Fit dataset

This skill fits the pinned public terminal-tasks export by default. A caller may override any
variable below; when overriding, the caller owns the digest. Record the effective values in the
final report so the fitted dataset is unambiguous.

- `EXP_TEST_BUILD_PROJECT` (default `terminal-tasks`): local project ID passed to every command
- `EXP_TEST_BUILD_TRACES` (default `$HOME/exp-fixtures/terminal-tasks-traces.otel.jsonl`):
  local trace-export file
- `EXP_TEST_BUILD_TRACES_SHA256` (default
  `21c62cba7e3372cbf03df051dc2408699fbf8ea3561ba661b599e4949f0e5d42`): lowercase hex digest
- `EXP_TEST_BUILD_SOURCE` (default `otlp`): trace source format

When the default file is absent, download the pinned export once with `HF_TOKEN`:

```
https://huggingface.co/datasets/experiential-labs/wmo-terminal-tasks-traces/resolve/540883e451dc13d34fb50fdd36b143cb0f1fb0db/traces.otel.jsonl
```

Do not skip the digest check. If the file is absent and cannot be downloaded, or the digest does
not match, stop.

Optional work root: `EXP_TEST_BUILD_ROOT` (default `/tmp/exp-test-build`). Keep the trace file
outside that directory. The skill deletes the work root at the start of the run.

## Secrets

Fail before any write if a required variable is missing or empty. Never print a secret value.

Required from the first step:

- `OPENAI_API_KEY`: embeddings, judge, and the OpenAI evaluation candidate
- `EXP_WM_ENDPOINT`: hosted OpenAI-compatible base URL, used exactly as provided. The service
  serves `/chat/completions` at that base, so never append a `/v1` suffix.
- `EXP_WM_API_KEY`: credential for that endpoint

Required only when the pinned export must be downloaded:

- `HF_TOKEN`

Present but unused by this skill:

- `TINKER_API_KEY`
- `E2B_API_KEY`

## Pins

Keep these exact. If a pin is unavailable, stop and report which one failed.

- World model, first evaluation candidate, and incumbent: hosted OpenAI-compatible
  `deepseek-v4-flash` as alias `dsflash`
- Second hosted evaluation candidate: `deepseek-ai/DeepSeek-V4-Flash-0731` as alias `dsflash0731`,
  served by the same hosted endpoint, so both hosted model IDs exercise the same connection.
  The endpoint reports `deepseek-v4-flash` as the served identity for this dated ID, so the
  alias pins `served_model_id` to `deepseek-v4-flash` and identity validation stays strict
- Judge and third evaluation candidate: OpenAI `gpt-5.6-luna` as alias `luna`. It rejects an
  explicit temperature, so its capabilities pin `supports_temperature` false and
  `reasoning_effort` `xhigh`. Its `maximum_output_tokens` is `32000` because the judge
  preflight requires an output budget of at least `16384` and fails closed below it.
- Embedder: OpenAI `text-embedding-3-small` as alias `embed`
- Shared command budget: `$75` via `exp config budget`
- Build ceiling: `$5`
- Judge calibration sample: `10` lineages, labeled non-interactively in two passes (see step 5)

The uniform label of `1` is a path-exercise input on the default 0-1 task-success axis. It is
not a human quality review. Every label carries a paired `--judgment` rationale so a label that
corrects the judge proposal is complete on the same pass.

Retry-exhausted simulation cells and oversized or empty judge cells become durable per-cell
exclusions instead of aborting the run; report them if they appear, they are not a failure.
## Timing

Keep the timing log outside the wiped work root. Wrap every numbered command with this helper
except the long-running `exp run` process, which is timed as `run-ready` until the listen line
appears. Do not use Python.

```bash
WORK="${EXP_TEST_BUILD_ROOT:-/tmp/exp-test-build}"
BENCH=/tmp/exp-test-build-bench.tsv
: > "$BENCH"
bench() {
  local name="$1"
  shift
  local start end status
  start=$(date +%s.%N)
  "$@"
  status=$?
  end=$(date +%s.%N)
  awk -v n="$name" -v s="$start" -v e="$end" -v st="$status" \
    'BEGIN { printf "%s\t%.3f\t%d\n", n, e - s, st }' >> "$BENCH"
  return "$status"
}
```

## 1. Preconditions

```bash
export PATH="$HOME/.local/bin:$PATH"
test -n "$OPENAI_API_KEY"
test -n "$EXP_WM_ENDPOINT"
test -n "$EXP_WM_API_KEY"
PROJECT="${EXP_TEST_BUILD_PROJECT:-terminal-tasks}"
TRACES="${EXP_TEST_BUILD_TRACES:-$HOME/exp-fixtures/terminal-tasks-traces.otel.jsonl}"
TRACES_SHA256="${EXP_TEST_BUILD_TRACES_SHA256:-21c62cba7e3372cbf03df051dc2408699fbf8ea3561ba661b599e4949f0e5d42}"
SOURCE="${EXP_TEST_BUILD_SOURCE:-otlp}"
if [ ! -f "$TRACES" ]; then
  test -n "$HF_TOKEN"
  mkdir -p "$(dirname "$TRACES")"
  curl -sSL --fail -H "Authorization: Bearer $HF_TOKEN" \
    -o "$TRACES" \
    "https://huggingface.co/datasets/experiential-labs/wmo-terminal-tasks-traces/resolve/540883e451dc13d34fb50fdd36b143cb0f1fb0db/traces.otel.jsonl"
fi
printf '%s  %s\n' "$TRACES_SHA256" "$TRACES" > /tmp/exp-test-build-traces.sha256
bench verify-traces sha256sum -c /tmp/exp-test-build-traces.sha256
bench preconditions uv run exp --help
```

## 2. Isolated work root

```bash
WORK="${EXP_TEST_BUILD_ROOT:-/tmp/exp-test-build}"
rm -rf "$WORK"
mkdir -p "$WORK"
ROOT="$WORK/.exp"
test -f "$TRACES"
```

## 3. Configure providers

Write only secret-free catalog names. Expand the OpenAI-compatible base URL from the environment
so the catalog stores the URL, not a credential. `openai-compatible` requires `base_url` on
`--connection-json`. Fail if the base URL contains a double quote.

```bash
case "$EXP_WM_ENDPOINT" in *\"*) echo "EXP_WM_ENDPOINT cannot contain double quotes" >&2; exit 1 ;; esac
EXPWM_JSON="{\"name\":\"expwm\",\"provider\":\"openai-compatible\",\"api_key_env\":\"EXP_WM_API_KEY\",\"base_url\":\"$EXP_WM_ENDPOINT\"}"
bench config-providers uv run exp config providers \
  --root "$ROOT" \
  --non-interactive \
  --connection-json '{"name":"openai","provider":"openai","api_key_env":"OPENAI_API_KEY"}' \
  --connection-json "$EXPWM_JSON" \
  --model-json '{"alias":"dsflash","connection":"expwm","model":"deepseek-v4-flash","capabilities":{"supports_completions":true,"supports_tools":true,"supports_structured_output":true,"supports_temperature":true,"supports_embeddings":false,"maximum_output_tokens":16000,"context_window_tokens":1048576,"input_cost_per_million_tokens_usd":0,"output_cost_per_million_tokens_usd":0,"cached_input_cost_per_million_tokens_usd":0,"cache_write_cost_per_million_tokens_usd":0}}' \
  --model-json '{"alias":"dsflash0731","connection":"expwm","model":"deepseek-ai/DeepSeek-V4-Flash-0731","served_model_id":"deepseek-v4-flash","capabilities":{"supports_completions":true,"supports_tools":true,"supports_structured_output":true,"supports_temperature":true,"supports_embeddings":false,"maximum_output_tokens":16000,"context_window_tokens":1048576,"input_cost_per_million_tokens_usd":0,"output_cost_per_million_tokens_usd":0,"cached_input_cost_per_million_tokens_usd":0,"cache_write_cost_per_million_tokens_usd":0}}' \
  --model-json '{"alias":"luna","connection":"openai","model":"gpt-5.6-luna","capabilities":{"supports_completions":true,"supports_temperature":false,"supports_reasoning":true,"reasoning_effort":"xhigh","supports_tools":true,"supports_structured_output":true,"supports_embeddings":false,"context_window_tokens":1050000,"maximum_output_tokens":32000,"input_cost_per_million_tokens_usd":0.2,"output_cost_per_million_tokens_usd":1.2,"cached_input_cost_per_million_tokens_usd":0.02,"cache_write_cost_per_million_tokens_usd":0.25}}' \
  --model-json '{"alias":"embed","connection":"openai","model":"text-embedding-3-small","capabilities":{"supports_completions":false,"supports_embeddings":true,"input_cost_per_million_tokens_usd":0.02,"context_window_tokens":8192}}' \
  --world-model dsflash \
  --judge luna \
  --embedder embed
```

Confirm with `grep`, not by editing the file: `models.toml` names the four aliases, points
`world_model` at `dsflash`, and contains no credential values. Zero token prices on the hosted
world-model alias mean self-hosted spend, not a missing price.

```bash
bench config-budget uv run exp config budget 75 --root "$ROOT"
```

The default per-command budget is `$10`. The router step freezes a `$60` provider ceiling and
reserves the complete conservative schedule up front, so the shared ceiling must be raised
before that command or it fails closed.

## 4. Build

```bash
bench build uv run exp build "$PROJECT" "$TRACES" \
  --source "$SOURCE" \
  --root "$ROOT" \
  --yes \
  --non-interactive \
  --max-build-cost-usd 5
```

Success prints a completed build and an embedding spend ceiling. Record the serving RAG, fit RAG,
and world-model IDs from that output. Fail if the command asks for a prompt or exits nonzero.

## 5. Judge setup and calibration

```bash
bench judge-setup uv run exp config judge setup "$PROJECT" \
  --root "$ROOT" \
  --approve \
  --non-interactive
```

Calibration is judge-first and fully non-interactive in two passes. The first pass pays for the
judge proposals, then fails closed with a paste-ready `--label TRACE_ID:task-success=SCORE`
expression for every sampled lineage. That exit is expected; do not treat it as a run failure.

```bash
CAL_LOG="$WORK/calibrate-propose.log"
bench judge-calibrate-propose bash -c \
  'uv run exp config judge calibrate "$0" --root "$1" --sample-size 10 --yes --non-interactive > "$2" 2>&1; test $? -ne 0' \
  "$PROJECT" "$ROOT" "$CAL_LOG"
grep -q -- '--label' "$CAL_LOG"
```

Extract every printed label key and rerun with the uniform score of `1` plus a paired
`--judgment` rationale, so a label that corrects the judge proposal is complete on the same
pass. The second pass replays the already-paid proposals, applies the labels, and approves.
The error renders in a wrapped panel that can split `--label` from its key, so match the
`KEY=SCORE` token directly instead of the flag prefix.

```bash
CAL_ARGS=()
while IFS= read -r key; do
  CAL_ARGS+=(--label "${key}=1")
  CAL_ARGS+=(--judgment "${key}=Uniform path-exercise label pinned to the top score.")
done < <(grep -oE '[A-Za-z0-9_:-]+=SCORE' "$CAL_LOG" | sed 's/=SCORE$//' | sort -u)
test "${#CAL_ARGS[@]}" -ge 2
bench judge-calibrate uv run exp config judge calibrate "$PROJECT" \
  --root "$ROOT" \
  --sample-size 10 \
  --yes \
  --approve \
  --non-interactive \
  "${CAL_ARGS[@]}"
```

Catalog prices supply the judge cost. Success prints an approved calibration artifact ID.

## 6. Evaluate the models

Run the configured candidates against the completed project:

```bash
bench evaluate uv run exp eval "$PROJECT" \
  --root "$ROOT" \
  --models dsflash,dsflash0731,luna \
  --max-steps 10 \
  --concurrency 1 \
  --yes \
  --non-interactive
```

Inspect the saved report and record every excluded cell, including its failure reason.
Use `exp eval PROJECT --root ROOT --report RUN_ID` with the returned run ID to verify
that the saved report can be opened without another provider call.

## Pass or fail

Pass only when build, calibration, evaluation, and saved-report inspection succeed.
Report the input trace digest, project ID, build and calibration artifacts, evaluation run ID,
approved estimates, observed spend, excluded cells, and every timed command's exit status.
