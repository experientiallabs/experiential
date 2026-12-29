# CLI usage

Gateway embedders can use the [capture hosting interface](reference/gateway_capture.md)
with their own consent policy and storage destination.

The root surface is deliberately small:

| Command | Purpose | Local result |
|---|---|---|
| `exp` | Open the branded home screen. `Run Gateway` is the first option and runs setup when needed. | Interactive gateway menu, or the default gateway in a non-interactive terminal. |
| `exp login [--root ROOT]` | Sign in to Experiential Cloud, save the returned organization key, and synchronize account-visible models with the catalog's default-route capabilities and undiscounted prices. Known metadata is reused without capability or price questions. | User-local credential plus secret-free hosted provider/model records in `.exp/models.toml`. |
| `exp code [ARGS ...]` | Run exp-code, the open-source coding and cowork agent (Node.js 22.19+), on a running local gateway or the hosted one through `exp login`. Every argument goes to exp-code. | Agent sessions under `~/.exp-code`; changes in the working directory. |
| `exp capture [--verbose] [--domain HOST ...]` | Capture supported OpenAI and Anthropic traffic across macOS apps until Ctrl+C, reusing `exp login`. | Cloud traces and bounded private retry batches. |
| `exp run [PROJECT] [--root ROOT] [--check]` | Start the local gateway directly, optionally with one project-backed alias. | OpenAI-compatible endpoint, readiness routes, and content-free usage view. |
| `exp --root ROOT [--check]` | Validate or start the initialized authenticated default gateway on loopback; the native data plane serves every route, including Chat Completions, Responses, Anthropic Messages, and Gemini generateContent. | OpenAI-compatible, Anthropic Messages and Gemini generateContent endpoints, readiness routes, and content-free usage view. |
| `exp --project PROJECT --root ROOT [--ghost]` | Activate a frozen policy as one project-backed alias and launch the normal gateway. | The same authenticated OpenAI endpoint and SQLite accounting as the default gateway. |
| `exp config gateway ...` | Author provider references, identities, virtual keys, grants, aliases, certified exact-model pools, monthly limits, status, and usage. | Private SQLite authority, immutable catalog snapshots, and versioned receipts. |
| `exp config gateway router tags RULES --project PROJECT [--json]` | Freeze a tag-rules router policy: a decision model's answers pick each request's model (see `reference/gateway-tag-routing.md`). Activate it with `alias create --project PROJECT --policy ID`. | One `tag-router-policy` artifact in the project and a versioned receipt. |
| `exp config gateway call ALIAS PROMPT [--json]` | Send one chat completion to a live gateway as a caller, streaming text to stdout. | One HTTP request against the running gateway; no local state. |
| `exp config gateway models [--json]` | List the aliases a live gateway grants to the presented key (caller view of `GET /v1/models`). | One HTTP request against the running gateway; no local state. |
| `exp config gateway key check [--json]` | Validate one raw virtual key against a live gateway and print its granted aliases without storing the key. | One HTTP request against the running gateway; no local state. |
| `exp config providers [--provider NAME ...]` | Collect secret-free provider connections and model aliases. `experiential-cloud` points at the hosted Platform gateway and reuses the credential from `exp login`; login already performs its provider/model synchronization. Setup also persists, replaces, or removes user-local provider keys. | Local `.exp/models.toml` plus optional records in the user-data credential file. |
| `exp config budget [USD] --root ROOT` | Read or set the budget warning threshold for one paid command (default `$50.00`). | Local `.exp/settings.toml`. |
| `exp config telemetry status\|enable\|disable` | Read or update aggregate product telemetry preference. | Local `.exp/settings.toml`. |
| `exp eval run DATASET --models ALIASES` | Execute Harbor tasks and compare rewards. | Private plan, report and recorded rollouts. |
| `exp eval judge --rubric FILE --rollout FILE` | Assess recorded attempts, offline by default. | Independent JSONL judgments. |


## Staged environment build

Preparation is deterministic and provider-free. Export runs locally. Preview costs with `--dry-run` and set a per-family Sample limit. Harbor trials incur separate charges.
Analyze, Ground and Sample retry only certified unbilled rate limits, up to three attempts within the original deadline. Each attempt respects Retry-After and the spending limit.
Resume later if admission stays blocked. Reconcile uncertain charges before retrying. If a verified reply fails content validation, the meter can keep its digest and usage without the content. A paid Ground repair consumes its allowance even if it fails.

| Command | Purpose and saved output |
| --- | --- |
| `exp build prepare PROJECT --traces FILE --source FORMAT` | Prepare one or more local exports and save one verified corpus and checkpoint. |
| `exp build analyze PROJECT --input PREPARE_CHECKPOINT` | Group requests by tools and state components. Save family memberships, unassigned requests, actor incident evidence, a report and an exact checkpoint. |
| `exp build ground PROJECT --input ANALYZE_CHECKPOINT` | Build a private LLM simulator for each selected approved family. |
| `exp build sample PROJECT --input GROUND_CHECKPOINT` | Select candidates and freeze private tasks and rubrics. Use `--selection-only` for local selection. |
| `exp build export PROJECT --input SAMPLE_CHECKPOINT` | Package an authored selection as a private Harbor dataset or ZIP. |
| `exp build run PROJECT --traces FILE --source FORMAT` | Plan all stages, then authorize paid work as its inputs resolve. Use `--input CHECKPOINT` instead of traces to resume after a saved stage. |

Every command accepts `--root ROOT` and `--dry-run`. The file adapters are
`braintrust`, `chat-json`, `experiential`, `langfuse`, `langsmith`, `mastra`, `otel-genai`,
`otlp`, `phoenix`, and `posthog`. Declare a format for each local UTF-8 JSON or JSONL file.
Prepare and Run also accept [gateway traffic or a saved import](reference/ingest.md#database-inputs).

```bash
exp build prepare support-agent --traces traces.jsonl --source chat-json --dry-run
exp build prepare support-agent --traces traces.jsonl --source chat-json
exp build prepare support-agent --source gateway --identity default --dry-run
exp build prepare support-agent --import-id "$IMPORT_ID" --dry-run
```

For multiple files, repeat all three options in matching order. Give each source a
unique nonsecret label. Source labels determine the order in the saved corpus.

```bash
exp build prepare support-agent \
  --traces chats.jsonl --source chat-json --source-id chats \
  --traces spans.json --source otlp --source-id spans \
  --redact email --redact phone --verbose --dry-run
```

Dry-run parses private temporary snapshots and reports per-source counts and exclusions,
combined requests, inputs, model and tool calls, replay eligibility, leakage groups,
redactions, reuse, estimated logical payload size and $0 provider spend. It creates no
durable state. Add `--verbose` for individual record dispositions, duplicate links and
transformation counts. Both views omit message text.

IDs are scoped to each source by default. Use `--identity-namespace NAME` only when
all exports share a trusted original ID space. Matching IDs and agreeing evidence then
count once with links to every copy. Conflicts retain both outcomes and a warning.
Independent requests with the same complete model input share an input reference.
Preparation compares inputs before redaction. Leakage groups connect requests in one
conversation and requests with identical known inputs, including transitive links.

Preparation preserves canonical event order, tool pairing, failures and unknown outcomes.
Only identical records carrying source-declared identities are transport duplicates.
Identical anonymous conversations and repeated actions remain distinct. No embeddings,
semantic grouping, rewritten tasks, inferred schemas or truncation are applied. The report
separates declared tools from observed names lacking a schema. Source byte and original
record digests retain attribution without saving an extra unsanitized source copy.

Recorded credentials are redacted before durable publication, including embedded JSON and
normalization diagnostics. Credential field names are preserved with exact `[REDACTED]` values.
Keys containing a secret receive opaque labels.
A string assigning an unrecognized credential value is fully redacted. Explicit tool-schema
parameter names and required references stay intact. Credential defaults, constants, enums
and examples are redacted. Altered schemas are marked in the trace mapping.

| Option | Treatment beyond credentials |
| --- | --- |
| `--redaction B` (default) | Preserve personal and task identifiers unless selected with repeatable `--redact CATEGORY`. Selected values receive pseudonyms. |
| `--redaction C` | Pseudonymize detected values in all categories. |
| `--redaction D` | Replace detected values with `[REDACTED]`. This can break links between task details. |

Categories are `email`, `phone`, `name`, `order`, `account`, `ip` and `address`. Detection
uses field names and text patterns. It can miss identifiers or mask unrelated text.
Pseudonyms preserve exact matches within a category across the input collection.
Treat prepared evidence, reports and bundles as private in every mode.

Valid traces may be published alongside explicit exclusions. An unanswered prompt is
usable evidence even when no reply can be replayed. An unreadable required source or
zero accepted traces blocks publication. Interrupted publication can retain a sanitized
import or output artifact. Retry verifies and reuses it before publishing a complete checkpoint.
Identical bytes at a new path reuse the same result under the same source declarations.
Changed evidence, policy or producer create a new immutable
handoff. Prepare initializes an absent project and preserves its existing configuration.
The printed checkpoint identifies this exact output. The CLI prints a concrete `Report: <path>` containing full diagnostics.

Python callers import `BuildStage` from `exp.build.base.contracts`, `PrepareInput` and
`PreparePlan` from `exp.build.prepare.contracts`, and `plan_build` and `execute_build` from
`exp.build.service`. Pass `stage=BuildStage.PREPARE` and
`prepare_input=PrepareInput(path=Path("traces.jsonl"), source="chat-json")` alongside
`project` and `root`. When a stage in `plan_build(...).stages` is a `PreparePlan`, its
`preview` contains the parsed report, expected output identity and reuse information.
Execution returns a tuple of checkpoint references. Pass the preparation reference to
`load_prepared_corpus(ProjectStore(root, project), checkpoint)` from
`exp.build.prepare.service` to verify the canonical import before downstream use.

Use `load_prepared_evidence(store, checkpoint)` from the same module to inspect the
verified requests, calls, histories and groups. For each call, `evidence.call_messages(call.call_id)`
resolves its own recorded messages. Look up `call.input_id` in `evidence.inputs` for
instructions, tools, context and flags for missing, truncated or redacted input.
Missing inputs cannot be materialized. A final unanswered user message has its own
request and no invented model call.

Preparation stages traces on private temporary disk and verifies the saved import
one trace at a time. Leave space for temporary files on the volume used by
`TMPDIR`. The request index and serialized artifact still grow with the corpus.
Repeated tool definitions share storage. The evidence reader resolves each
input's ordered tool list, preserving changes between calls and the distinction
between an omitted list and an empty one. When inspecting the underlying
recording, use `trace.span_attributes(span)` to resolve shared attributes.

The output artifact contains `prepared.json`, `report.json`, `source-records.jsonl`,
`trace-map.jsonl` and `evidence.json`. The header binds the canonical import in
`gateway/traffic.db` by identity and ordered-content digest. To move the result, write
a private bundle and restore it in a fresh workspace. The original exports and database
are unnecessary for restoration.

```bash
exp build prepare support-agent --traces traces.jsonl --source chat-json --bundle-out private.json
exp build prepare review --root ./review-root --restore private.json --dry-run
exp build prepare review --root ./review-root --restore private.json
```

Use a trusted source for bundles. Digest verification checks integrity. Python callers
can also pass the independently obtained checkpoint reference as `expected` to
`restore_prepare_bundle` from `exp.build.prepare.bundle`.

### Analyze a saved trace preparation

Use the Prepare checkpoint in the same project and root. Append `@SHA256` to
check its digest. Analyze reads the sanitized import without reopening source files.

Configure priced direct aliases for `text-embedding-3-small` and `clef` with context
limits in the Experiential gateway. The gateway defaults to `http://127.0.0.1:8000/v1`.
Set `EXP_GATEWAY_KEY` for execution. A dry run needs no credential, sends
no model requests and writes no checkpoints.

```bash
exp build analyze support-agent --input "$PREPARE_CHECKPOINT" --dry-run
exp build analyze support-agent --input "$PREPARE_CHECKPOINT" --max-usd 10
exp build analyze support-agent --input "$PREPARE_CHECKPOINT" --config analysis.toml
```

**Configuration.** CLI flags override TOML. For `exp build run`, prefix sections
with `analyze.` and put `max_usd` in `[analyze]`. All new state and actor decisions
use the `clef` SystemOne alias. Use `--no-state --errors local` for embeddings
with deterministic checks only. Offline regrouping keeps the recorded model pins.

```toml
[tools]
model = "text-embedding-3-small"
clustering = "dbscan"
similarity = 0.85
min_neighbors = 2

[families]
clustering = "complete_link"
similarity = 0.85
min_neighbors = 2
min_size = 6
min_observations = 1

[state]
enabled = true
ambiguity = [0.25, 0.75]
# vocabulary = "my_state_questions.toml"
[errors]
mode = "decision"
# vocabulary = "my_error_questions.toml"
```

For a remote gateway, supply `gateway.base_url` over HTTPS, `gateway.key_env`
and a `[gateway.models."ALIAS"]` table for each selected alias. Set `identity`
to the exact gateway alias revision, `kind` to `"embedding"` or `"decision"`,
and provide `context_tokens`, `max_output_tokens`,
`input_usd_per_million` and `output_usd_per_million`. Use zero for both output
fields on embeddings. Keep secrets out of configuration.

**Grouping.** Analyze embeds each distinct sanitized tool name, description and input
schema together. Cosine clustering selects a medoid per group. Isolated tools keep their own
dimensions. Request vectors include all declared tools across calls, even unused ones.
Missing, empty and populated tool lists stay separate. Without definitions, Analyze uses
recorded instructions and action names or bounded user text alongside inferred state. Short
follow-ups can reuse the opening goal and preceding action context. Observed calls grant no
permissions and need no embeddings. Invalid or conflicting definitions remain excluded.

Choose `--tool-clustering` and `--family-clustering` independently. For DBSCAN,
`--tool-min-neighbors` and `--family-min-neighbors` override `min_neighbors` in
`[tools]` and `[families]` respectively. Both default to 2 and require at least 2.
DBSCAN counts the observation itself and includes repeated inventories. Complete link requires
all pairs to meet the threshold. Families use Jaccard similarity, most frequent inventories first.
A tool name must have a consistent meaning within a family. Support counts independent leakage
groups and paired tool results. In text-only families each completed reply counts once.

**State scoring.** Use `--no-state` or set `enabled = false` under `[state]` to disable it.
Each distinct packet contains bounded user text, prior context for short follow-ups
and action and result field summaries. It excludes raw arguments, results and answers.

**Questions.** Copy the default [state](../exp/build/analyze/state/example_state_questions.toml)
and [actor](../exp/build/analyze/errors/example_error_questions.toml) examples to customize them.
TOML paths are relative to the config file. `--state-vocabulary` and `--error-vocabulary`
override them relative to the working directory. Keep checkpoints and bundles private.
They contain the full questions. Offline reuse always uses those saved questions.

Analyze runs up to three Clef calls at once. Each reached level uses one batch.
A parent at the cutoff or above opens a child. Levels 1 and 2 affect grouping. Level 3 informs Ground.

| Option under `[state]` | Meaning |
| --- | --- |
| `depth = 3` | Set `--state-depth` to 1 for broad questions only, 2 for all grouping features, or 3 to include mechanics. |
| `route_threshold = 0.5` | Set `--state-route-threshold` in (0, 1] for new collection. Offline regrouping keeps the recorded routes. |
| `ambiguity = [0.25, 0.75]` | Default for new analyses. Both endpoints are unknown. Lower scores are negative, higher scores positive. |
| `threshold = 0.5` | Omit `ambiguity` and set a threshold or pass `--state-threshold` for binary tags. Include scores at or above the cutoff. |
| `weight = "pooled"` | Default. Pool tool and state intersection and union counts. |
| `weight = 0.25` | Blend 75% tool similarity with 25% state similarity. Zero still computes tags. One requires nonempty state and uses state alone. |
| `strict = true` | Use `--strict-state` to partition by identical positive binary tags before tool comparison. Requires nonempty tags. Omit weight and ambiguity. |
| `max_contradictions = 2` | Ternary only. Enforce the limit between every pair, even through a DBSCAN chain. Zero forbids conflicts. Use `"none"` to clear an inherited cap. |

Ternary similarity divides shared positives by shared positives plus opposite
signs. Skipped questions, unknowns and shared negatives add nothing. If state is incomparable,
mixed scoring uses tools alone. Family membership uses no chat review.

**Actor evidence.** Local checks and model decisions run by default and never affect grouping.
Use `--errors off` or `mode = "off"` under `[errors]` to skip all checks.
Signals cover failures, retries, incomplete calls, schema issues and unusual trajectories.
Only a proven schema violation creates a local `invalid_arguments` incident.

**Error decisions.** Use `--errors local` or `mode = "local"` under `[errors]` to skip model checks.
Analyze sends one judgment batch for each assessable request. It includes the goal,
used tool definitions, ordered actions, arguments, complete results and actor replies.
Parallel actions share a cutoff. Sanitized content can still include personal data.

Analyze budgets for the questions and reserves at least 15% for framing and tokenizer
differences. If the request is too large, it simulates replacing the largest result
with references and possible tags, then the next largest, stopping as soon as it fits.
Only selected actions need tag calls. Each uses its own visible context and observation.
If no safe representation fits, Analyze records an abstention without dropping actions.

`error_checks` retains raw request scores and any tagged actions. The report counts
intact and tagged results separately. Use `--reuse-features` and `--error-ambiguity 0.2 0.8`
to adjust request verdicts offline. Use Prepare input to collect new decisions.

**Resume and transfer.** An exact plan reuses verified work. Pending turn scores reserve a full
context per dependent request. `--max-usd` caps cumulative spend. `--yes` authorizes the estimate
including budget warnings. Resolve uncertain charges before resuming.

The receipt identifies an immutable checkpoint and a content-free `report.json`
with coverage, exclusions, incidents and costs. Private `analysis.json` stores
the evidence, model pins, policy, assignments and features. State artifacts pin
definitions, prompts, routes and revision. Each profile records scores for asked
questions and exact follow-up batches. Hierarchical reports include counts by
level in `state_levels`. Family summaries separate skipped and uncertain answers.
Use `--bundle-out private-analysis.json` for a private transfer with Prepare.

```bash
exp build analyze review --root ./review-root --restore private-analysis.json --dry-run
exp build analyze review --root ./review-root --restore private-analysis.json
```

**Regroup offline.** Use `--reuse-features` in place of `--input`. It inherits
the verified Analyze checkpoint's Prepare input, model pins, vocabulary and
grouping settings. Override the grouping in TOML or with flags. A dry run
actually groups requests in memory. Omit `--dry-run` to publish a new Analyze
checkpoint, retaining the source reference. Neither needs a running gateway,
credentials or a local cache of model receipts. With local checks enabled,
Analyze recomputes family statistics for the new memberships.

```bash
exp build analyze support-agent --reuse-features "$ANALYZE_CHECKPOINT" --state-weight 0.10 --dry-run
```

Python callers use `AnalyzeInput` from `exp.build.analyze.contracts` with
`plan_build` and `execute_build`. Pass the exact `input_checkpoint`, the same
`analyze_input` and the reviewed `preview` as `approved_analysis`. For repeated
experiments, open the feature source once.

```python
from exp.build.analyze.regroup import SavedFeatures

saved = SavedFeatures(store, checkpoint)
trial = saved.policy.model_copy(update={"state_weight": 0.1, "errors": "off"})
comparison = saved.regroup(trial)
new_checkpoint, report = saved.publish(trial)
```

`load_analyzed_corpus(store, checkpoint)` verifies both stages and resolves all
requests. `load_analysis` exposes approved families. The capability vector stays
separate from `request.profile.state`, which holds probabilities and tags when
scored. Use `state.ternary` for the signed view in ternary mode.

```python
from exp.build.analyze.artifacts import load_analysis

analysis = load_analysis(store, checkpoint)
bank = analysis.state_vocabulary
for family in analysis.approved_families:
    evidence = analysis.family_evidence(family.family_id, revision=family.revision)
    summary = analysis.family_state(family.family_id, exclude_groups=held_out_ids)
```

`family.state_summary` includes all members. The filtered reader omits entire
leakage groups before computing positive, negative and unknown counts and
mean probability. Counts are per request. Unscored requests contribute to
`requests` but never to `scored` or the mean. Disabled scoring gives `None`.

### Continue from analysis through task authoring

Use the same project and root as the source checkpoint. Each stage accepts
the exact preceding checkpoint ID, optionally pinned as `ID@SHA256`.
Ground compilation, Sample authoring, simulation and final grading default to
`deepseek-v4.1-flash-1214`. Configure that priced chat alias with
structured output support. Use `--simulator-model` to change the simulator,
its final grader and optional review. Export requires authored tasks.

```bash
exp build ground support-agent --input "$ANALYZE_CHECKPOINT" --review-mode disabled --verbose
exp build sample support-agent --input "$GROUND_CHECKPOINT" --strategy balanced --limit 10 --seed 42
```

Each stage prints its checkpoint and a local report. Sample supports `--bundle-out FILE` and
`--restore FILE`. The private bundle includes full upstream evidence, even for a small selection.

**Grounding.** Ground builds one private simulator specification per
selected family. Select a subset with repeated `--family ID`. It uses the exact
analysis checkpoint and works with local error checks disabled. A family can
contain multiple names for a single operation. Aliases must have compatible
argument schemas. Differences in schema documentation are allowed. Functions
that appeared together retain independent behavior, even if analysis grouped
their embeddings. A version with different validation rules receives its own
operation. Authored cases get only unambiguous default declarations.

Each operation records successful and failed response shapes separately,
counts missing results and retains pointers to supporting observations. It
also records repeated identifier reuse across calls, for example a job ID
returned by a creation tool and supplied to a later status check. These links
are observational. They do not prove a required execution order. Check the
coverage report for failure-only and unobserved operations before sampling.
Calls without a matching declaration are counted separately and cannot grant
access to new tools.

**Private transition index.** Ground creates a local SQLite database by default.
Use `--no-index-transitions` or `index_transitions = false` to skip creation.
`--index-transitions` overrides the setting. Switching this option preserves existing
files and simulator identities. Use `--verbose` to see the path. The database stays
outside exports. The `transitions` view includes failed, held-out and unsupported
attempts. A missing `observation_id` indicates an unpaired action. Parallel actions
share a pre-call input. The `requests` table also includes requests without actions.

`load_grounding(store, ground_checkpoint).transition_index()` returns the existing
reader or `None`. To explicitly build a missing index, including after restore, use
`load_transition_index`. Filter by `family_id`, `request_id`, `conversation_id`,
`tool_name` or `operation_id`. The input is a recorded history with sanitized values.

```python
from exp.build.ground.service import load_transition_index

index = load_transition_index(store, ground_checkpoint)
for step in index.find(request_id=request_id):
    before, action = index.state(step.state_id), step.action
```

**Family world model.** Ground drafts and revises each supported family by default.
The default compiler uses low reasoning. Other aliases use their deployment setting.
Override with `--compiler-model` and `--compiler-reasoning-effort` or set `compiler_model`
and `compiler_reasoning_effort` under `[ground]` during a full run. For local guides
only, omit effort and use `--no-compiler` or set `compiler_model = false`.

```bash
exp build ground support-agent --input "$ANALYZE_CHECKPOINT" --compiler-reasoning-effort high --dry-run
```

The default compiler uses a 1,800-second client timeout and a 32,768-token combined
reasoning and JSON limit per pass or repair. Higher effort allows up to 327,680 tokens.
Model and context limits still apply. Override the timeout with `gateway.timeout_seconds`.
Ground accepts up to 65,536 JSON tokens and 32,768 private tokens. Both passes receive
bounded descriptions, field names, outcomes, value links and state hints outside holdouts.
The draft favors operations observed in multiple independent groups.

The second pass checks the complete draft against the full catalog and up
to 96 sequences of up to eight actions. It highlights declared conditions alongside observed
fields and checks for missing state, retries, failures and prerequisites. It revisits
components marked positive in at least half the scored requests. Missing scores stay
outside that denominator. Both passes should retain rare compatible workflows and
omit contradictory examples. This judgment does not change task membership.

Tool metadata and state summaries leave the machine with a remote gateway.
The compiler omits user messages, argument values, result values and grading
references. Each pass allows at most one repair. If a paid compiler reply remains unusable,
Ground excludes that family as `compiler_failed`, retains the charge and continues with the others.
If none are usable, inspect `load_ground_diagnostics` and preview a new seed or model. Completed passes are cached.

Inspect `outcome.compilation.model` in the grounding reader's `outcomes` for
core and conditional components, transitions, observation rules, invariants,
initialization placeholders and limits. Each placeholder describes a fact, its
dependencies, when it matters and what stays unknown if it is missing. Citations
are one-based positions in the world's ordered `operations`. Validation checks
structure and references. Generated effects remain hypotheses. The private
prompt omits classifier counts and questions. Task permissions govern each action.

At runtime the simulator receives the current tool declaration, a typical
result template, alternatives and relevant links to other available tools.
Templates retain nested field names and types, with placeholders for recorded
values. Repeated argument shapes, flags and identifier prefixes can select
a more specific template. Large or unusual results may be summarized. These
patterns guide an isolated simulation. They cannot reconstruct a private
database, guarantee actual side effects or supply missing task-specific facts.
Supply concrete initial state and policy for authored tasks.

Review defaults to `disabled` and is billed separately. With `advisory` or `blocking`, Ground
holds out entire leakage groups and replays actions twice. Expected responses stay local.
The default DeepSeek reviewer uses low reasoning and up to 32,768 completion tokens per batch,
including reasoning. Other aliases retain their own settings and 512 tokens per example.
Review checks repeatability, failure indicators, error categories and observed fields and types.
A settled but unusable reply is inconclusive. Advisory mode keeps the simulator with a warning.
Blocking requires full coverage and passing checks. If no family has full coverage, preflight
blocks paid Ground calls. Use `--dry-run --verbose` and `--max-usd` to inspect scope and limit spend.
These checks measure structural fidelity. Factual correctness and generalization remain unverified.
For strict deployment identity, supply a pinned simulator in the ground gateway
model table. An unpinned alias with review disabled relies on the job's gateway.

**Sampling.** Sample selects and authors up to one task per family by default. Use
`--limit N` or set `limit = N` under `[sample]` to change this cap. Preview with `--dry-run --verbose`.
Standalone `--selection-only` or `authoring = false` stops before authoring. Export needs authored tasks.

| `--strategy` | How Sample selects candidates |
| --- | --- |
| `representative` | Default. Shuffle recordings before deduplication so frequent inputs have more chances to appear early. |
| `balanced` | Favor the least represented usable environments. |
| `state` | Cover positive Analyze tags, including mechanics when scored. |
| `error` | Cover confirmed local incidents and request-level conflict verdicts. Tool failures alone do not qualify. |
| `skill` | Cover handled and conflicting skills from Analyze decision checks. |

For state, error or skill, repeat `--focus ID` to target any listed ID. Matches count toward all targeted labels.
For example, use `--strategy state --focus ROW --focus GRANT --limit 20` or `--strategy skill --focus RECOVERY`.

Sample groups identical inputs, histories and tools, links their recordings and favors independent groups.
`--turns auto` skips follow-ups repeated across three or more groups. Alternatives are `opening`, `followup` or `all`.
`--partition` accepts `fit`, `held_out` or `all` (default). A stable hash holds out about one fifth of leakage groups.
Ground may already have used these recordings.

In `--config FILE`, restrict `environment_ids` or give exact ordered `request_ids` within the split to bypass
deduplication and the family cap. Descending `[rank_by]` replaces the draw. All `[[filters]]` must match the same
recording. Missing scores cannot qualify. Capabilities and signals score zero or one, confirmed incidents score
0.5, and `state`, `applies`, `conflict` and `handled` use saved probabilities. For failures, use
`filters = [{kind = "signal", key = "failed_tool", minimum = 1.0}]` in the selection settings.
Use `exp.build.sample.service.load_candidates(store, checkpoint)` for recorded IDs and coverage.

**Supplied tasks and checks.** The [Sample SDK example](../exp/build/sample/__init__.py) accepts in-memory
`Scenario` and `Rubric` objects. For `exp build sample --config sample.toml`, put cases and checks in the file.
This example requires a usable Ground environment uniquely identified by the declared lookup tool.

```toml
[[scenarios]]
task_id = "scenario-42"
request = "Check order 42."
initial_state = { orders = { "42" = "open" } }
tools = [{ name = "lookup", description = "Order lookup.", input_schema = { type = "object" } }]
expected_answer = "Order 42 is open."
[[rubric.checks]]
check_id = "status"
label = "Order status"
question = "Did the actor report the correct order status?"
```

For `exp build run`, use `[[sample.scenarios]]` and `[[sample.rubric.checks]]`. Scenarios alone skip recorded
selection. Set `include_recorded = true` before the tables (under `[sample]` for Run) to mix both sources.
A complete `rubric` sets the entire score. Use `extra_checks` and `instructions` to augment generated rubrics.
Only final grading receives the private expected answer. A supplied case with a complete rubric requires no author.

**Authoring.** Use `--author-model` to select an alias supporting strict JSON Schema.
The author can receive requests, tools, private observations and supplied state. Keep sensitive data out of inputs.

```bash
exp build sample support-agent --input "$GROUND_CHECKPOINT" --config sample.toml --dry-run
exp build sample support-agent --input "$GROUND_CHECKPOINT" --config sample.toml --max-usd 2
exp build export support-agent --input "$SAMPLE_CHECKPOINT" --out ./private-tasks
```

```toml
[authoring]
model = "deepseek-v4.1-flash-1214"
max_input_tokens = 524288
max_output_tokens = 327680
reasoning_effort = "high"
max_repairs = 1
```

The default author uses high reasoning. Other aliases use their own effort unless overridden.
The limits above are defaults. Reasoning and JSON share the output allowance. Smaller deployments
reduce both budgets as needed. Preview the effective limits and up to one repair with `--dry-run`.
High reasoning defaults to a 1,800-second client timeout. Override it with `gateway.timeout_seconds`.
The local gateway has its own 120-second deadline. For long calls use `exp run --request-timeout 1800`.
For recordings, `max_attempts` above the draw allows same-family replacements and `required_count` sets a global minimum.
`load_sample(store, checkpoint).authored` exposes decisions, starting facts, cited assets and checks.
`load_suite` resolves each task offline. Review inferred state and criteria before training. Historical reads can be stale.
Deciding checks earn relative credit. A failed critical check forces zero. Otherwise an unavailable deciding
check leaves the attempt unscored. Supporting checks are diagnostic.

**Harbor execution.** The Linux package targets trusted users and the Harbor
1.4 task schema. Each task leaves the verifier environment to the trial runner.
Select a task directory under `tasks/`. Set `EXPLABS_API_KEY` to a scoped key and
`EXPLABS_ACTOR_MODEL` to a compatible actor alias in the runner's environment.
Harbor's `nop` agent lets the private verifier run the actor and simulator.
Running a trial spends against that key. Build spending limits do not cover
future trials.

```bash
harbor run --path "$TASK_DIRECTORY" --agent nop \
  --verifier-env 'EXPLABS_API_KEY=${EXPLABS_API_KEY}' \
  --verifier-env 'EXPLABS_ACTOR_MODEL=${EXPLABS_ACTOR_MODEL}'
```

Keep the single quotes so Harbor resolves the variables at verification time
and the shell keeps the key out of command arguments. The sandbox needs access
to `https://api.experientiallabs.ai/v1` by default. To select another gateway,
set `EXPLABS_GATEWAY_BASE_URL` to its HTTPS `/v1` URL and add
`--verifier-env 'EXPLABS_GATEWAY_BASE_URL=${EXPLABS_GATEWAY_BASE_URL}'`.
Python runners can supply the same values in the trial's `VerifierConfig.env`.

The actor receives visible messages and tool schemas. The simulator returns tool
observations and tracks effects in an isolated conversation. The portable
runner rejects unavailable functions and basic invalid argument shapes locally.
Only the final grading turn receives the rubric and recorded reference.
The private `tests/task.json` records that model under `judge_model` so runners
can plan grading costs. For an answer-only task, omit the actor model setting
and use an agent that writes `/app/answer.txt`. Submit a regular UTF-8 file
owned by the workspace user, at most 8 MiB, with no symbolic or hard links.
An unsafe file fails before model dispatch and produces no reward. A valid grade writes a scalar
to `/logs/verifier/reward.txt`. Unavailable grading fails the verifier without
a numeric reward. Packaging runs no trial. Test the chosen runtime and models
before treating a particular task as verified.

### Mining and replaying plain chat in Python

You can inspect recorded conversations, select representative requests and freeze a
suite of reply tests entirely in memory. These functions need no project, model client
or filesystem access. They run independently of the build commands.

```python
from exp.build.analyze.representatives import select_representatives
from exp.build.prepare.replay import ReplayInput, classify_replay_inputs
from exp.build.sample.replay import replay_cases
from exp.build.sample.rubrics import Rubric, RubricCheck, freeze_suite

chat = ReplayInput(
    trace_id="returns-1",
    messages=(
        {"role": "system", "content": "Customers may return orders within 60 days."},
        {"role": "user", "content": "How long do I have to return an order?"},
        {"role": "assistant", "content": "30 days."},
        {"role": "user", "content": "What about an exchange?"},
    ),
)
corpus = classify_replay_inputs([chat])
selection = select_representatives(corpus, fit_budget=10, seed=7)
assert len(selection.drafts) == 2
assert corpus.replayable_count == corpus.draft_count == 1

cases = replay_cases(corpus)
rubric = Rubric(checks=(
    RubricCheck(check_id="window", label="Return policy", question="Does it say 60 days?"),
))
suite = freeze_suite(cases, rubrics={cases[0].task_id: rubric})
assert suite.cases[0].messages[-1].role == "user"
assert rubric.reward({"window": True}) == 1.0
```

Use distinct trace IDs. Set `conversation_id` when records share a conversation.
You can also pass canonical `Trace` objects with contiguous recorded chat inputs and
outputs. Only messages retained by the source are available. Use `ReplayInput` to
include unanswered prompts. Review `corpus.exclusions` for rejected traces. Any tool
call or result excludes the entire trace from these text utilities.

Mining groups exact actor inputs, including history, before seeded selection. Each
conversation and any linked duplicates stay in a single partition. Set
`held_out_budget` to request held-out drafts. Inspect `selection.coverage` for
shortfalls when whole groups cannot fill both budgets.

Replay creates one case per complete user and assistant exchange. Use `max_cases`
and `seed` for a repeatable subset. Each represented conversation has total weight
one. Send only `case.messages` to the candidate. A later case includes earlier
recorded replies but never its own target. Store the suite privately and verify
`suite.revision` when restoring it. Recorded replies can be wrong. The caller
supplies judgments against the policy. `reward` averages the deciding checks by
weight. A failed critical check gives zero. Otherwise a missing deciding judgment yields `None`.

## Evaluate Harbor tasks

Use an exported directory, a ZIP, a collection with one directory per task,
or one task directory. The built-in runner uses local Docker on Linux.
Install Harbor separately to keep its dependencies isolated. Only execute
tasks whose images and code you trust. A dry run reads local files without
launching containers or contacting any model.

```bash
uv tool install harbor==0.25.0
exp eval run ./environments --models alpha,beta --repeats 3 --dry-run
exp eval run ./environments --models alpha,beta --repeats 3 --out ./comparison
```

Use `--concurrency` to bound active trials, `--max-turns` to limit actor calls and
`--timeout-seconds` for the whole trial. For each request the runner uses `timeout_seconds`
in the gateway settings (default 300 seconds). Check the server's own deadline too.
The runner accepts single-step tasks with a Dockerfile, instructions and a shell verifier.
It refuses task-defined host variables, Compose overrides, symlinks and extra mounts.
A snapshot allows 4,096 entries, 16 MiB per file and 128 MiB total.

The simulator grades portable tasks by default. Use `--judge-model ALIAS` to send only
the final grading turn, including private history, reference and rubric, to another pinned
chat model. Review its price and access before authorizing. The original task stays frozen.
Changing judges requires a new comparison. The CLI, `plan.json` and `report.json` show both
deployment pins. Only the host holds the gateway key. The verifier uses a private socket.
Embedded executors can use `plan_harbor(..., judge_model=alias, gateway=settings)`, then
`outcome = trial.run_episode(task, complete)` and `TrialGrade.from_episode(outcome)` to retain
findings alongside `outcome.reward`. External tasks use Terminus 2, `--models nop` for verification alone
or `--models oracle` for a reference solution. Docker and third-party costs are separate.

Keep outputs private. `rollouts.jsonl` retains visible history at turn and action limits
and marks missing evidence in `unavailable`. The report groups checks, critical failures
and execution errors by category or code. Only pairs scored for all models count toward
mean reward and pass rate. Full credit passes. Missing grades have no score.
Trial errors allow independent trials to continue within budget. The command saves results
and exits nonzero on execution errors. Reuse the same inputs and output directory (default
under `ROOT/eval/`) to resume. Reconcile uncertain charges before retrying failed trials.

## Judge recorded attempts

Supply one JSON object, a JSON array or JSONL. Use a unique `rollout_id` per attempt,
up to 8 MiB per record and 128 MiB per batch of at most 10,000 attempts. Include visible
messages, tool responses and the final answer when available. For example, `attempt.json`
can contain only an answer. Judging runs no tasks, actors, tools or simulators.

```json
{"rollout_id":"attempt-1","final_answer":"The order was cancelled."}
```

Save this deterministic check as `rubric.json`.
```json
{"checks": [
  {"check_id": "resolution", "label": "Resolution", "question": "Does the answer mention cancellation?",
   "rule": {"kind": "contains", "value": "cancelled"}}
]}
```

```bash
exp eval judge --rubric rubric.json --rollout attempt.json --offline
exp eval judge --rubric ./environments --rollout ./comparison/rollouts.jsonl --offline --out ./grades
```

Rules support case-sensitive `equals` and `contains` on final text and `tool_called` on
a function name. Require only relevant evidence with
`"requires": ["messages", "tools", "state", "answer"]`. List missing or withheld fields in
`unavailable`. A reward may exist without an inspectable trajectory.
The Python `export_report` file `rollouts.jsonl` also works here. It can
provide completed text answers, but lacks the full conversation and tool
history. Missing deciding evidence leaves a new judgment unscored. Saved evidence
cannot prove arbitrary facts about a sandbox's final filesystem.

Supply a single rubric or `{"rubrics": [...]}` keyed by `task_id` with optional
`task_revision`. A simulation directory or ZIP also works as `--rubric`.
Each rollout must match an exported task ID and revision. Offline replay uses
matching findings. A changed policy requires a fresh judgment. Deciding checks
earn weighted credit. A failed critical check vetoes the reward. Supporting
checks are diagnostic. Supporting-only rubrics need an overall verdict even
when rules resolve every check. The paid preview includes that verdict and
local rules still determine their own findings.

Free-text questions without rules require matching recorded findings or a
grader. Python callers can provide a trusted offline `Grader` to
`exp.eval.judge.judge_rollout`. To opt into paid grading instead, specify
`--judge-model ALIAS`. The gateway receives the rubric, reference and
recorded evidence. Never include credentials in the input files.

```bash
exp eval judge --judge-model reviewer --rubric policy.json \
  --rollout ./comparison/rollouts.jsonl --dry-run
```

### Pricing and execution

Both commands use pinned local gateway aliases under `--root` (default
`.exp`) or a JSON or TOML `--gateway FILE` matching `GatewaySettings`.
Include every selected actor, simulator and grader with its exact revision,
capacity and upper-bound token prices. Supply the key through the named
environment variable. For example, replace these illustrative rates,
revision and endpoint with the values for your own gateway.

```toml
base_url = "https://api.experientiallabs.ai/v1"
key_env = "EXPLABS_API_KEY"

[models.reviewer]
kind = "chat"
identity = "your-revision"
context_tokens = 65536
max_output_tokens = 4096
input_usd_per_million = 1.0
output_usd_per_million = 3.0
```

Review the model cost bound before starting. Use `--max-usd` to restrict
cumulative model spend, including earlier work. Each new request or trial
must fit its full reservation. `--yes` accepts the displayed allowance,
including budget warnings. Missing price pins block built-in paid execution.

Python callers can use `plan_harbor`, `execute_harbor` and `read_comparison`
from `exp.eval.harbor`, or `plan_judging`, `execute_judging` and
`read_judgments` from `exp.eval.judge`. An existing scheduler can use
`execute_trial` with its own authorized `TrialExecutor` for a single receipt.

## Direct provider capture on macOS

Capture is experimental. Live Codex capture and recovery from a crashed or frozen Capture
process have been exercised on macOS; broader application and network compatibility still needs testing.

Run `exp capture` in a terminal and leave it open while using your AI applications. It captures
supported traffic across apps using `api.openai.com`, `chatgpt.com`, and `api.anthropic.com`,
including Codex and Claude Code, without a provider picker or changing provider base URLs. Capture
reuses the normal Experiential login, or opens the same login flow when no credential exists. The Capture
tab under API Keys shows the run and its statistics for Platform administrators. A run represents
one foreground Capture process, rather than one application conversation. No separate capture
credential or background capture daemon is required.
Only one Capture process can run per macOS user, including across different preview profiles.

The terminal shows setup progress, live capture counts, and provider-reported input/output tokens.
Token totals use K, M, B, and T with up to two decimals, such as 1.75M for 1,752,000 tokens.
Totals include cached input; missing usage is marked partial or unavailable. Use
`exp capture --verbose` (or `-v`) for timestamped TLS and request events, upload counters, provider
hosts, and the public CA certificate path. Verbose receipts link each request to its saved trace
and upload batch, with a hashed provider response ID, reported tokens, and separate completion
and transport-error indicators. Upload acceptance does not confirm dashboard processing.
Slow verbose output can drop diagnostic events, with a count when output resumes; trace storage
and delivery continue independently.
Approval requests and errors remain visible without verbose output. When macOS reports the
extension awaiting approval, Capture opens Login Items & Extensions and continues once you enable
Mitmproxy Redirector under Network Extensions.

Capture requires Python 3.13 or newer. Other SDK and CLI commands continue to support Python 3.12.
In a checkout, use `uv run --python 3.13 exp capture`. The pinned fork dependencies may require
Rust for the first source build. The first run installs the bundled, signed
Mitmproxy Redirector app at `/Applications/Mitmproxy Redirector.app`. Approve its Network Extension
when macOS asks. Before login, Capture verifies the packaged app and extension signatures against
mitmproxy's expected signing identity, verifies any installed copy it will reuse, and checks the
supported macOS version and installation access. Identical installed app contents are reused
across Python environments without replacing the app or requesting new setup approval.
If your account cannot install or update the app
in `/Applications`, ask your administrator for installation access, then retry as your normal user.

Advanced users can repeat `--domain HOST` to replace the defaults with an exact set, for example
`exp capture --domain api.openai.com`. The filter applies across applications. Only supported
model request paths produce uploaded traces; authentication and unrelated web requests are
forwarded without retaining their bodies.
Captured traces include prompts, responses, and tool content. Incomplete or malformed structured
tool arguments are replaced with a redaction marker. Credential headers are never
copied into uploaded traces. This is separate from anonymous aggregate product telemetry.

The first run creates a private local certificate authority with critical X.509 name constraints
for exactly the selected provider hostnames and requests SSL trust for the current macOS user.
The certificate excludes subdomains and IP addresses. Selecting both a parent hostname and one
of its subdomains is rejected because those exact-host constraints would conflict. The native
macOS and Chromium verifiers enforce the certificate constraints; hostname-specific macOS trust
settings are not used because Chromium does not support them.

Each provider-host set gets a separate CA under `capture/ca-constrained/<scope-hash>` in the same
user-data directory that owns the saved login. `exp capture --verbose` prints its public
`mitmproxy-ca-cert.pem` path. A client with its own trust store may need that public CA configured
explicitly; certificate pinning is not bypassed. Never share the adjacent `mitmproxy-ca.pem`, which
contains the private signing key. Existing unconstrained certificates are not reused or granted
broader trust.

If a client explicitly rejects the Capture certificate, its subsequent connections to that host
pass through with the original certificate and are not captured for the rest of the run. Retry or
reload the affected app after the first failed connection. Capture names the app and host, keeps
partial coverage visible in the terminal, and continues capturing other apps and hosts. If native
process identity is unavailable or the bounded app list is full, all apps pass through for that
host, with the wider exclusion shown explicitly. No client verification or certificate pinning is
disabled. Ambiguous handshake disconnects remain local to the failed connection and do not
turn off capture for future requests. Native write failures also close only the affected connection.
Verbose diagnostics include fixed TLS, request, and DNS-forwarding lifecycle categories, opaque
connection IDs, and DNS-check timeouts or resolver exit codes, without request
content, authentication headers, URL queries, or raw error strings.
If the native capture backend itself exits, Capture stops and reports that failure.

Capture quietly checks provider DNS before starting and every few seconds while running.
Two consecutive failures for the same provider stop interception automatically. A final check
reports whether DNS recovered; Capture does not restart itself or request additional permissions.
The macOS DNS responder process is excluded from interception. DNS attributed to other apps can
still traverse the redirector, so this guard detects resolver failures rather than guaranteeing
uninterrupted application connections. It does not change DNS settings or reset system services.

Interception starts only after an independent watchdog is ready. If the foreground process dies
or its event loop stops sending heartbeats for 15 seconds, the watchdog disables interception
and terminates a stalled owner. macOS UDP sockets remain open across idle periods until their
application closes them or Capture stops. The pinned proxy forks provide that lifetime and
cleanup behavior while retaining the original signed macOS extension.

Run the CLI as your normal user, without `sudo`. Mitmproxy Redirector's Network Extension provides
system-wide interception while the foreground backend is running. Ctrl+C ends that interception;
Capture does not edit `/etc/hosts`, DNS settings, or system proxy settings. There is no reset
command or separate Capture service to stop. The signed app and its macOS approval remain
installed, and the local CA trust remains in the current user's trust store between runs.
Existing intercepted connections may close when Capture stops. Restart an application if its
existing connections prevent a new run from observing requests. Certificate-pinned apps and
unsupported model protocols are not collected. UDP traffic, including QUIC/HTTP3 and DNS,
passes through without inspection; model trace collection currently supports HTTPS over TCP.

Upload failures do not stall model responses. The collector retains bounded private retry files
under the origin-and-organization-specific `capture/spool` directory. The next capture run with
the same endpoint and organization retries pending files using their original batch IDs.
When capture capacity is exhausted, collection drops copies and reports the count while model
traffic continues. The CLI distinguishes captured requests, uploaded batches, and pending batches;
upload acceptance does not imply that cloud projection has finished.
Each run pins the storage origin and organization path configured by Platform. Upload tickets
pointing outside that destination are rejected. Platform remains the trusted recipient and
control plane for captured content.

For an unreleased Platform preview, set both `EXP_GATEWAY_URL` to the preview API `/v1` URL and
`EXP_PLATFORM_URL` to its web origin before `exp login` and `exp capture`. Saved credentials are
bound to their endpoint, so a production login is not silently sent to a preview. If the saved
login belongs to another endpoint, Capture opens normal login for the configured environment;
successful login replaces the saved CLI login. To keep a preview's login and catalog separate,
set `XDG_DATA_HOME` to a dedicated preview data directory and pass a separate `--root` to Capture.
Capture checks the cloud API before starting interception. Live Codex and Claude Code
compatibility remains part of local acceptance; existing open connections may need to be
restarted to enter capture.

## Gateway operation and spending

`exp config budget USD --root ROOT` sets a warning threshold for individual commands.
Trace preparation runs locally and costs $0. The other build stages have unknown costs.
Gateway startup makes no provider call.
An authenticated gateway request is the explicit online model-call boundary. Project selectors
remain frozen for the process lifetime and return only an exact model pool. `--ghost` disables
local traffic content capture; gateway authentication, replay, attempts, and usage accounting
stay enabled.

The default and project gateway forms use one gateway lifecycle. It binds only `127.0.0.1`, starts with no
provider call, and requires an explicit provider environment reference, exact model alias, identity,
grant, and a virtual key. Interactive first-run setup can persist multiple provider connections and
creates one initial gateway alias; additional deployments and certified pools remain explicit
gateway configuration. From the interactive home screen, `Setup Gateway` also offers a confirmation-gated
reconfiguration path for an initialized gateway: it replaces the selected provider and alias revisions
while preserving existing identities, keys, grants, usage, and history. `exp --non-interactive --json` returns `gateway_not_initialized` plus exact
next commands on an empty root, and a note that an alias serving tool-calling clients such as coding
agents needs `--supports-tools --supports-streaming-tool-arguments`. `exp --check` validates local readiness without binding.
First-run setup prints `EXP_GATEWAY_URL` and the newly issued `EXP_GATEWAY_KEY` before readiness is
checked, so the credentials remain available even when a provider route is not ready. The gateway-
specific variables avoid overwriting an upstream provider's `OPENAI_API_KEY`. The error names the
unavailable alias and provider configuration; fix that configuration and rerun `exp`. If the
one-time key was not saved, issue a replacement with
`exp config gateway key issue IDENTITY --key-id KEY --json`.
The accounting database stays content-free. Local traffic content is captured separately by default
into a plaintext SQLite file under the root (the launch receipt names it as `traffic_database`);
use `--ghost` to disable it. See [local traffic capture](reference/local_gateway_traffic.md).
`exp` reads a `.env` file in the current directory at startup, so provider keys placed there are
visible to every gateway connection that names them; keep secrets elsewhere if that directory is
shared. Aggregate PostHog telemetry is on until `exp config telemetry disable`.

`exp run --request-timeout SECONDS` sets the total budget for one request, failover included
(default 120, at most 3600). A streamed answer cut at that limit ends with an explicit error event
naming the time limit (Chat: an error chunk then `[DONE]`; Messages: an `error` event with no
`message_stop`; Responses: `response.failed`), never a stream that simply stops, so a client can
tell a cut answer from a finished one.
Raw virtual keys and resolved provider credentials are never copied into capture or accounting.
`GET /usage` and `GET /usage.json` expose the same schema-v3 content-free overall and per-identity
counts, token usage, latency, terminal states, and attributed estimated cost. Their attempt-only
`by_billing_source` buckets conserve attempts, tokens, known cost, unknown-cost attempts, and
terminal states across `host_managed` and `customer_managed`; logical request counts are not
partitioned. `by_client_app` attributes each request to the calling app (Claude Code, Codex,
OpenCode, Hermes Agent, and the rest of `exp.runtime.gateway.client_apps.ClientApp`), classified
from the `User-Agent`, Codex `originator`, `X-Title`, and `HTTP-Referer` headers. A caller no
app rule names is reported by its caller kind (OpenAI, Anthropic or Vercel AI SDK, browser, curl,
or custom code); only one with no recognizable header reports as unidentified. Estimated cost is not provider invoice cost.

One-time virtual-key material appears only in the successful key-issue receipt or a newly created
mode-`0600` output file. Human key issuance on a non-terminal requires `--json` or `--output`.
Provider catalogs and gateway SQLite store an environment-variable name, never a raw credential
value. Interactive `exp config providers` persists a pasted key in the platform user-data file
(`~/.local/share/exp/auth.json` on Linux) and can replace or remove that stored key when the
same provider is edited again. Runtime commands never prompt. They resolve an explicit
caller-supplied environment mapping first, then a non-empty process environment value, then
the stored key for that connection ID. Environment values override the store without rewriting
it. Missing credentials fail with the environment name and a recovery that points at
`exp config providers`. The model picker accepts multiple models from each provider (Space toggles
selections). Confirm the selected aliases to save them to the catalog.
Reasoning choices come from the selected deployment or maintained provider contract; DeepSeek
shows its distinct off (`none`), low, high, and max modes instead of compatibility aliases.
Bedrock stays on the AWS credential chain. Current provider revisions
live in SQLite. Immutable serving snapshots bind exact revisions.

To add ordered failover, first author each deployment as a direct alias with the same
`--exact-model`. Then certify their equivalence and order with:

```console
exp config gateway pool certify PUBLIC_ALIAS \
  --deployment-alias PRIMARY --deployment-alias SECONDARY \
  --exact-model EXACT_MODEL --certification-id CERTIFICATION \
  --provenance PROVENANCE --evidence-sha256 SHA256 \
  --certified-at TIMESTAMP --expected-catalog-sha256 CATALOG_SHA256 \
  --revision REVISION --root ROOT --non-interactive --json
```

`--expected-catalog-sha256` prevents stale authoring from activating a different catalog. Every
pool member must resolve to the same exact model identity. Retryable transport, availability, rate,
and malformed precommit failures may advance through the certified order. Refusal fallback requires
the explicit `--refusal-failover` option and is persisted on that alias revision. No failure can
switch providers after outward text, refusal, or tool-call output commits the response.

Direct deployments declare `--billing-source host_managed` or `customer_managed`. The selected
value is frozen on each physical attempt before dispatch and remains unchanged across catalog
replacement and restart. Usage JSON and HTML expose content-free physical-attempt buckets by source;
they do not partition logical request counts. Legacy schema-v1/v2 attempts migrate explicitly as
`customer_managed`.

Monthly serving limits are separate from the one-shot `exp config budget` warning. They use
integer nano-USD (a billionth of a dollar; `20000000000000` is $20,000) and explicit immutable UTC
periods. The local team, an identity, a total alias
pool, and each provider deployment can have overlapping hard limits:

```console
exp config gateway budget set --period 2026-08 --scope identity \
  --identity TEAM_MEMBER --limit-nano-usd 20000000000000 \
  --root ROOT --non-interactive --json
exp config gateway budget set --period 2026-08 --scope deployment \
  --alias PUBLIC_ALIAS --pool EXACT_POOL --deployment AZURE_DEPLOYMENT \
  --limit-nano-usd 10000000000000 --root ROOT --non-interactive --json
exp config gateway budget set --period 2026-08 --scope deployment \
  --alias PUBLIC_ALIAS --pool EXACT_POOL --deployment BEDROCK_DEPLOYMENT \
  --limit-nano-usd 10000000000000 --root ROOT --non-interactive --json
exp config gateway budget remaining --period 2026-08 --root ROOT --json
```

Omit required values in an interactive terminal to receive prompts. Pass `--non-interactive` to
fail immediately instead. `--replace` changes a configured limit without deleting the month or its
spend. Exhausting one deployment continues to the next certified exact-model route. Exhausting all
applicable shared capacity returns OpenAI `insufficient_quota`. By default an unpriced attempt is
admitted and recorded as unknown cost; `budget remaining` reports the unknown-cost attempts and
their observed token volume. `--strict-unknown-cost` on `budget set` opts one limit into failing
closed instead: unpriced attempts are rejected, recorded unknown-cost attempts block the limit even
after `--replace` raises it, and `exp config gateway budget reconcile --period 2026-08 --scope
team --assigned-cost-nano-usd COST --root ROOT --non-interactive` settles each unknown-cost
attempt at an explicit assigned cost and restores service with exact per-attempt attribution.
There is no budget reset job and no budgets dashboard.

## Local project state

`gateway/traffic.db` holds local traffic captures, trace imports, project configuration and
immutable artifact manifests. Large payloads live in `projects/PROJECT/blobs/`. Back up the
database and its referenced blobs together. Prepare writes a human-readable report under
`projects/PROJECT/runtime/build-prepare/`. The project store accepts schema 5. If a
project has an incompatible configuration, keep it with the release that created it and
prepare the original export under a fresh project name. Catalogs with unsupported model
roles or training metadata also require fresh configuration. Use `--root` to choose a
separate directory without overwriting existing files.


## Gateway clients

Official OpenAI SDK clients use the issued virtual key and loopback base URL:

```python
from openai import OpenAI

with OpenAI(api_key=VIRTUAL_KEY, base_url="http://127.0.0.1:8000/v1") as client:
    response = client.responses.create(model="PUBLIC_ALIAS", input="hello")
```

Release evidence fixes the SDK at OpenAI `3.0.0` and covers `OpenAI` plus `AsyncOpenAI`, Chat
Completions plus Responses, and stream plus non-stream calls. Provider protocol fixtures are
deterministic. Hosted-provider runs require credentials and are reported separately in
[`release-scope.md`](release-scope.md); fixture success is not presented as a live-provider result.
