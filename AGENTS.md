# Agent guide — experiential

Experiential serves model gateways, captures traffic, runs exp-code and prepares local trace
exports. All importable Python code lives under `exp/`. Benchmark data is external input.

## Product and repository boundaries

Make open-source Experiential excellent for individual users. Keep enterprise operations,
organization management, billing, and deployment orchestration in other repos. Enterprise
builders can build that layer themselves, but this boundary must never compromise our
gateway's performance, security, or maintainability.

Public code, documentation, commit messages, PR descriptions, and comments must describe the
standalone open-source behavior. Keep private repository links, internal deployment details,
customer information, and private operational or experiment evidence in private repos or local
records. Limit disclosure cleanup to sensitive cases; preserve legitimate public interfaces
and ordinary technical terminology. Keep shared interfaces small, performant, and reliable.

## Engineering standards

### 1. Toolchain and repository checks

Use `uv` and Python 3.13+ for development and the full suite so Capture's conditional
dependencies are installed. CI also checks the published SDK and Capture help on Python 3.12.
Build the native gateway from a checkout with a Rust toolchain.

**Before every commit**, lint and check formatting with Ruff and type-check with ty across
the entire repository.
Use the single root `pyproject.toml` for both tools. Run the relevant tests for each change.
The full Python gate includes pytest. Run these commands from the repository root.

```bash
uv sync --extra dev
uv run ruff check .
uv run ruff format --check .
uv run ty check
uv run pytest -q
```

The first command sets up the environment. `just gate` repeats the four checks.
All checks must pass. Resolve failures in scope. Record unrelated failures separately and
keep fixes out of the patch unless they block meaningful validation.

#### File size

Keep every tracked file with a covered suffix at **999 physical lines or fewer**, counting
blank lines and comments. [The layout check](./exp/tests/repo_layout_test.py) lists the
covered source, configuration and documentation suffixes in `HAND_AUTHORED_SUFFIXES`.
Python `*_test.py` modules and generated `package-lock.json` files are exempt. Other lockfiles
such as `uv.lock` and `Cargo.lock` fall outside the suffix list. Keep generated code under
`generated/` and never edit it by hand.

### 2. Test placement

- **Unit tests** belong beside the module they cover. Pair each Python application module
  under `exp/` with one tracked `<module>_test.py`. For example, pair `exp/build/service.py`
  with `exp/build/service_test.py`. A module docstring alone is fine until there are meaningful
  tests. Never add a vacuous test.
- **Integration and package-wide tests** belong in the owning package's `tests/` directory,
  such as `exp/runtime/gateway/tests/`. Put repository-wide checks in `exp/tests/`. There
  is no top-level `tests/` directory.
- The pairing check skips `__init__.py`, `conftest.py`, test modules and files under `tests/`.
  Outside a `tests/` directory, a `*_test.py` file must have a matching `.py` sibling.
  Pytest uses `testpaths = ["exp"]` and `python_files = ["*_test.py"]`. The
  [layout check](./exp/tests/repo_layout_test.py) enforces pairing in both directions.
- Follow rules 10 and 11 for regression coverage and end-to-end verification.

### 3. Python types and docstrings

- Prefer concrete types and explicit Pydantic models and fields. Avoid `Any`, bare `dict`
  or `object`, and untyped `**kwargs` where a concrete type is practical. For arbitrary JSON
  objects, use `exp.common.core.artifacts.JsonObject`.
- Follow PEP 257 with Google-style docstrings. Every Python file needs a module docstring.
  Document every class, function and method, including private and nested definitions,
  validators, protocols, tests and fixtures. Document an overloaded callable once on its
  implementation. In declaration-only `.pyi` files, document the module and classes.
  Individual signatures may omit docstrings.
- Start with a concise summary of the contract. A trivial callable can use a single line.
  For nontrivial behavior, explain relevant inputs, outputs, side effects, and errors. Use
  `Args:`, `Returns:` or `Yields:`, and `Raises:` where applicable. Document every parameter
  when using `Args:` except the implicit instance or class. Keep CLI help user-facing.
- Document every field declared by a dataclass or Pydantic model in its Google-style
  `Attributes:` section. Use the Python field name and explain meaningful defaults, constraints,
  and behavioral caveats. Include overridden fields. Document inherited fields at their owner.
  Class variables, initialization-only parameters and Pydantic private attributes are not fields.
  Keep field declarations together and do not place standalone strings after them.
- Ruff checks Google formatting and documented parameters. Run
  `uv run pytest -q exp/tests/repo_docstrings_test.py` to check private and nested definitions,
  model fields and inline strings across tracked Python files. Review explanations for accuracy
  and check user-facing command help when editing Typer docstrings.
- **Never use the `print` builtin.** Ruff enforces this with `T20`. Send diagnostics and progress
  through a module logger (`logging.getLogger(__name__)`). Present deliberate user-facing CLI
  output through a local Rich `Console` owned by the command module.

### 4. Package structure

Organize code hierarchically by domain. Keep application code out of the flat `exp/`
namespace. Production imports may point inward in the order
`exp.cli` → (`exp.build`, `exp.eval`) → `exp.runtime` → `exp.common`. A package can use any inner layer.
Build and evaluation are independent application packages. Neither imports the other.
Common has no outward dependencies. The [import checks](./exp/tests/repo_import_boundaries_test.py)
enforce this direction and check for cycles between the four layers.

- `exp/cli/` owns command composition, arguments and presentation. `exp/build/` owns
  staged application orchestration.
- `exp/eval/` owns Harbor comparisons, recorded-rollout judgments, persistence and reports.
  Python comparisons over prepared tasks accept an `EvaluationRuntime`. Keep environment
  construction, scenario mining and rubric authoring in the build domain.
- `exp/runtime/` owns execution. Provider clients live in `exp/runtime/models/providers/`
  and share HTTP transport contracts in `exp/runtime/transport/`.
  Provider-neutral gateway request, stream-event, target and persistence interfaces live
  under `exp/runtime/gateway/`. Its `lifecycle.py` composes local implementations for launch.
- `exp/common/` owns cross-domain contracts, metadata, configuration and telemetry.
  Exact deployment metadata and singleton catalog normalization belong in `exp/common/models/`.
  Keep gateway-only protocol and integer-pricing fields out of `ModelCapabilities`.
  Its identity digest stays frozen for router artifact compatibility.

#### Interfaces and implementations

- Use a small typed protocol or abstract class where consumers need interchangeable behavior.
  Plain functions, data models and internal helpers can stay concrete.
- Keep shared interfaces, data contracts and domain errors in an implementation-independent
  base package or module within the owning domain. Choose a descriptive name. A directory
  named `base/` is optional. Put concrete alternatives in sibling packages or modules.
- Implementations import the shared contracts. The base must never import its implementations,
  even indirectly through package initializers. Select and construct implementations in a
  registry, factory or application entry point.
- Consumers depend on the smallest interface they need. Document expected failures, side
  effects and lifecycle guarantees. Test doubles must honor the same contracts as real
  implementations. Exercise interchangeable implementations through the shared interface.

For example, `exp/build/base/interfaces.py` defines `Stage`, `exp/build/prepare/service.py`
implements it, and `exp/build/registry.py` binds the stages. The pipeline consumes the stage
contract. For a module-level example, `exp/runtime/transport/contracts.py` defines the
transport interfaces used by the sibling HTTPX and scripted implementations.

## CLI package ownership

- `exp/cli/app.py` owns root command composition only. Command implementations live in the
  `build/`, `capture/`, `code/`, `config/`, `eval/`, and `gateway/` packages.
  Gateway serving and the default home screen live under `gateway/`. The existing
  `exp/cli/auth.py` module owns `exp login`.
- `exp/cli/providers/` owns provider discovery, model selection, and catalog setup shared by
  commands. Command-specific orchestration stays with its command package.
- `exp/cli/shared/` owns reusable terminal, Typer, consent, picker, and progress primitives. It
  must not import command packages. `exp/cli/providers/` may import `shared/`, but it must not
  import command packages.
- Keep the `exp/cli/` root closed to new command implementation modules.

## Evidence and routing lifecycle

- **Build stage contracts are frozen.** Never change the public inputs, outputs,
  reader interfaces, checkpoint semantics or behavioral guarantees of `prepare`,
  `analyze`, `ground`, `sample` or `export` without explicit human approval.
  Keep each stage a black box. Alternative implementations must satisfy the same
  contract and its tests. Consume earlier evidence through the immediate
  predecessor's public reader. A shared type can travel through the predecessor's
  contract without giving a consumer direct access to earlier stages. The
  [import checks](./exp/tests/repo_import_boundaries_test.py) distinguish these
  handoffs from pipeline composition, private transfer and standalone replay.
- `exp/common/traces/ingest/` owns reusable source parsing, trace normalization, provenance,
  streaming and import persistence. Gateway-specific capture/protocol adapters live under
  `exp/runtime/gateway/ingest/` and supply canonical evidence to the shared ingestion layer.
- Stage packages under `exp/build/` own their typed inputs, previews and execution. The
  registry binds those inputs and lists the concrete plan types for serialization. The
  pipeline depends only on the stage protocol and shared contracts in `exp/build/base/`.
  The matching command modules in `exp/cli/build/` declare the interface and present results.
- `exp build` is a group locked to `prepare`, `analyze`, `ground`, `sample`, `export`, and `run`.
  Each command takes `PROJECT`, `--root`, and `--dry-run`. Stage planning and checkpoint
  contracts live in `exp/build/`; CLI modules only declare commands and present results.
  `prepare` takes explicit `--traces FILE --source FORMAT` with a unique `--source-id` per
  file for multiple exports. It normalizes and redacts through common ingestion and saves
  a sanitized import, request and call evidence, leakage groups, reports and an exact
  checkpoint. `--bundle-out` and `--restore` transfer that checkpoint and its dependencies.
  Its dry-run parses locally, quotes $0, and writes no durable state. `analyze` takes an
  explicit preparation checkpoint via `--input`. It scores and reviews the entire corpus
  through pinned Experiential gateway aliases after a local read-only cost preview.
  It stores reviewed families, unassigned requests and separate actor error scores.
  `ground` constructs family simulators and offers disabled, advisory and blocking
  replay review. `sample` freezes tasks with private grading and episode settings.
  `export` writes private Harbor directories and optional ZIP archives. Keep the
  portable trial in `exp/runtime/simulation/` and the actor choice outside the task.
  `run` checks the selected stages before starting, then authorizes each paid plan
  against its exact predecessor. It accepts sources or an explicit resume checkpoint.
  There is
  no flat `exp build PROJECT` route or interactive build wizard.
  Imports preserve source provenance, prompts, tools, results, exclusions,
  and model identity in shared `<root>/gateway/traffic.db` storage. Each completed stage
  checkpoint binds an exact output artifact and predecessor through manifest references.
- New file trace sources belong in `exp/common/traces/ingest/`, normalize into the `Trace` and
  `TraceSpan` contracts in `exp/common/traces/`, and register with the explicit shared source table.
  Runtime-specific source adapters stay with their runtime owner. Common ingestion never imports
  runtime or build code. The consuming command selects its source.
- Interactive `exp` opens the home screen. `Run Gateway` starts the authenticated multi-alias
  gateway on loopback, running setup when needed. `Setup Gateway` configures it without
  starting the server. `exp run` starts it directly. `exp run PROJECT` and `exp --project PROJECT`
  serve one frozen project alias through the same gateway. Use `--policy ID` to select a policy.
- The native gateway serves OpenAI Chat Completions, Responses and Models, Anthropic Messages,
  and Google Gemini. See `docs/reference/gateway-google-protocol.md` for Gemini decoding in
  `exp/runtime/google_protocol/` and native encoding. Public OpenAI request and response types
  come from the official SDK. Chat retries use `Idempotency-Key` and Responses continuations
  use `previous_response_id`. Never join unrelated Chat callers by transcript prefix or require
  proprietary request fields or headers for these operations.
- Local gateway traffic capture is on by default. `--ghost` disables new content capture.
  Authentication, in-memory replay and content-free accounting remain active. A project
  launch disables the separate project journal. Request-time embedding failure uses the
  frozen conservative baseline. Routing never mutates the policy or its evidence.

## Gateway execution

- Runtime code under `exp/runtime/` owns model clients, capture and frozen router execution.
  The gateway serves only explicit active aliases. The `--project` form serves one frozen policy.
- Isolate catalog failures per alias. If the active snapshot cannot load, `lifecycle.py`
  can use a prior revision verified by `alias_fallback.py`. Record the revision actually
  served. A model-chain authority failure must never select an earlier revision.
- Exclude aliases that cannot serve natively and report them as unavailable in the startup
  receipt and `catalog.aliases_excluded` log. Calls to those aliases return 503. Serve the
  other valid aliases through the Rust data plane. A bad catalog row must never crash the
  worker or switch to another serving implementation. Fail startup if no alias can serve.
  The private gateway owned by `exp.load_router` also checks `native_serving_blockers`
  for its single project alias.

## CLI surfaces

- Online selection and provider execution belong to `exp/runtime/router/` and the gateway.
  The gateway verifies pinned evidence before it loads a frozen policy. Router fitting and
  managed model training are unsupported.
- The root CLI is locked to `build`, `capture`, `code`, `config`, `eval`, `login`, and `run`.
  `eval` is limited to `run` for Harbor and `judge` for saved attempts. Offline judging
  never starts an actor, simulator or network client. `code`
  passes every argument to the pinned exp-code release and owns no options of its own. Capture runs
  in the foreground with no management subcommands. The config group is locked to `budget`,
  `gateway`, `providers`, and `telemetry`. Widening any of those command sets, whether
  with a command, an alias, or a flag, needs the same scrutiny as a public API change.
  `exp/cli/app_test.py` and the release tests enforce the command and distribution shape.
  Check the full gateway command tree in `exp/cli/gateway/app.py` when updating the deferred
  group in `exp/cli/config/app.py`.
- For every paid one-shot CLI workflow, use
  `exp.cli.shared.consent.require_spend_consent` after a credential-free conservative
  estimate and before credential or provider-client construction. The setting in
  `.exp/settings.toml` is a per-command warning budget. Capped estimates at or below half
  run automatically. Higher, unknown or uncapped estimates need explicit confirmation.
  An over-budget estimate must warn and offer a default-no choice to proceed.
  `--yes` explicitly authorizes the displayed estimate, including budget overruns. Component
  budgets use the same consent path. Execution must honor the approved estimate without
  changing saved warning budgets.
- Long-lived gateway serving is exempt from one-shot spend consent. Startup makes no provider
  call. Gateway clients, including `exp config gateway call` and `exp code`, rely on key
  grants, monthly limits and content-free attempt accounting at the gateway.

## Writing

- Do not modify `README.md` without explicit user approval for that file. A request to implement,
  document, publish, or open a PR does not imply approval to change the README; ask first.
- No em dashes in any NEW writing: code, comments, docstrings, docs, UI copy, commit messages, or
  PR descriptions. Use a comma, a colon, parentheses, a period, or a plain hyphen instead, or
  restructure the sentence. The rule applies to a diff's added lines and is checked in review
  (the /ready-for-merge audit); pre-existing occurrences (including in this file) are
  grandfathered and cleaned opportunistically when a line is edited anyway, not in bulk sweeps.
  Verbatim data quoted inside code fences keeps its original punctuation.
- Production code and docstrings must describe the current behavior, contract, and rationale as a
  self-contained system. Do not reference commit SHAs, deleted implementations, refactor history,
  prior architecture, or the process used to build the code unless required to explain an active
  backward-compatibility constraint. Historical provenance and migration narratives belong in
  design documents, pull requests, or changelogs, not in the implementation.

## Repository and workflow rules

Rules 1 through 4 are in [Engineering standards](#engineering-standards).

5. **The top level is a closed allowlist.** The tracked top-level directories are exactly: `exp/`,
   `agent/`, `docs/`, `assets/`, `.claude/`, `.github/`, `.gitlab/`. That list is closed.

   `.agents/` is the one sanctioned scratchpad: a local, gitignored working directory for agent
   sessions (notes, probe scripts, run outputs). It is never tracked, never part of a PR, and
   nothing under `exp/` or `docs/` may reference a path inside it. Anything in a scratchpad worth
   keeping gets promoted into a real surface or an external repo before the work merges.

   **Agents must never create a new top-level directory.** Not for scratch work, not for a
   one-off script, not for output, not "temporarily". If work does not fit an existing surface,
   put it under the closest one and say so - do not invent a sibling. The only way a new
   top-level directory is ever added is that a human names the exact directory and grants
   permission for that name; then, in the same change, it is added to `ALLOWED_TOP_DIRS` in
   `exp/tests/repo_layout_test.py` and documented here. Blanket approval to "restructure" or "add whatever
   you need" is not permission for a directory name. Absent that, an agent that wants a new surface
   asks and waits. The same rule binds top-level FILES, against `ALLOWED_TOP_FILES` in the same
   test. Both lists are enforced by the gate, so an unapproved path fails CI rather than landing
   quietly. What each surface is for:
   - `docs/` holds **reviewed public documentation**. Use `docs/research/` for completed
     writeups, `docs/research/figures/` for rendered figures and `docs/reference/` for
     how-to references verified against main. Reserve `docs/cookbook/` for end-to-end
     walkthroughs on one benchmark with a real CLI command and artifact for each step.
     Keep the CLI map and saved outputs in `docs/usage.md`, supported and excluded release
     claims in `docs/release-scope.md` (checked by `exp/tests/release_test.py`), and CI
     conventions in `docs/gitlab-ci.md`. Index each doc and its purpose in `docs/README.md`.
     Keep raw result JSON, vector sources, design notes and drafts out of Git. Check references
     and preserve durable evidence before updating or removing superseded material.
     Reproduction lives in the report itself, quoted as public `exp` API/CLI plus the exact
     parameter pins.
     Everything generated stays out of git: project evidence and model artifacts under the local
     `.exp/` root, distribution archives under ignored `dist/`, and external benchmark inputs.
     Never commit local settings files (`settings.toml` anywhere).
   - `assets/` contains the small, reviewed visual assets referenced by the README and public docs.
   - `exp/` is the flagship package and the only importable code. Domain subpackages own their
     area under the rule 4 hierarchy. Provider-neutral model contracts live under
     `exp/common/models/`, and explicit HTTP-backed clients live under
     `exp/runtime/models/providers/`.
   - `.claude/` — checked-in agent skills (e.g. `/ready-for-merge`); local files
     (`settings.local.json`, locks) stay gitignored.
   - `agent/` contains the open-source TypeScript coding and cowork agent
     (`@experiential-labs/exp-code`), built on an exact-pinned Pi coding agent, and its short
     npm alias `exp-code` under `agent/alias/`. Keep its tests, lockfile (`package-lock.json`)
     and bundle script here. `exp code` launches the pinned scoped release.
     `agent/desktop/` is its private Electron application package, with a separate lockfile;
     it bundles this same runner and does not publish an additional npm distribution.
   - `.github/` holds the gate, gateway-latency, python-package, agent, agent-release
     and desktop-release workflows.
   - `.gitlab/`: GitLab CI. `.gitlab/ci/` holds one file per pipeline area, included by the
     root `.gitlab-ci.yml`; its `osv-scanner.toml` is the shared advisory policy for both CI
     systems. `docs/gitlab-ci.md` describes the conventions.

   Keep scratch work outside the checkout or in the ignored `.agents/` directory described
   above. Promote durable writeups to `docs/research/`, verified how-to guides to
   `docs/reference/` and reusable Python code to `exp/`.

6. **Benchmark data is external input.** `exp build prepare` consumes declared local source
   exports or restores a verified bundle. `exp build analyze` consumes verified preparation
   evidence. Do not vendor benchmark inputs or capture scripts.

7. **Give reusable workflows a clear owner.** A workflow has exactly one home, inside `exp/`.
   If a workflow is generally useful, implement it in `exp/` and expose it through the CLI. When a
   published dependency already owns the right contract, prefer its public API; use a separate
   implementation when requirements differ materially and document the boundary.

8. **Keep imports explicit and fail-fast.** Put imports at module scope unless moving them is
   required to break a real circular dependency. Declaration-only CLI command modules may defer
   their execution-module import until command dispatch to satisfy the startup-isolation gate:
   help and configuration must not load build execution machinery. Execution modules keep imports
   at module scope. Do not defer imports for optional convenience, and do not catch
   `ImportError`/`ModuleNotFoundError` to silently fall back to alternate behavior.

9. **Design every public surface from the perspective of a dev using it.** Before implementing a
   feature, write the call site first — the Python snippet or CLI invocation an outside developer
   would type — and judge it: is it obvious, minimal, and hard to misuse? Public surfaces (the
   `exp` Python API, CLI commands, pydantic models) stay small, composable, and explicitly typed.
   Extend via the existing seam for that concern (a canonical trace loader, build stage, runtime
   model client, or router catalog) when that seam matches the new behavior. If it does not,
   introduce a focused abstraction and document why; do not force distinct semantics through an
   ill-fitting seam or accumulate special-case flags. Error messages are part of the interface: a
   failure a user can hit must say what went wrong *and* what to do about it.

10. **Tests protect behavior.** Add regression coverage for evidence, runtime and routing changes. When practical, start with a failing test. Bug fixes should capture the repro
    before the fix; when that is unsafe or cannot be isolated, explain why and add the strongest
    targeted regression check available. Treat failures as a coevolution loop: a failing test
    means the test or implementation may be wrong. If a test encodes an outdated expectation,
    update or remove it with a stated reason. Never weaken a test merely to get green.

11. **Verify end-to-end before claiming done.** Unit tests passing is necessary, not sufficient.
    For anything with a runtime surface, actually drive it — run the CLI command, hit the served
    endpoint, render the figure — and confirm the observed behavior, not just the exit code.

12. **Improve automated components by inspecting their actual outputs.** Use representative
    inputs and compare concrete results before and after a change. For example, inspect
    prepared traces alongside their source records, exclusions and redactions, or compare
    routing decisions against the requests that triggered them. Investigate disagreements
    before claiming an improvement.

13. **Run `/ready-for-merge` before every PR merge.** No PR is merged until the
    `ready-for-merge` skill (`.claude/skills/ready-for-merge/SKILL.md`) has been run and passes:
    `/code-review --fix` at an effort level scaled to the PR's breadth (see the skill), every
    review comment (Cursor, Codex, humans) resolved, and a full AGENTS.md compliance audit
    of the diff. When opening or updating a PR, fetch Cursor and Codex review comments in the same
    turn and address them immediately: fix valid findings, reply on the thread, and resolve
    it. Request `@codex review` after each push and verify both reviewers completed on the
    final commit. Do not wait for `/ready-for-merge` to start that loop.

14. **No silent legacy, shims, or backwards compatibility.** Any legacy path, shim,
    compatibility constant, migration branch, deprecated alias, versioned fallback, or other
    backwards-compatibility mechanism must be reported explicitly and approved before it lands.
    These are costly decisions: they grow the codebase and its complexity permanently. The
    project does not guarantee those contracts right now; with few users we stay flexible and
    remove as much of that weight as we can, because once there are real users the flexibility
    disappears. The default is a hard cutover: stale persisted contracts fail closed and require
    a fresh setup, with no migration path, unless a human explicitly approves one.

15. **All visuals follow the brand system.** Research figures, README/docs images, frontends, and
    any UI must look clean and minimal — Vercel/Notion/Apple-like: white background, generous
    whitespace, no chartjunk, left-aligned titles, hairline grids. All accents come from the brand
    palette; do not introduce ad-hoc colors:
    - Ink (text/titles): `#0a0a0a` · Grid/hairlines: `#ececec` · Background: white
    - Accents, in order of use: `#0070f3` (primary blue), `#7928ca` purple, `#f5a623` amber,
      `#ee0000` red, `#50e3c2` teal
    - exp-code desktop follows the Experiential website. Use green (`#168a49`) on light
      surfaces and mint (`#b6f7c8`) on charcoal in dark mode. Error text uses `#dc3c3c`
      in light mode and `#f87171` in dark mode. Keep these theme tokens in
      `agent/desktop/src/renderer/style.css`.
    Rendering scripts for one-off visuals do not belong in the repository (rule 5).

16. **Follow prior art; one mechanism per concern.** Before building anything, find how the
    codebase already does it and do it that way, even when the existing mechanism is less
    convenient than a fresh one. An existing mechanism carries cases a new one will miss. A second
    mechanism for a concern listed below is not added beside the first: either extend the owner,
    or migrate every existing call site to the new one in the same change series. Parallel work
    sessions are the usual source of drift, so check this map before writing code:

    | Concern | Owner | Use |
    | --- | --- | --- |
    | Python documentation checks | `pyproject.toml`, `exp/tests/repo_docstrings_test.py` | Ruff checks Google style. The repository test checks private definitions and declared model fields without importing application code. |
    | Provider-neutral usage and cost aggregation | `exp/common/models/economics.py` | `combine_economics` preserves measurement provenance and distinguishes missing counts from observed zeros. |
    | Gateway input validation | `exp/runtime/gateway/message_validation.py`, `exp/runtime/gateway/request_surface_fields.py` | The model validators call `require_message_coherence` for each turn and `require_request_coherence` for the complete request. |
    | Gateway platform authority | `exp/runtime/gateway/platform/interfaces.py`, `exp/runtime/gateway/sqlite/platform.py` | `GatewayPlatform` combines the storage-neutral protocols. `SQLiteGatewayPlatform` implements them locally. Keep public views in `exp/runtime/gateway/management_views.py`. |
    | Gateway control store failures | `exp/runtime/gateway/interfaces.py`, `exp/runtime/gateway/store_errors.py` | Implementations of `GatewayControlStore` use the shared authority errors. Reserve `InvalidVirtualKeyError` for rejected credentials and distinguish lookup outages from key failures. |
    | Native gateway components | `exp/runtime/gateway/native_components.py`, `exp/runtime/gateway/lifecycle.py` | `NativeGatewayComponents` defines the routing, catalog, batch and accounting interfaces. Local startup owns the synchronous group-commit writer and its health and shutdown. Hosts can supply their own synchronous writer or settle directly through their ledger. |
    | Asynchronous video jobs | `exp/runtime/gateway/video/engine.py`, `exp/runtime/gateway/video/registry.py`, `exp/runtime/gateway/video/sqlite_store.py` | `VideoEngine` consumes the job store, optional output store and provider protocols. Local startup supplies `SQLiteVideoJobStore`. The native bridge injects `default_video_clients`. Veo and xAI share `exp/runtime/gateway/video/provider_http.py` for transport and failure classification. |
    | Asynchronous batch providers | `exp/runtime/gateway/batch/providers.py`, `exp/runtime/gateway/batch/engine.py`, `exp/runtime/gateway/batch/registry.py` | `BatchEngine` takes an explicit mapping of `ProviderBatchClient` instances. Hosts inject their own clients or call `default_batch_clients` to construct the adapters in `exp/runtime/gateway/batch/openai.py`, `exp/runtime/gateway/batch/anthropic.py` and `exp/runtime/gateway/batch/openrouter.py`. They share HTTP checks in `exp/runtime/gateway/batch/provider_http.py` and progress and result decoding in `exp/runtime/gateway/batch/provider_results.py`. |
    | Gateway retry and load policy | `exp/runtime/gateway/native_retry.py`, `exp/runtime/gateway/rung_load.py`, `exp/runtime/gateway/rung_admission.py` | `next_route_candidate` selects retries. `RungLoadRegistry` owns locking and ticket lifetimes for rate and cache updates. |
    | Request ledger transitions | `exp/runtime/gateway/ledger.py`, `exp/runtime/gateway/ledger_requests.py` | `SQLiteAttemptLedger` owns authority checks and transaction scope. `record_request` and `finish_request` use its open connection. |
    | Protocol field declarations | `exp/runtime/google_protocol/wire_models.py`, `exp/runtime/openai_protocol/wire_models.py`, `exp/runtime/openai_protocol/chat_wire.py`, `exp/runtime/openai_protocol/responses_wire.py` | Keep shared OpenAI message types separate from endpoint schemas. Decode embeddings in `exp/runtime/openai_protocol/embeddings_requests.py`. |
    | Durable router journal | `exp/runtime/router/journal_events.py`, `exp/runtime/router/journal.py`, `exp/runtime/router/journal_validation.py` | `RuntimeInteractionJournal` coordinates persistence. The event models and content identities are shared with the state transition checks. |
    | Build stage composition | `exp/build/service.py`, `exp/build/registry.py`, `exp/build/base/interfaces.py`, `exp/build/unavailable.py` | `plan_build` and `execute_build` use `select_stages` to bind request inputs once. Each handler implements `Stage`. Use `UnavailableStage` for a stage that cannot run yet. |
    | Environment analysis | `exp/build/analyze/service.py`, `engine.py`, `artifacts.py`, `tagging/`, `families/` | Keep feature probabilities and actor errors separate. Verify the entire preparation and analysis chain before reuse. Preserve progress and spend on resume. |
    | Simulator, task and package handoffs | `exp/build/analyze/artifacts.py`, `exp/build/ground/service.py`, `exp/build/sample/service.py`, `exp/build/export/service.py` | Consume approved evidence through `load_analysis`, `load_grounding`, `load_suite` and `load_export`. Use `exp/build/base/publication.py` for single-record publication and `exp/build/bundle.py` for private downstream transfer. |
    | Interactive trial and rubric scoring | `exp/runtime/simulation/driver.py` | Keep the exported verifier standalone and standard-library only. Use the same scalar reward mapping in the Python rubric. Separate unscored failures from numeric zero. |
    | Harbor comparisons and offline grading | `exp/eval/harbor.py`, `exp/eval/evidence.py`, `exp/eval/judge.py`, `exp/runtime/harbor/` | Validate exact snapshots and bound each attempt. Keep task execution isolated and preserve the original verdict when rejudging. |
    | Analysis model access | `exp/runtime/models/gateway.py`, `exp/runtime/models/gateway_local.py` | Resolve alias pins and prices before spend consent. Route every call through Experiential and account for each physical dispatch. |
    | Staged build planning and checkpoint handoffs | `exp/build/pipeline.py`, `exp/build/base/contracts.py`, `exp/build/base/checkpoints.py`, `exp/build/base/errors.py` | `plan_stages` previews the selected handlers. `execute_stages` checks every blocker before starting, then verifies each exact input and planned output identity. `StageCheckpoint` and `load_checkpoint` verify canonical inputs, distinct domain outputs, exact manifests and predecessor lineage. |
    | Deterministic build preparation | `exp/build/prepare/service.py`, `exp/build/prepare/contracts.py`, `exp/common/traces/ingest/preparation.py` | Explicit file-source inventory and canonical streaming ingestion; exact declared-record cleanup; sanitized immutable imports plus report/mapping artifacts; `load_prepared_corpus` verifies the canonical import behind the checkpoint. Content, policy and producer govern reuse, never paths. Do not implicitly select the latest checkpoint or change the project configuration. |
    | Recorded evidence credential redaction | `exp/common/core/artifacts.py` | `redact_recorded_json` reuses the secret-boundary owners for structured fields, embedded JSON, assignments and diagnostics; explicit tool-schema slots preserve parameter labels while redacting credential literals. Generic schema-looking data retains the ordinary boundary. |
    | OpenAI safety identifiers | `exp/runtime/models/providers/openai_payloads.py` | Forward the explicit caller or authority-supplied value to direct OpenAI inference endpoints. |
    | Gemini safety identifiers | `exp/runtime/models/providers/gemini_requests.py` | Attach the host-authorized label only to direct Gemini API and Vertex AI generation requests. |
    | Anthropic safety identifiers | `exp/runtime/gateway/rung_probe.py` (`_with_anthropic_identifier`) | Set the host-authorized `metadata.user_id` only on host-managed direct Anthropic Messages attempts. |
    | Inline PDF text in gateway requests | `exp/runtime/gateway/pdf_text.py`, `exp/runtime/gateway/pdf_text_worker.py` | Use `expand_inline_pdfs` before search and prompt sizing. It checks native route eligibility and delegates bounded local extraction to the isolated reader. |
    | Progress of a long-running command | `exp/cli/shared/progress.py` | `progress_display` for one phase, `progress_phases` for several; services report through `exp/common/progress.py` `report` |
    | Latency subprocess output lifetime | `exp/runtime/gateway/latency_measure.py` | `GatewayProcess`: keep one stdout reader; stop and wait for the process, join its reader, then close the pipe; startup failures use the same bounded owner |
    | Spend consent and cost warnings | `exp/cli/shared/consent.py` | `require_spend_consent` |
    | Paid model requests | `exp/runtime/models/spend_ceiling.py`, `exp/runtime/models/dispatch_ledger.py` | `OperationSpendCeiling` reserves physical attempts and accounts for unknown outcomes. `DispatchLedger` bounds attempts. |
    | Build reports | `exp/cli/build/execute.py` | Write report details atomically under the checkpoint identity and print the report path. |
    | Usage errors | `exp/cli/shared/options.py` | `usage_error` |
    | Interactive choices | `exp/cli/shared/picker.py` | `choose_one` |
    | Terminal styling | `exp/cli/shared/theme.py` | `EXP_THEME` |
    | Frozen gateway routing evidence | `exp/common/routing/evidence.py`, `exp/runtime/gateway/project_activation.py` | Validate the selected policy's input graph and digests before activation. |
    | Process-local reuse of verified immutable content | `exp/common/core/verified_cache.py` | `VerifiedCache` keyed only by a digest just recomputed from the bytes in hand; only successes are kept, so changed content is fully re-verified |
    | Saved-result identity | `exp/common/core/artifacts.py` | `stable_id` over content; never over paths or source files |
    | Local identifiers in paths | `exp/common/project/paths.py` | `validate_local_id` |
    | Atomic file writes | `exp/common/core/files.py` | `write_text_atomic` |
    | Launching exp-code | `exp/cli/code/launcher.py` | `launch`; the agent itself lives in `agent/` |
    | Local exp-code desktop | `agent/desktop/src/main/service.ts`, `agent/desktop/src/main/storage.ts`, `agent/desktop/src/main/host-browser-access.ts` | `DesktopService` owns runner lifecycle; `ConversationStore` owns local history and bounded file previews. `HostBrowserAccess` owns per-chat grants for tabs in the user's Chrome browser. The sandboxed renderer uses the narrow preload API. |
    | exp-code desktop skills | `agent/desktop/src/main/skills.ts` | `DesktopSkills` owns the built-in and user-authored skill catalog, chat and application scopes, and selection of native skills for each local run. |
    | exp-code desktop connectors | `agent/desktop/src/main/connectors.ts`, `agent/desktop/src/main/connector-tools.ts` | `DesktopConnectors` owns account-scoped provider grants, token refresh and connection lifetimes. `DesktopService` opens the selected MCP sessions and the runner calls their tools through the host. |
    | exp-code desktop tool approvals | `agent/desktop/src/main/tool-approvals.ts` | Local and connector calls go through `ToolApprovals.confirm`. The trusted desktop window decides whether to deny, allow once, or allow the tool for this chat and connection. |
    | exp-code desktop installers and release drafts | `agent/desktop/scripts/package.mjs`, `agent/desktop/scripts/release.mjs` | Stage only built public assets; package Apple Silicon macOS and Linux x64. The manual desktop-release workflow verifies a main-reachable version tag and creates a draft only. Publication requires explicit human approval. |
    | Reusable SQLite connections and lock contention | `exp/common/sqlite/connection.py`, `exp/common/project/database.py` | `persistent_connection` keeps one connection per thread, path and configuration, forgets inherited handles after fork and reopens a replaced file; project state goes through `project_connection`, which validates once per connection and schema change and retries only uncommitted lock refusals with bounded jittered backoff before `ProjectDatabaseBusyError` |
    | Cross-process locks, leases and the single-host assumption | `exp/common/core/locks.py`, `exp/common/core/host_scope.py` | `CoordinationLock` or `file_write_lock`, never a bare filelock lock; each checks `require_host_scope` (the directory's owning machine, network filesystems refused unless `EXP_SINGLE_WRITER=1`; the machine is `EXP_MACHINE_ID=<id>` when set, else the platform machine-id, else an EXP-generated id created once at the account home's `.local/state/exp/machine-id`, so a container whose project outlives it pins `EXP_MACHINE_ID=<id>`); a lease records `current_host` and is judged stale only on that machine (`require_same_host`) |
    | Model choice | `exp/common/models/catalog_roles.py` | Catalog roles, not new flags |
    | Providers admitted for physical-attempt evidence | `exp/runtime/models/providers/admitted_transport.py` | `require_admitted_transport` before credentials; `ADMITTED_TRANSPORT_PROVIDERS`, never a hand-typed provider set |
    | Provider HTTP transports | `exp/runtime/transport/contracts.py`, `exp/runtime/transport/factory.py`, `exp/runtime/transport/adapter.py`, `exp/runtime/transport/httpx_transport.py`, `exp/runtime/transport/scripted.py` | `JsonHttpTransport` and `AsyncJsonHttpTransport` return one `JsonHttpResponse` per attempt or raise `ProviderTransportError`. Use `as_sync_transport` and `as_async_transport` to select HTTPX defaults or inject a transport. `SyncJsonTransportAdapter` runs blocking requests off the event loop. |
    | Provider calls and retries | `exp/runtime/models/registry.py`, `exp/runtime/transport/requests.py`, `exp/runtime/transport/retry.py` | `RuntimeModelCatalog` binds each provider. Request helpers apply `RetryPolicy` with full-jitter backoff under its registered cap and respect Retry-After as a minimum. |
    | Host-wide provider concurrency and overload circuit breaking | `exp/runtime/models/providers/backpressure.py` | `HostProviderAdmission`, entered only by the admitted transport before its ledger claim; limits registered in `provider-admission.toml`; refusals are `ProviderAdmissionRefused`, recorded as not dispatched and resumed, never scored |
    | Provider idempotency keys | `exp/runtime/models/call_evidence.py`, `exp/runtime/transport/retry.py` | `intent_idempotency_key` binds safe retries on declared deduplicating wires. A lost completed keyed result is terminal unknown and never rotates identity. Other wires use `classify_unrepeatable_retry` to permit retries only with trusted proof of non-dispatch. |
    | Producer revision | `exp/common/release_revision.py` | `installed_release_revision` |
    | Host presentation of the serving rung on response headers | `exp/runtime/gateway/execution_snapshot.py` (`public_providers`), `exp/runtime/gateway/native_server.py` (`publish_deployment_header`), `exp/runtime/gateway/native/src/waterfall/wire.rs` (`header_provider`), `exp/runtime/gateway/native/src/server.rs` | A route's host labels change only `x-gateway-provider` (an unnamed rung of a labelled route sends none); routing, attempts, settlement and capture keep the real provider. `x-gateway-deployment` is removed by the outermost layer, after capture has read it. Never a second header-rewrite path |
    | Gateway execution bindings | `exp/runtime/gateway/native/src/execution_binding.rs`, `exp/runtime/gateway/native/src/bridge.rs` | Hosts explicitly supply callback targets and resource handles; bound bridges retain them through requests, callbacks and detached cleanup. Individual execution uses the direct process bridge. Hosted identity and allocation policy belong to the host |
    | Capture record facts for batched destinations | `exp/runtime/gateway/native/src/capture/facts.rs`, `exp/runtime/gateway/native/src/capture/python.rs` (`facts_output`), `exp/runtime/gateway/native_capture_facts.py` | Content-free facts and storage-plan byte spans measured during the record's one encoding; `CaptureRecordFacts.planned` splices out exactly what the collector clears on a denied retention; a destination never re-parses a record to identify or plan it, and spans never become a second record codec |
    | Gateway replay repair of replayed provider state | `exp/runtime/gateway/native/src/replay_repair.rs`, `exp/runtime/gateway/native/src/thought_signature_repair.rs` | `AttemptRepair` re-dials the same rung once with refused replayed state stripped: OpenAI encrypted content, or Gemini thought signatures replaced by `THOUGHT_SIGNATURE_BYPASS`; signature memory holds the refused history (ordered signatures) per caller AND per refusing rung: it only skips the refused dial, so every worker sends one crossed conversation identical bytes and the minting backend still receives signatures verbatim |
    | Gemini thought-signature lane affinity | `exp/runtime/gateway/native/src/thought_signature_issuers.rs`, `exp/runtime/gateway/signature_affinity.py` | `SignatureIssuers` remembers (per worker, in memory) which deployment minted each relayed signature; admission records `GatewayRequest.thought_signature_issuer` before route resolution and `signature_affinity.lead` puts that rung first; never a per-request store read |
    | Auto-mode safeguards lane order | `exp/runtime/gateway/safeguards_affinity.py` | `safeguards_affinity.order` moves Anthropic-direct rungs (where the Anthropic provider forwards safeguards) ahead of the rest per model stage for a request carrying safeguards, keeping every other rung as fallback (also before no-fallback preselection); `safeguards_affinity.lead` applies it, re-applies `provider.order`, and a final first dial that drops safeguards discloses `SAFEGUARDS_UNFORWARDED_DISCLOSURE` and logs; requests without safeguards keep the configured order |
    | Antigravity plan dispatch and Google account verdicts | `exp/runtime/models/providers/code_assist_envelope.py`, `exp/runtime/models/providers/antigravity_subscription.py`, `exp/runtime/gateway/native/src/google_account_verdicts.rs` | `wrap_code_assist_request` nests the finished Gemini body for an Antigravity rung, which `AntigravitySubscriptionClient` signs per dispatch; the data plane unwraps each streamed response; `google_account_verdict` files a spent plan quota as provider quota and a terms-of-service suspension as a marked credential failure with its appeal URL |
    | Reusing equal rungs' admission work | `exp/runtime/gateway/rung_probe.py` (`AdmissionMemo`, `wire_semantics`), `exp/runtime/gateway/native_admission_reply.py` (`shared_payload_route`), `exp/runtime/gateway/attempt_tokens.py` (`PromptTokenMemo`), `exp/runtime/gateway/native/src/admission_reply.rs` | One memo per admission: rungs equal once credential-only profile fields are cleared reuse preflight and the payload build (the request matched by identity, rungs that shape one request alike holding one shaped copy, successes only); a shared payload object is written once in the reply (`UPSTREAM_PAYLOAD_FROM`) and parsed once into one shared value; per-rung shaping after the build copies what it changes; the prompt is tokenized once per request (`PromptTokenMemo`); never a cache across requests |
    | Gateway active-request capacity | `exp/runtime/gateway/native/src/permit_queue.rs`, `exp/runtime/gateway/native/src/dispatch_capacity.rs` | `PermitQueue.acquire_scoped` grants global and supplied capacity together; shared `DispatchPermit` ownership retains both through terminal accounting |
    | Session recovery decisions and why a preferred route was declined | `exp/runtime/gateway/recovery.py` (`SessionRecoveryRegistry.choose`, `RecoverySkip`, `RecoverySkipObserver`), `exp/runtime/gateway/native_stage_admission.py` | One ordered check list returns either a recovery or the first failed check's closed reason; skips are logged per lane and reason at most once a minute and handed to an observing host, never changing the decision; a new check adds its reason to `RecoverySkipReason` |
    | Gateway accounting recovery rotation | `exp/runtime/gateway/native_accounting_recovery.py` | `RecoveryRotation` rotates stable work identities within one control plane; admission never runs recovery I/O |
    | Host response extensions on finished completions | `exp/runtime/gateway/response_extensions.py` (`GatewayResponseExtensions`), `exp/runtime/gateway/native_components.py` (`ResponseExtensionSource`), `exp/runtime/gateway/native_settlement_quote.py` (`settlement_reply`), `exp/runtime/gateway/native/src/response_extensions.rs` | A host's ledger hands additive usage, body and buffered-header members through the finalizing price or settle reply and the data plane stamps them natively before the terminal bytes and keyed retention; never replaces an emitted key; only the data plane's own price or settle takes them (the recovery sweep never does). Never a second response-rewrite pass |
    | Model default instructions | `exp/runtime/gateway/system_prompts.py` | `with_system_prompt_default` resolves an authenticated organization and granted alias before admission or token counting; explicit caller system or developer instructions override the default |
    | Tag-rules routing | `exp/runtime/gateway/tag_router.py` | `TagRulesRouterPolicy` and `tag_rules_policy_id` for the policy, `TagRulesSelector` for selection; `routing.project_selector` binds an activation to its selector |
    | JSON-object requests on Chat rungs that refuse that spelling | `exp/runtime/gateway/json_object.py` | `json_object_format` turns a lane's explicit supports_json_object false into `permissive_json_object_schema` or the instruction alone; payload builders read the wire profile's json_object_format, never a provider rule |
    | Candidate capability fit | `exp/common/models/capability_fit.py` | `capabilities_support`, shared by learned and tag-rules routing |
    | Fleet-wide lane admission | `exp/runtime/gateway/fleet_lanes.py` | `FleetLaneGate` (host-injected through `NativeControlPlane(fleet_lane_gate=)`) decides `GatewayRungDispatchPolicy.fleet` after the worker's own rung admission; `FleetLeases` releases each lease once |
    | Public-only destinations for the gateway's own Python HTTP calls | `exp/runtime/gateway/public_egress.py`, `exp/runtime/gateway/native_server.py` | one process-wide flag that only turns ON: `serve_native_gateway(public_upstreams_only=True)` and a hosted embedder (before constructing a control plane) call `require_public_upstreams`, never undone because pollers and overlapping serves outlive a serve; `provider_client` reads it per call and, when on, returns `public_only_client` (the native ranges at connect time, whole-resolution refusal, connect to the vetted address, original hostname for TLS); a new Python provider client uses `provider_client` rather than a second check or flag |

    Keep this table current. A change that introduces an owner for a new concern adds its row in
    the same commit.

## One package

This repo publishes **one flagship distribution**: `experiential`, whose importable python code
is all of `exp/` and nothing else, plus exactly one companion distribution: `exp-gateway-native`,
the compiled gateway data-plane extension built from the crate at `exp/runtime/gateway/native/`.
Rules of the road:

- **One package, no workspace**: a dependency is either a normal PyPI requirement in
  `[project.dependencies]` or it is code under `exp/`. `pyproject.toml` declares no uv workspace,
  and a member directory would need a new top-level directory that rule 5 forbids.
- **The native-extension carve-out**: `exp-gateway-native` is the single permitted
  `[tool.uv.sources]` path source, so a repo checkout rebuilds the extension from source on
  `.rs` changes while released installs resolve it as a normal PyPI requirement (the release
  workflow publishes prebuilt abi3 wheels). The crate ships no importable python beyond the
  compiled `exp_gateway_native` module; python code still belongs under `exp/`. No further path
  sources or distributions may be added.
- **Exact pins only**: every requirement in `[project.dependencies]` and the extras is an `==`
  pin, except `openai`, which callers' own code imports and which stays the certified
  `>=3.0,<4` range. A
  version moves only by a reviewed edit, and `[tool.uv] exclude-newer` keeps every resolved
  release at least 7 days old. Only packages this project publishes are exempt; an urgent
  security fix gets a dated `exclude-newer-package` cutoff with a removal date, never `false`.
- **Keep dependency ownership explicit**: published shared building blocks are normal PyPI
  requirements. Provider-neutral catalog metadata and immutable snapshots live under
  `exp/common/models/`; explicit runtime clients use the shared HTTP transport. A release resolves
  entirely from published requirements plus `exp/`.
- **Publishing**: `.github/workflows/python-package.yml` builds the flagship
  `experiential` distribution and the `exp-gateway-native` abi3 wheel matrix. PRs and main
  pushes build and smoke-test without publishing. Publication requires a protected release
  tag (`v<version>`) reachable from main, or an explicit latest-release replay on protected
  main, and uses PyPI trusted publishing from the `pypi` environment. Only the isolated
  publish jobs have `id-token: write`. Publish the native distribution before the flagship.
  `docs/gitlab-ci.md` documents GitHub operation and the retained GitLab configuration.
- The **exp-code npm release** uses `exp-code-v<version>` tags. The
  `.github/workflows/agent-release.yml` workflow attaches the headless runner, digest and
  protocol to the release. When npm publishing is configured, it publishes
  `@experiential-labs/exp-code` and its `exp-code` alias at the same version.
  The scoped package's dependencies, Pi included, are exact pins with a committed
  npm lockfile. `exp/cli/code/launcher.py` pins the release `exp code` runs, and
  `launcher_test.py` keeps that pin equal to `agent/package.json`, so a release bumps both in one
  change. `.github/workflows/agent.yml` installs, typechecks, tests, and bundles it.
  Its private `agent/desktop/` application has exact pins and its own npm lockfile. Desktop
  builds include the public runner and copied presentation components; no hosted application
  package is required. PR CI tests unsigned macOS and Linux installers without signing secrets.
  The separate manual desktop-release workflow builds a main-reachable desktop version tag,
  requires signed and notarized macOS artifacts, and creates a draft GitHub release only.
  Publishing that draft requires explicit human approval.

## Docs

The repo is the single source of truth for project docs: finished, production-ready reports in
`docs/` (rule 5). Keep working docs, plans and drafts outside the checkout or under the ignored
`.agents/` scratchpad. Promote durable project decisions and evidence to `docs/`. Check
references and preserve unique material before removing obsolete documentation.
