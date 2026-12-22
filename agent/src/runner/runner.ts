/**
 * The headless runner: executes one run of a session independent of any web request.
 *
 * It reads the RunSpec, drives an exp-code agent session built on Pi's SDK, appends RunEvents to
 * events.jsonl (and optionally pushes them over HTTP), applies steering and stop commands from
 * inbox.jsonl, keeps status.json's heartbeat fresh, and reports its end. Pi's session file is the
 * transcript, so compaction and continuity carry across runs. Everything is file based, so a
 * control plane that restarts, a closed browser, or a reconnect elsewhere changes nothing about
 * the run, and a runner that crashes continues the same run when started again.
 */

import { readFileSync, renameSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import type { AssistantMessage } from "@earendil-works/pi-ai";
import { normalizeContext } from "@earendil-works/pi-ai/utils/transcript";
import {
  type AgentSession,
  type AgentSessionEvent,
  createAgentSession,
  createBashToolDefinition,
  createEditToolDefinition,
  createLocalBashOperations,
  createReadToolDefinition,
  createWriteToolDefinition,
  DefaultResourceLoader,
  type ExtensionFactory,
  loadSkills,
  ModelRuntime,
  SessionManager,
  SettingsManager,
  type ToolDefinition
} from "@earendil-works/pi-coding-agent";
import type { AskUserDetails } from "../extension/ask-user.js";
import { createExpCodeExtension, createIdentityExtension } from "../extension/index.js";
import { addConversationSection } from "../extension/prompt.js";
import { resolveSkillsDir } from "../extension/skills.js";
import { untrustedText } from "./untrusted-text.js";
import { fenceAttachmentRead, inlineAttachments } from "./attachment-fence.js";
import { listingTools } from "./listing-tools.js";
import { withSkillInput } from "./skill-input.js";
import { linkSafeWriteTool } from "./link-safe-write.js";
import { confinedSpawnHook, confinementAvailable, confinementProfile, refusedShell } from "./confine.js";
import { normalizeTodos } from "../extension/todo.js";
import { createWebFetchTool } from "../extension/web-fetch.js";
import { createWebSearchTool } from "../extension/web-search.js";
import { GATEWAY_PROVIDER_ID, type GatewayConfig, trimBaseUrl } from "../gateway/config.js";
import { platformOrigin, tracesSkillDir } from "../platform/index.js";
import { DEFAULT_MAX_TOKENS, fetchGatewayModels, type ListedModel } from "../gateway/models.js";
import { gatewayProviderConfig, gatewayProviderModels, messageBilling } from "../gateway/provider.js";
import { conversationTraceHeaders } from "../gateway/trace.js";
import { INTERRUPTED_LIMIT_MESSAGE, modelErrorEvent, RESTART_LIMIT_MESSAGE, RUN_LIMIT_MESSAGE } from "./errors.js";
import { currentRun, EventLog, readEventLog } from "./event-log.js";
import { listWorkFiles } from "./files.js";
import { createHostBrowserTool } from "./host-browser.js";
import { readInbox } from "./inbox.js";
import { type RunEndStatus, type RunSpec, type RunStatus, SESSION_FILE, type SubagentSpend, type ToolMedia, type ToolProgress } from "./protocol.js";
import { EventPusher } from "./push.js";
import { repairDanglingToolCalls, RESUME_NOTE } from "./recovery.js";
import { type SandboxAccount, sandboxBashOperations, sandboxEditOperations, sandboxMediaFileOperations, sandboxReadOperations, sandboxWriteOperations } from "./sandbox.js";
import { freshState, loadState, saveState } from "./state.js";
import { checkedToolPolicy, permitsTool, toolCallLimitMessage, type ToolPolicy } from "./tool-policy.js";
import { expCodeUserAgent } from "../user-agent.js";

const HEARTBEAT_MS = 5_000;
const INBOX_POLL_MS = 400;
const TOOL_OUTPUT_EVENT_CHARS = 6_000;
const TOOL_UPDATE_MIN_MS = 250;
/** Runner starts on one run after the first before the run is ended. */
export const RESTART_LIMIT = 5;
/** Model calls a crash may interrupt before the run is ended. */
export const INTERRUPTED_MODEL_CALL_LIMIT = 3;

/** What the next run sees after the user stopped this one. */
export const STOPPED_NOTE = "(I stopped the previous request before it finished. Do not continue it unless I ask again.)";

type RunLimits = Pick<RunSpec, "maxTurns" | "deadline">;
/** Common run inputs. A sandbox host also supplies the turn limit and deadline. */
export type RunInput = Omit<RunSpec, keyof RunLimits>;

export interface RunnerOptions {
  /** The session directory (protocol SESSION_DIR). */
  sessionDir: string;
  /** The agent's working directory (protocol WORK_DIR). */
  workDir: string;
  runId: string;
  /** The run's gateway key. */
  apiKey: string;
  /** Bearer for the completion callback and the event push. */
  callbackToken?: string;
  /** Run the model's commands and file operations as this account (when the runner is root). */
  account?: SandboxAccount;
  /** A desktop run follows its host's lifetime and can be stopped by the user. */
  localDesktop?: boolean;
  /**
   * Where the bundled skills are written. It must be readable by the account the model's tools run
   * as (the private session directory is not); defaults to the session's agent directory.
   */
  skillsRoot?: string;
  /** Explicit skill files chosen by the local host, in priority order. */
  skillPaths?: string[];
  /** Bundled skills the host leaves out of this run by name (a host's own copy, from `skillPaths`, still loads). */
  withoutSkills?: string[];
  /**
   * Give the model the read-only Experiential platform tools (the organization's request log,
   * usage, models and evals) for the run's key. Off by default: a run reads untrusted pages and
   * files, and with these tools a prompt injection there could read the organization's stored
   * prompts and leak them through another tool. Enable only for a sandbox whose key and network
   * make that acceptable.
   */
  platformTools?: boolean;
  hostTools?: ToolDefinition[];
  /** Desktop host permission check. Connector tools enforce their own approval at dispatch. */
  confirmLocalTool?: (name: string, args: Record<string, unknown>, signal?: AbortSignal) => Promise<void>;
  /** Advertise the approval-gated browser tool when launched by its desktop host. */
  hostBrowser?: boolean;
  /**
   * A file the shell tool appends each command's process group to (a line `<pgid> <unix seconds>`),
   * so the desktop host can list and stop the servers a chat started (local apps).
   */
  processLog?: string;
  /** Run the agent's shell commands under macOS sandbox-exec, writing only inside the working folder (confine.ts). */
  confineShell?: { sandboxExec: string };
  /** fetch for the callback, push, web search and the platform tools (model calls use Pi's own HTTP client). */
  fetch?: typeof globalThis.fetch;
  /** Clock, for tests. */
  now?: () => number;
}

/**
 * Whether the run's model reasons, from the gateway's listing (`supports_reasoning`), cached
 * under the session's agent directory. When the listing cannot be read, a chosen reasoning effort
 * stands in for it; otherwise the model is treated as not reasoning, so no reasoning parameter is
 * sent to a route that might refuse one.
 */
async function modelReasons(spec: RunInput, gateway: GatewayConfig, fetch: typeof globalThis.fetch | undefined, cacheDir: string): Promise<boolean> {
  try {
    const listed = await fetchGatewayModels(gateway, { fetch, cacheDir });
    const model = listed.find((entry) => entry.id === spec.model);
    if (model?.reasoning !== undefined) return model.reasoning;
  } catch {
    // Fall through to the spec.
  }
  return spec.reasoningEffort !== null && spec.reasoningEffort !== "none";
}

function tail(text: string, limit: number): string {
  return text.length <= limit ? text : `...${text.slice(text.length - limit)}`;
}

function toolOutputText(result: unknown): string {
  const content = (result as { content?: { type: string; text?: string }[] } | undefined)?.content ?? [];
  // Screens show what the tool returned; only the model sees the untrusted-data fence around it.
  return content.map((part) => (part.type === "text" ? untrustedText(part.text ?? "") : `[${part.type}]`)).join("\n");
}

/** A media job's progress from a tool's partial result (`details.progress`), when it reports one. */
export function toolProgress(result: unknown): ToolProgress | undefined {
  const progress = (result as { details?: { progress?: Partial<ToolProgress> } } | undefined)?.details?.progress;
  if (progress === undefined || (progress.status !== "queued" && progress.status !== "in_progress")) return undefined;
  const percent = typeof progress.percent === "number" && Number.isFinite(progress.percent) ? Math.min(100, Math.max(0, Math.round(progress.percent))) : 0;
  return { status: progress.status, percent };
}

const MEDIA_KINDS = new Set(["image", "audio", "video", "transcript"]);

/** The `media` field of a media tool's `tool_end`: the files it produced (never on a failure). */
/** Each delegated task's cost from a subagent call's results, for the host to charge to the agent that did it. */
export function subagentSpend(results: unknown): SubagentSpend[] {
  if (!Array.isArray(results)) return [];
  return results.flatMap((result): SubagentSpend[] => {
    const entry = result as { agent?: unknown; model?: unknown; usage?: { costUsd?: unknown } } | null;
    const cost = entry?.usage?.costUsd;
    if (!entry || typeof entry.model !== "string" || typeof cost !== "number" || !Number.isFinite(cost) || cost <= 0) return [];
    return [{ ...(typeof entry.agent === "string" && entry.agent ? { agent: entry.agent } : {}), model: entry.model, costUsd: cost }];
  });
}

export function mediaOf(result: unknown, isError: boolean): { media?: ToolMedia[] } {
  if (isError) return {};
  const media = (result as { details?: { media?: unknown } } | undefined)?.details?.media;
  if (!Array.isArray(media)) return {};
  const valid = media.filter(
    (item): item is ToolMedia =>
      typeof item === "object" &&
      item !== null &&
      MEDIA_KINDS.has((item as ToolMedia).kind) &&
      typeof (item as ToolMedia).path === "string" &&
      typeof (item as ToolMedia).mimeType === "string" &&
      typeof (item as ToolMedia).bytes === "number" &&
      typeof (item as ToolMedia).model === "string"
  );
  return valid.length === 0 ? {} : { media: valid };
}

function writeAtomic(path: string, value: unknown): void {
  writeFileSync(`${path}.tmp`, JSON.stringify(value));
  renameSync(`${path}.tmp`, path);
}

/**
 * A shell line run before each command: records the command's process group (the shell is a group
 * leader) in the desktop host's registry. Quiet, and harmless when the file cannot be written.
 */
export function processLogPrefix(path: string): string {
  return `printf '%s %s\n' "$$" "$(date +%s)" >> '${path.replaceAll("'", "'\\''")}' 2>/dev/null || true`;
}

/** The desktop's local bash tool: the process log prefix, and confinement when it is on. */
export function localBashTool(options: Pick<RunnerOptions, "workDir" | "processLog" | "confineShell">): ToolDefinition {
  const prefix = options.processLog ? { commandPrefix: processLogPrefix(options.processLog) } : {};
  const confine = options.confineShell;
  if (!confine) return createBashToolDefinition(options.workDir, prefix) as ToolDefinition;
  if (!confinementAvailable(confine.sandboxExec)) return createBashToolDefinition(options.workDir, { ...prefix, operations: refusedShell }) as ToolDefinition;
  const profile = confinementProfile({ workDir: options.workDir, writableFiles: options.processLog ? [options.processLog] : [] });
  return createBashToolDefinition(options.workDir, { ...prefix, spawnHook: confinedSpawnHook(profile, confine.sandboxExec) }) as ToolDefinition;
}

/** The runner's own tool set: built-ins on sandbox operations plus the exp-code tools. */
function runnerTools(spec: RunInput, options: RunnerOptions, gateway: GatewayConfig): Map<string, ToolDefinition> {
  const account = options.account;
  const shell = account ? sandboxBashOperations(account) : createLocalBashOperations();
  const tools: ToolDefinition[] = [
    createReadToolDefinition(options.workDir, account ? { operations: sandboxReadOperations(account, options.sessionDir) } : {}) as ToolDefinition,
    createWebFetchTool({ shell: account ? shell : undefined, cwd: options.workDir }) as ToolDefinition,
    createWebSearchTool({ gateway, model: spec.model, fetch: options.fetch }) as ToolDefinition
  ];
  if (account) {
    tools.push(
      createBashToolDefinition(options.workDir, { operations: shell }) as ToolDefinition,
      createWriteToolDefinition(options.workDir, { operations: sandboxWriteOperations(account) }) as ToolDefinition,
      createEditToolDefinition(options.workDir, { operations: sandboxEditOperations(account) }) as ToolDefinition
    );
  }
  return new Map([...tools, ...(options.hostTools ?? [])].map((tool) => [tool.name, tool]));
}

/** Run one RunSpec to its end. Resolves with the end status; never throws for agent failures. */
export async function runOnce(options: RunnerOptions): Promise<RunEndStatus> {
  const now = options.now ?? Date.now;
  const runDir = join(options.sessionDir, "runs", options.runId);
  const spec = JSON.parse(readFileSync(join(runDir, "run.json"), "utf8")) as RunInput & Partial<RunLimits>;
  const maxTurns = options.localDesktop ? undefined : spec.maxTurns;
  const deadlineAt = options.localDesktop ? undefined : spec.deadline;
  const eventsPath = join(runDir, "events.jsonl");
  const statePath = join(runDir, "runner.json");
  const statusPath = join(runDir, "status.json");
  const existing = readEventLog(eventsPath);
  const previous = currentRun(existing);
  const restarting = previous.started && !previous.ended;
  const stored = loadState(statePath, spec.runId);
  // A new run of the same id starts fresh but never re-applies inbox commands already read.
  const state = restarting
    ? stored
    : { ...freshState(spec.runId), inboxOffset: stored.inboxOffset, appliedRequestIds: stored.appliedRequestIds };
  if (restarting) state.restarts += 1;
  saveState(statePath, state);

  const log = new EventLog(eventsPath, now, existing);
  const pusher =
    spec.eventsUrl && options.callbackToken
      ? new EventPusher({ url: spec.eventsUrl, token: options.callbackToken, runId: spec.runId, fetch: options.fetch })
      : null;
  if (pusher !== null) {
    log.onWritten((event) => pusher.enqueue(event));
    // Events of this run written before a crash may not have been pushed; resending is safe.
    if (restarting) for (const event of previous.events) pusher.enqueue(event);
  }
  const emit = log.emit.bind(log);

  const startedAt = now();
  const status: RunStatus = { runId: spec.runId, state: "running", heartbeatAt: startedAt, startedAt, endedAt: null, turns: 0, costUsd: 0, lastSeq: log.seq };
  if (restarting) {
    for (const event of previous.events) if (event.type === "turn") ((status.turns += 1), (status.costUsd += event.costUsd ?? 0));
    status.costUsd += state.subagentCostUsd;
  }
  const writeStatus = () => {
    status.heartbeatAt = now();
    status.lastSeq = log.seq;
    writeAtomic(statusPath, status);
  };
  const finish = async (endStatus: RunEndStatus): Promise<RunEndStatus> => {
    emit({ type: "run_end", status: endStatus, turns: status.turns, costUsd: status.costUsd, durationMs: now() - startedAt });
    log.flushText();
    status.state = endStatus;
    status.endedAt = now();
    writeStatus();
    if (pusher !== null) {
      await pusher.flush();
      pusher.close();
    }
    await reportEnd(spec, options, endStatus);
    return endStatus;
  };

  writeStatus();
  if (!restarting) {
    emit({ type: "run_start", runId: spec.runId, model: spec.model, prompt: spec.prompt, attachments: spec.attachments, restored: spec.restored });
  }
  if (!options.localDesktop && (!Number.isFinite(maxTurns) || !Number.isFinite(deadlineAt))) {
    emit({ type: "error", message: "The run requires a finite turn limit and deadline.", code: "invalid_run_spec" });
    return finish("error");
  }
  if (state.restarts > RESTART_LIMIT) {
    emit({ type: "error", message: RESTART_LIMIT_MESSAGE, code: "restart_limit" });
    return finish("error");
  }
  if (restarting && state.modelInFlight) {
    state.interruptedModelCalls += 1;
    state.modelInFlight = false;
    saveState(statePath, state);
    if (state.interruptedModelCalls > INTERRUPTED_MODEL_CALL_LIMIT) {
      emit({ type: "error", message: INTERRUPTED_LIMIT_MESSAGE, code: "interrupted" });
      return finish("error");
    }
  }

  let policy: ToolPolicy | undefined;
  try {
    policy = spec.toolPolicy ? checkedToolPolicy(spec.toolPolicy) : undefined;
  } catch (error) {
    emit({ type: "error", message: (error as Error).message, code: "invalid_run_spec" });
    return finish("error");
  }

  // Every call this run makes (each model turn, and web search's own call) names its conversation and run.
  const gateway: GatewayConfig = {
    kind: "hosted",
    baseUrl: trimBaseUrl(spec.gatewayBaseUrl),
    apiKey: options.apiKey,
    headers: conversationTraceHeaders({ conversationId: spec.sessionId, turnId: spec.runId })
  };
  const tools = runnerTools(spec, options, gateway);
  const remoteTools = new Set(options.hostTools?.map(tool => tool.name));
  // A policy's read-only scopes judge host tools by the flag their host gave them.
  const hostReadOnly = new Map(options.hostTools?.map((tool) => [tool.name, tool.annotations?.readOnlyHint === true]));
  const policyTool = (name: string) => ({ name, readOnly: hostReadOnly.get(name) });
  let toolCalls = 0;
  let toolLimitReached = false;
  let stopForToolLimit: (() => void) | undefined;
  const beforeTool = options.confirmLocalTool;
  const checkLocalTool = beforeTool && (async (name: string, args: Record<string, unknown>, signal?: AbortSignal) => {
    if (!remoteTools.has(name)) await beforeTool(name, args, signal);
  });
  const sessionManager = SessionManager.open(join(options.sessionDir, SESSION_FILE), options.sessionDir, options.workDir);
  // A restarted run whose agent had already finished its answer has nothing left to ask for.
  let answered = false;
  if (restarting) {
    await repairDanglingToolCalls({ sessionManager, state, tools, replayLimit: RESTART_LIMIT, now, beforeReplay: checkLocalTool });
    state.toolsInFlight = [];
    saveState(statePath, state);
    const last = sessionManager.buildSessionContext().messages.at(-1);
    answered = state.promptDelivered && last?.role === "assistant" && last.stopReason === "stop";
  }

  const agentDir = join(options.sessionDir, "agent");
  // Backup models: each retry of a failed model request moves to the next one, and the run stays on it.
  const fallbacks = (spec.fallbackModels ?? []).filter((model) => typeof model === "string" && model !== spec.model);
  let servingModel = spec.model;
  const reasons = await modelReasons(spec, gateway, options.fetch, agentDir);
  const runnerModels: ListedModel[] = [{ id: spec.model, vision: spec.vision, reasoning: reasons, maxTokens: DEFAULT_MAX_TOKENS }];
  const settingsManager = SettingsManager.inMemory(
    { compaction: { enabled: true } },
    { projectTrusted: false }
  );
  // The run's tools, which its subagents get too: the desktop host's approval check, its
  // connectors, and the sandbox account's file and shell tools in place of Pi's own.
  const runnerToolsExtension: ExtensionFactory = (pi) => {
    // First, so a tool the policy removed or a call past the limit never reaches an approval.
    if (policy) {
      const limit = policy.maxToolCalls;
      pi.on("tool_call", (event) => {
        if (!permitsTool(policy, policyTool(event.toolName))) return { block: true, reason: `The tool ${event.toolName} is turned off for this conversation.` };
        if (limit === undefined) return undefined;
        toolCalls += 1;
        if (toolCalls <= limit) return undefined;
        toolLimitReached = true;
        stopForToolLimit?.();
        return { block: true, reason: toolCallLimitMessage(limit) };
      });
    }
    if (checkLocalTool) pi.on("tool_call", (event, ctx) => checkLocalTool(event.toolName, event.input, ctx.signal));
    // An attached file's text reaches the model fenced as untrusted data.
    pi.on("tool_result", (event) => fenceAttachmentRead(event, options.workDir));
    for (const tool of options.hostTools ?? []) pi.registerTool(tool);
    if (options.hostBrowser) pi.registerTool(createHostBrowserTool());
    // Pi's own file tools run with the runner's privileges; replace every one with the account's.
    if (options.account) for (const name of ["read", "bash", "write", "edit"]) pi.registerTool(tools.get(name)!);
    else if (options.processLog || options.confineShell) pi.registerTool(localBashTool(options));
    // A local run also lists and searches its folder without a shell, and its write refuses broken links (a sandbox account keeps its own file tools only).
    if (!options.account) {
      for (const tool of listingTools(options.workDir)) pi.registerTool(tool);
      pi.registerTool(linkSafeWriteTool(options.workDir));
    }
  };
  const runnerExtension: ExtensionFactory = async (pi) => {
    await runnerToolsExtension(pi);
    // The run's own reasoning parameters: the chosen effort, and for a reasoning model the request
    // to stream its reasoning text (Chat Completions returns it as `reasoning`/`reasoning_content`
    // only when asked, except on routes that always send it), which the log records as thinking.
    const extra: Record<string, unknown> = {};
    if (spec.reasoningEffort !== null) extra.reasoning_effort = spec.reasoningEffort;
    if (reasons) extra.include_reasoning = true;
    // After a retried failure the run asks its next backup model (see `auto_retry_start`).
    if (Object.keys(extra).length > 0 || fallbacks.length > 0) pi.on("before_provider_request", (event) => {
      const payload = { ...(event.payload as Record<string, unknown>), ...extra };
      if (servingModel !== spec.model && payload.model === spec.model) payload.model = servingModel;
      return payload;
    });
    // The conversation's standing instructions: a system prompt section on every run, never a
    // user or assistant message, so they hold across turns and compaction.
    if (spec.instructions) pi.on("before_agent_start", (event) => addConversationSection(event.systemPromptOptions, spec.instructions));
    // The person's rules go with the addendum, which the prompt places ahead of the skill list.
    const rules = spec.rules?.trim();
    if (rules) pi.on("before_agent_start", (event) => { const options = event.systemPromptOptions; options.appendSystemPrompt = [options.appendSystemPrompt, rules].filter(Boolean).join("\n\n"); });
  };
  const hostSkills = options.skillPaths?.length
    ? loadSkills({ cwd: options.workDir, agentDir, skillPaths: options.skillPaths, includeDefaults: false })
    : undefined;
  const hostNames = new Set(hostSkills?.skills.map((skill) => skill.name));
  const left = new Set(options.withoutSkills ?? []);
  const resourceLoader = new DefaultResourceLoader({
    cwd: options.workDir,
    agentDir,
    settingsManager,
    // The working directory is writable by the model; never load code or templates from it.
    noExtensions: true,
    noPromptTemplates: true,
    noThemes: true,
    // An explicit host selection wins collisions while normal discovery stays available.
    skillsOverride: hostSkills || left.size ? (discovered) => ({
      skills: [...hostSkills?.skills ?? [], ...discovered.skills.filter((skill) => !hostNames.has(skill.name) && !left.has(skill.name))],
      diagnostics: [...hostSkills?.diagnostics ?? [], ...discovered.diagnostics],
    }) : undefined,
    additionalSkillPaths: [
      resolveSkillsDir(options.skillsRoot ?? agentDir),
      // The traces skill describes the platform tools, so it ships only with them.
      ...(options.platformTools === true && platformOrigin(gateway) !== undefined ? [tracesSkillDir(options.skillsRoot ?? agentDir)] : [])
    ],
    extensionFactories: [
      {
        name: "exp-code",
        factory: createExpCodeExtension({
          gateway,
          shell: options.account ? sandboxBashOperations(options.account) : undefined,
          searchModel: spec.model,
          skillsRoot: options.skillsRoot ?? agentDir,
          platformTools: options.platformTools === true,
          mediaFiles: options.account ? sandboxMediaFileOperations(options.account) : undefined,
          mediaCwd: options.workDir,
          mediaDefaults: spec.media ?? undefined,
          // Subagents run in this process with the run's key and tools. Agent definition files are not
          // read (the working directory is the model's to write, and the runner has no user home);
          // the host's own agents arrive in the run spec.
          subagents: { host: { cwd: options.workDir, agentDir, childExtensions: [runnerToolsExtension], maxTurns }, cacheDir: agentDir, projectAgents: false, hostAgents: spec.agents ?? undefined },
          provider: {
            fetch: options.fetch,
            wire: "openai-completions",
            models: runnerModels
          }
        })
      },
      { name: "exp-code-runner", factory: runnerExtension },
      // Last, so its preamble swap sees every other prompt edit.
      { name: "exp-code-identity", factory: createIdentityExtension() }
    ]
  });
  await resourceLoader.reload();

  // The model is resolved here, never by Pi's fallback, so a run can only call its gateway.
  const providerModels = gatewayProviderModels(runnerModels, gateway, "openai-completions");
  const modelRuntime = await ModelRuntime.create({ authPath: join(agentDir, "auth.json"), modelsPath: join(agentDir, "models.json") });
  modelRuntime.registerProvider(GATEWAY_PROVIDER_ID, gatewayProviderConfig(gateway, providerModels));
  const model = modelRuntime.getModel(GATEWAY_PROVIDER_ID, spec.model);
  let session: AgentSession;
  try {
    if (model === undefined) throw new Error(`model ${spec.model} is not registered`);
    ({ session } = await createAgentSession({
      cwd: options.workDir,
      agentDir,
      modelRuntime,
      model,
      sessionManager,
      settingsManager,
      resourceLoader,
      thinkingLevel: "off",
      // Pi's default selection holds only read, bash, edit and write: name the listing tools too, so a new and a resumed session offer the same list.
      ...(options.account ? {} : { tools: listingTools(options.workDir).map((tool) => `+${tool.name}`) }),
      excludeTools: [...(spec.webSearch ? [] : ["web_search"]), ...(policy?.deny ?? [])]
    }));
    // A resumed transcript can remember a tool disappearing during a connector outage.
    // Restore tools the desktop host made available again for this turn.
    if (remoteTools.size) {
      const active = session.getActiveToolNames();
      if ([...remoteTools].some(name => !active.includes(name))) session.setActiveToolsByName([...active, ...remoteTools]);
    }
    // The policy's allow list and scopes, in the order the tools were declared, so the list stays stable.
    if (policy) {
      const active = session.getActiveToolNames();
      const kept = active.filter((name) => permitsTool(policy, policyTool(name)));
      if (kept.length !== active.length) session.setActiveToolsByName(kept);
    }
  } catch (error) {
    emit({ type: "error", message: `The agent could not start: ${(error as Error).message}` });
    return finish("error");
  }

  // A warm run only refreshes the prompt cache: it replays the transcript with a one-token cap and
  // records nothing in the conversation.
  if (spec.warm === true) {
    try {
      const agent = session.agent;
      const messages = await agent.convertToLlm(agent.state.messages);
      const context = normalizeContext({ ...(messages.some((message) => (message.role as string) === "system") ? {} : { systemPrompt: agent.state.systemPrompt }), messages, tools: agent.state.tools });
      const stream = await agent.streamFunction(agent.state.model, context, { maxTokens: 1, sessionId: agent.sessionId });
      const message = await stream.result();
      const cost = message.usage.cost.totalFromProvider ? message.usage.cost.total : null;
      status.costUsd += cost ?? 0;
      emit({ type: "turn", model: message.responseModel ?? spec.model, inputTokens: message.usage.input + message.usage.cacheRead, cachedInputTokens: message.usage.cacheRead,
        outputTokens: message.usage.output, costUsd: cost, durationMs: message.durationMs ?? 0, stopReason: message.stopReason });
      if (message.stopReason === "error") { emit({ type: "error", ...modelErrorEvent(message.errorMessage) }); return finish("error"); }
      return finish("complete");
    } catch (error) {
      emit({ type: "error", message: `The cache could not be refreshed: ${(error as Error).message}` });
      return finish("error");
    }
  }
  // What the model was offered, for a host's tool budget readout.
  emit({
    type: "tools",
    tools: session.getActiveToolNames().map((name) => {
      const definition = session.getToolDefinition(name);
      const chars = JSON.stringify({ name, description: definition?.description ?? "", parameters: definition?.parameters ?? {} }).length;
      return { name, chars, ...(remoteTools.has(name) ? { host: true } : {}) };
    })
  });

  let endStatus = "complete" as RunEndStatus;
  let pendingError: { message: string; code?: string } | undefined;
  let questionAsked = false;
  let running = false;
  // Messages read after the agent stopped working. Each is acknowledged (its user_message event)
  // only when it is sent to the model, so one the run ends without sending is queued by the host.
  const lateMessages: Array<{ text: string; requestId?: string }> = [];
  /** Steers handed to the session and not yet settled: the run reads none of their outcomes late. */
  const steering: Promise<void>[] = [];
  const settleSteering = async () => { while (steering.length > 0) await Promise.all(steering.splice(0, steering.length)); };
  const lastToolUpdate = new Map<string, number>();
  let turnStartedAt = now();
  let filesUpdate: Promise<void> = Promise.resolve();
  const refreshFiles = () => {
    filesUpdate = filesUpdate.then(async () => emit({ type: "files", files: await listWorkFiles(options.workDir) }));
  };
  const stop = (reason: RunEndStatus) => {
    if (endStatus === "complete") endStatus = reason;
    void session.abort();
  };
  stopForToolLimit = () => stop("limit");

  const onEvent = (event: AgentSessionEvent) => {
    switch (event.type) {
      case "message_update": {
        const update = event.assistantMessageEvent;
        if (update.type === "text_delta") emit({ type: "text", delta: update.delta });
        else if (update.type === "thinking_delta") emit({ type: "thinking", delta: update.delta });
        break;
      }
      case "message_start": {
        if (event.message.role === "assistant") {
          turnStartedAt = now();
          state.modelInFlight = true;
          saveState(statePath, state);
        }
        break;
      }
      case "tool_execution_start": {
        const args = (event.args ?? {}) as Record<string, unknown>;
        state.toolsInFlight.push({ id: event.toolCallId, name: event.toolName, args });
        saveState(statePath, state);
        emit({ type: "tool_start", id: event.toolCallId, name: event.toolName, args });
        break;
      }
      case "tool_execution_update": {
        const at = now();
        if (at - (lastToolUpdate.get(event.toolCallId) ?? 0) < TOOL_UPDATE_MIN_MS) break;
        lastToolUpdate.set(event.toolCallId, at);
        const progress = toolProgress(event.partialResult);
        emit({ type: "tool_update", id: event.toolCallId, output: tail(toolOutputText(event.partialResult), TOOL_OUTPUT_EVENT_CHARS), ...(progress ? { progress } : {}) });
        break;
      }
      case "tool_execution_end": {
        if (event.toolName === "todo_write" && !event.isError) {
          const details = (event.result as { details?: { todos?: unknown } }).details;
          emit({ type: "todo", items: normalizeTodos(details?.todos) });
        }
        // Subagents bill on the run's key; their settled cost is the run's cost too.
        let spend: SubagentSpend[] | undefined;
        if (event.toolName === "subagent") {
          spend = subagentSpend((event.result as { details?: { results?: unknown } } | undefined)?.details?.results);
          const spent = (event.result as { details?: { totalCostUsd?: unknown } } | undefined)?.details?.totalCostUsd;
          if (typeof spent === "number" && Number.isFinite(spent) && spent > 0) {
            status.costUsd += spent;
            // Kept in the recovery state: a restarted runner recounts the cost from `turn` events.
            state.subagentCostUsd += spent;
          }
        }
        state.toolsInFlight = state.toolsInFlight.filter((tool) => tool.id !== event.toolCallId);
        saveState(statePath, state);
        emit({
          type: "tool_end",
          id: event.toolCallId,
          name: event.toolName,
          isError: event.isError,
          output: tail(toolOutputText(event.result), TOOL_OUTPUT_EVENT_CHARS),
          durationMs: event.durationMs ?? 0,
          ...mediaOf(event.result, event.isError),
          ...(spend?.length ? { spend } : {})
        });
        const details = (event.result as { details?: AskUserDetails } | undefined)?.details;
        if (event.toolName === "ask_user" && !event.isError && details !== undefined && details.answer === undefined) {
          questionAsked = true;
          emit({ type: "question", id: event.toolCallId, question: details.question, options: details.options, ...(details.questions ? { questions: details.questions } : {}) });
        }
        break;
      }
      case "turn_end":
        refreshFiles();
        break;
      case "compaction_end": {
        if (event.aborted && !event.errorMessage) break;
        const before = event.result?.tokensBefore;
        emit({ type: "compacted", reason: event.reason, ...(typeof before === "number" ? { tokensBefore: before } : {}), ...(event.errorMessage || !event.result ? { failed: true } : {}) });
        break;
      }
      case "auto_retry_start": {
        pendingError = undefined;
        emit({ type: "retrying", attempt: event.attempt, maxAttempts: event.maxAttempts, delayMs: event.delayMs, reason: tail(event.errorMessage ?? "", 300) });
        const next = fallbacks[fallbacks.indexOf(servingModel) + 1];
        if (next !== undefined) servingModel = next;
        break;
      }
      case "message_end": {
        const message = event.message;
        if (message.role === "user" && running) {
          if (!state.promptDelivered) {
            state.promptDelivered = true;
            saveState(statePath, state);
          }
          break;
        }
        if (message.role !== "assistant") break;
        const assistant = message as AssistantMessage;
        state.modelInFlight = false;
        saveState(statePath, state);
        status.turns += 1;
        const cost = assistant.usage.cost.totalFromProvider ? assistant.usage.cost.total : null;
        const billing = messageBilling(assistant);
        status.costUsd += cost ?? 0;
        emit({
          type: "turn",
          model: assistant.responseModel ?? spec.model,
          inputTokens: assistant.usage.input + assistant.usage.cacheRead,
          cachedInputTokens: assistant.usage.cacheRead,
          outputTokens: assistant.usage.output,
          costUsd: cost,
          ...(billing?.byok ? { byok: true, byokListUsd: billing.byokListUsd } : {}),
          ...(billing?.listUsd != null ? { listUsd: billing.listUsd } : {}),
          durationMs: assistant.durationMs ?? now() - turnStartedAt,
          stopReason: assistant.stopReason
        });
        if (assistant.stopReason === "error") pendingError = modelErrorEvent(assistant.errorMessage);
        if (maxTurns !== undefined && status.turns >= maxTurns && assistant.stopReason === "toolUse") stop("limit");
        writeStatus();
        break;
      }
      default:
        break;
    }
  };
  const unsubscribe = session.subscribe(onEvent);

  const acknowledge = (text: string, requestId: string | undefined) =>
    emit(requestId === undefined ? { type: "user_message", text } : { type: "user_message", text, requestId });

  const pollInbox = () => {
    const { commands, changed } = readInbox(join(runDir, "inbox.jsonl"), state);
    if (changed) saveState(statePath, state);
    for (const command of commands) {
      if (command.type === "stop") {
        // A turn the host stopped for making no progress says so in its own log.
        if (command.stalled !== undefined) emit({ type: "error", code: "stalled", message: `The turn made no progress for ${command.stalled} minutes and was stopped.` });
        stop("aborted");
      } else if (command.text.trim() !== "") {
        if (running && session.isStreaming) {
          // Acknowledged once the session took it; a refused steer waits for the follow-up prompt, unacknowledged.
          const { text, requestId } = command;
          steering.push(session.steer(text).then(
            () => acknowledge(text, requestId),
            () => { lateMessages.push({ text, requestId }); },
          ));
        } else {
          lateMessages.push({ text: command.text, requestId: command.requestId });
        }
      }
    }
  };

  const heartbeat = setInterval(() => {
    try {
      writeStatus();
    } catch {
      // The next beat retries.
    }
  }, HEARTBEAT_MS);
  const inbox = setInterval(pollInbox, INBOX_POLL_MS);
  // The desktop host nudges after writing a command, so a stop lands before any tool answer it sends next.
  const onNudge = (message: unknown) => {
    if (message && typeof message === "object" && (message as { kind?: unknown }).kind === "inbox-nudge") pollInbox();
  };
  process.on("message", onNudge);
  const deadline = deadlineAt === undefined ? undefined : setTimeout(() => stop("limit"), Math.max(1_000, deadlineAt - now()));
  const onSignal = () => stop("interrupted");
  process.once("SIGTERM", onSignal);
  process.once("SIGINT", onSignal);

  const prompt = async (text: string) => {
    running = true;
    try {
      await session.prompt(withSkillInput(text, resourceLoader.getSkills().skills));
    } finally {
      running = false;
    }
  };
  try {
    pollInbox();
    if (endStatus === "complete" && !answered) {
      const attachmentNote = spec.attachments.length > 0 ? `\n\n(Attached files, in the working directory: ${spec.attachments.join(", ")})${inlineAttachments(options.workDir, spec.attachments)}` : "";
      const recalled = spec.context?.trim() ? `<context>\n${spec.context.trim()}\n</context>\n\n` : "";
      await prompt(state.promptDelivered ? RESUME_NOTE : recalled + spec.prompt + attachmentNote);
    }
    // Messages that arrived after the agent stopped working (or the session refused) become one more prompt.
    pollInbox();
    await settleSteering();
    while (lateMessages.length > 0 && endStatus === "complete" && !questionAsked && pendingError === undefined) {
      const batch = lateMessages.splice(0, lateMessages.length);
      for (const message of batch) acknowledge(message.text, message.requestId);
      await prompt(batch.map((message) => message.text).join("\n\n"));
      pollInbox();
      await settleSteering();
    }
  } catch (error) {
    if (endStatus === "complete") endStatus = "error";
    emit({ type: "error", message: error instanceof Error ? error.message : String(error) });
  } finally {
    clearInterval(heartbeat);
    clearInterval(inbox);
    await settleSteering();
    process.removeListener("message", onNudge);
    clearTimeout(deadline);
    process.removeListener("SIGTERM", onSignal);
    process.removeListener("SIGINT", onSignal);
  }
  await session.waitForIdle().catch(() => undefined);
  unsubscribe();

  if (pendingError !== undefined && endStatus === "complete") {
    endStatus = "error";
    emit({ type: "error", ...pendingError });
  }
  if (endStatus === "aborted") {
    // Without a word, the next message would read as an addition to the stopped request and
    // the agent would pick that work back up. Say it was cancelled.
    sessionManager.appendMessage({ role: "user", content: STOPPED_NOTE, timestamp: now() });
  }
  session.dispose();
  await filesUpdate;
  emit({ type: "files", files: await listWorkFiles(options.workDir) });
  if (endStatus === "limit") {
    emit(toolLimitReached && policy?.maxToolCalls !== undefined
      ? { type: "error", message: toolCallLimitMessage(policy.maxToolCalls), code: "tool_call_limit" }
      : { type: "error", message: RUN_LIMIT_MESSAGE, code: "run_limit" });
  }
  return finish(endStatus);
}

async function reportEnd(spec: RunInput, options: RunnerOptions, status: RunEndStatus): Promise<void> {
  if (spec.callbackUrl === null || !options.callbackToken) return;
  for (let attempt = 0; attempt < 3; attempt += 1) {
    try {
      const response = await (options.fetch ?? globalThis.fetch)(spec.callbackUrl, {
        method: "POST",
        headers: { "content-type": "application/json", authorization: `Bearer ${options.callbackToken}`, "user-agent": expCodeUserAgent() },
        body: JSON.stringify({ runId: spec.runId, status }),
        signal: AbortSignal.timeout(10_000)
      });
      if (response.ok) return;
    } catch {
      // Retry below.
    }
    await new Promise((resolve) => setTimeout(resolve, 1_000 * (attempt + 1)));
  }
}
