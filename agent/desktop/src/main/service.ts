import { spawn, type ChildProcess } from "node:child_process";
import { runnerPids } from "./runner-processes.js";
import type { ShellConfinement } from "./shell-confinement.js";
import { scrubSecrets } from "../../../src/runner/secret-scrub.js";
import { randomUUID } from "node:crypto";
import { appendFile, mkdir, readFile, rm, stat } from "node:fs/promises";
import { dirname, join } from "node:path";
import type { SavedCredentials } from "../../../src/auth/credentials.js";
import { PlatformClient, platformOrigin, redactKeys } from "../../../src/platform/client.js";
import { platformToolsEnabled } from "../../../src/platform/settings.js";
import { fetchGatewayModels } from "../../../src/gateway/models.js";
import { parseRunEvent, type RunAgent, type RunEndStatus, type RunEvent, type RunMediaDefaults, type ToolPolicy } from "../../../src/runner/protocol.js";
import type { RunInput } from "../../../src/runner/runner.js";
import type { ActiveRun as ActiveRunRef, ConnectorId, Conversation, ConversationTarget, DesktopEvent, DesktopModel, DesktopState, QueuedStart, RunSlots, SkillRef, ToolApproval, ApprovalOutcome, ToolRequest } from "../shared.js";
import { DesktopSkills } from "./skills.js";
import { EventTail } from "./event-tail.js";
import { localApps, stopLocalApp, type LocalApp } from "./local-apps.js";
import { desktopGateway } from "./connection.js";
import { AccountCredits, readAccountUsage } from "./account-usage.js";
import { DesktopModelCache } from "./model-cache.js";
import type { DesktopConnectors } from "./connectors.js";
import { serveDesktopTools, type ConnectorSession, type ToolGate } from "./connector-tools.js";
import { sweepToolResults, toolResultsSession } from "./tool-results.js";
import { plainRead } from "./workspace-paths.js";
import { ToolApprovals } from "./tool-approvals.js";
import { appendApprovalRecord, approvalRecord } from "./approval-records.js";
import { gatewayReviewer } from "./auto-review.js";
import { supportedEffort } from "../model-efforts.js";
import type { HostBrowserAccess } from "./host-browser-access.js";
import { runEnding, waitForPreviousRunner } from "./recovery.js";
import { checkedText, ConversationStore, writeJson } from "./storage.js";
import { applyToolPolicy, capHostTools } from "./tool-policy.js";
import { continueFrom, sessionLeaf } from "./crew/chat/session-file.js";

/** A classic run's rerun record, in its run folder: the transcript point before its message, its skill, and the run it retried. */
export const RERUN_FILE = "rerun.json";
interface RerunRecord { base?: string | null; skill?: SkillRef | null; retryOf?: string | null }
/** A saved rerun record, checked: anything malformed reads as no record (Retry then reruns without a rewind). */
function rerunRecord(value: unknown): RerunRecord | null {
  if (!value || typeof value !== "object") return null;
  const { base, skill } = value as Record<string, unknown>;
  if (base !== undefined && base !== null && typeof base !== "string") return null;
  const validSkill = skill === null || skill === undefined || (typeof skill === "object" && typeof (skill as SkillRef).name === "string");
  if (!validSkill) return null;
  return { ...base !== undefined ? { base } : {}, skill: (skill as SkillRef | null | undefined) ?? null };
}

/** Give tools an ordinary local environment without inheriting unrelated application secrets. */
export function runnerEnvironment(env: NodeJS.ProcessEnv, key: string): NodeJS.ProcessEnv {
  const result: NodeJS.ProcessEnv = { ELECTRON_RUN_AS_NODE: "1", AGENT_GATEWAY_KEY: key, DO_NOT_TRACK: "1" };
  for (const name of ["PATH", "HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "TMPDIR", "TMP", "TEMP", "SYSTEMROOT", "WINDIR", "EXP_CODE_HOME"]) {
    if (env[name] !== undefined) result[name] = env[name];
  }
  return result;
}
const BROWSER_INSTRUCTIONS = "Use only the host_browser tool for this chat's Chrome tab group. List and select shared tabs, or open a background tab in the group. If a relevant tab is missing, the user can drag it into this chat's group. If the tool is absent, the user can enable Browser access in Settings and send another message. Honor a declined or ended browser session, including when using shell commands.";
/** The longest text a retry sends: the turn's message plus the messages steered into it. */
const MAX_RETRY_TEXT = 1_000_000;
/**
 * What a host adds to one run: standing instructions ahead of the app's own, agents it may delegate
 * to, and tools the host serves over the run's IPC pipe (beside the chat's connectors).
 */
export interface RunAdditions {
  instructions?: string;
  /** The person's rules, followed exactly: placed ahead of the skill list (`RunInput.rules`). */
  rules?: string;
  agents?: RunAgent[];
  tools?: ConnectorSession[];
  /** Files the user attached, relative to the conversation's working folder. */
  attachments?: string[];
  /** Which tools the run may list and call, and its tool-call limit: applied to the host tools here and to the runner's own in the runner. */
  toolPolicy?: ToolPolicy;
  /**
   * Set only for Crew runs: the bot (or `channel:<id>`) the run speaks for. The runner gets it as
   * EXP_CODE_CREW_BOT_ID with EXP_CODE_CREW_RUN_ID, so `exp-code crew` in the bot's shell refuses
   * the user's saved key and asks the app for a run-scoped one instead.
   */
  crewBotId?: string;
  media?: RunMediaDefaults;
  /** A model for this one run instead of the bot's (a Crew feature's choice, such as a picture-reading model). */
  model?: string;
  /** Recalled context placed before this message only (see RunSpec.context). */
  context?: string;
  /** The gateway `reasoning_effort` for this run; null or absent leaves it to the model. */
  reasoningEffort?: string | null;
  /** Models the run switches to, in order, when its model is unavailable. */
  fallbackModels?: string[];
  /** Only refresh the model's prompt cache: a hidden run that adds nothing to the conversation. */
  warm?: boolean;
  /** Holds every tool call of the run (the runner's own and the host's) until it resolves. */
  gate?: ToolGate;
  /** Saves what Retry needs (RERUN_FILE): the classic app's turns, which Retry can run again. */
  rerunnable?: boolean;
  /** The failed run this run answers again; the window shows no second copy of its message. */
  retryOf?: string;
}
/** Observes runs and conversations, so a host module can react without the service knowing it. */
export interface RunListener {
  started?(run: ActiveRunRef): void;
  ended?(run: ActiveRunRef & { status: RunEndStatus }): void;
  /** New events of a run, in order, as the app reads them. */
  events?(run: ActiveRunRef, events: RunEvent[]): void;
  deleted?(conversationId: string): void;
  /**
   * A local tool request (write, edit, bash, ...) before its approval check and before it runs,
   * including requests the chat already allowed. Awaited for at most `BEFORE_TOOL_MS`; a failure is
   * reported and never blocks the tool.
   */
  beforeTool?(conversationId: string, runId: string, request: ToolRequest): void | Promise<void>;
  /** A local tool call (the runner's own tools, such as subagent) before the user reviews it. Throw to refuse it with that message. */
  review?(run: ActiveRunRef, request: { tool: string; arguments: Record<string, unknown> }): void | Promise<void>;
}
/** How long a `beforeTool` listener may hold a local tool request. */
export const BEFORE_TOOL_MS = 10_000;
/** How many conversations run at once unless `EXP_CODE_DESKTOP_MAX_RUNS` (1 to 32) says otherwise. */
export const DEFAULT_RUN_LIMIT = 6;
export function runLimit(env: NodeJS.ProcessEnv): number {
  const value = env.EXP_CODE_DESKTOP_MAX_RUNS?.trim();
  if (!value) return DEFAULT_RUN_LIMIT;
  const limit = Number(value);
  if (!Number.isInteger(limit) || limit < 1 || limit > 32) throw new Error("EXP_CODE_DESKTOP_MAX_RUNS must be a whole number from 1 to 32.");
  return limit;
}
interface Waiter { entry: QueuedStart; resolve(): void; reject(error: Error): void }
/** The error code of a turn whose runner process died on its own. */
export const RUNNER_EXITED = "runner_exited";
/**
 * How a runner died, for its turn's ending, or null when it ended as expected: a clean exit, a stop the
 * person asked for, or the app closing.
 */
/** How much of a runner's error output is kept for the Details of a turn it ended by dying. */
const STDERR_TAIL = 2_000;
/** A died runner's message with the last lines it wrote to its error output, credential-shaped text scrubbed. */
export function runnerDiedWith(died: string | null, stderr: string): string | null {
  if (!died) return null;
  const tail = scrubSecrets(stderr.slice(-STDERR_TAIL)).text.trim().split("\n").slice(-12).join("\n");
  return tail ? `${died}\n${tail}` : died;
}
export function runnerDied(exit: { code: number | null; signal: NodeJS.Signals | null } | undefined, expected: boolean): string | null {
  if (expected || !exit) return null;
  if (exit.signal) return `The runner process ended on ${exit.signal}.`;
  if (exit.code !== null && exit.code !== 0) return `The runner process exited with code ${exit.code}.`;
  return null;
}
interface ActiveRun {
  toolsAbort: AbortController;
  conversationId: string;
  runId: string;
  index: number;
  child: ChildProcess;
  directory: string;
  tail: EventTail;
  poll: Promise<void>;
  timer: ReturnType<typeof setInterval>;
  stopTimer?: ReturnType<typeof setTimeout>;
  status?: RunEndStatus;
  done: Promise<void>;
  /** The failed run this one answers again (Retry). */
  retryOf?: string;
  /** A cache refresh: not shown, not in the conversation's runs. */
  warm?: boolean;
  /** Steering messages written to the inbox that the runner has not acknowledged yet, by request id. */
  steers: Map<string, (delivered: boolean) => void>;
  /** The last of the runner's error output, for the Details of a turn it ended by dying. */
  stderrTail: string[];
  /** How the runner process ended (its exit code or the signal that ended it), once it has. */
  exit?: { code: number | null; signal: NodeJS.Signals | null };
}
export class DesktopService {
  readonly skills: DesktopSkills;
  private readonly active = new Map<string, ActiveRun>();
  /** Starts holding a run slot: every start in progress, and the conversations among them. */
  private readonly starting = new Set<Promise<void>>();
  private readonly startingIds = new Set<string>();
  private readonly waiting: Waiter[] = [];
  private readonly listeners: RunListener[] = [];
  readonly limit: number;
  private closed = false;
  private recoveryProblem: string | null = null;
  private readonly credits = new AccountCredits();
  private readonly catalog: DesktopModelCache;
  readonly approvals: ToolApprovals;
  /** The opt-in confinement of shell commands to the chat's folder; set by the app after construction. */
  confinement?: ShellConfinement;
  /** The classic app's "Your instructions": read for every run and placed ahead of the run's own. */
  standingInstructions?: () => Promise<string>;
  constructor(
    readonly store: ConversationStore,
    private runner: string,
    private env: NodeJS.ProcessEnv,
    private emit: (event: DesktopEvent) => void,
    private credentials: () => Promise<(SavedCredentials & { catalogId?: string }) | null>,
    private executable = process.execPath,
    private browser?: HostBrowserAccess,
    private connectors?: DesktopConnectors,
  ) {
    this.skills = new DesktopSkills(store, join(dirname(runner), "skills"));
    this.catalog = new DesktopModelCache(join(dirname(store.root), "model-cache"), () => this.emit({ type: "connection-changed" }), this.credits);
    this.limit = runLimit(env);
    // Per-chat approval levels and allowlists are kept beside the conversations.
    this.approvals = new ToolApprovals(() => this.emit({ type: "tool-review" }), { file: join(dirname(store.root), "tool-approvals.json") });
    // "Review for me" asks the fast helper model through the person's own gateway.
    this.approvals.reviewer = gatewayReviewer(async () => desktopGateway(this.env, await this.credentials()) ?? null, () => undefined);
  }
  /** Also lists conversations that have not run yet but belong to someone (Crew's new threads). */
  listed: ((conversation: Conversation) => boolean) | null = null;
  listen(listener: RunListener): void { this.listeners.push(listener); }
  /** Where a conversation's shell commands register their process groups. */
  processLog(conversationId: string): string { return join(this.store.directory(conversationId), "processes.log"); }
  /** Servers a conversation's shell commands started that still listen on this computer. */
  localApps(conversationId: string): Promise<LocalApp[]> { return localApps(this.processLog(this.store.get(conversationId).id)); }
  stopLocalApp(conversationId: string, group: number): Promise<void> { return stopLocalApp(this.processLog(this.store.get(conversationId).id), group); }
  /** The models of the last catalog read, for hosts that decide per model (does it see pictures?). */
  knownModels(): DesktopModel[] { return this.catalog.known; }
  private notify(action: (listener: RunListener) => void): void {
    for (const listener of this.listeners) {
      try { action(listener); } catch (error) { this.emit({ type: "error", message: (error as Error).message }); }
    }
  }
  async initialize(): Promise<void> {
    await this.store.load();
    // A terminated app never silently replays a command on the next launch.
    for (const conversation of this.store.conversations) {
      for (const runId of conversation.runs) {
        try {
          const directory = this.store.runDirectory(conversation.id, runId);
          await waitForPreviousRunner(directory, runId);
          const ending = await runEnding(directory);
          if (ending.ended) continue;
          await appendFile(join(directory, "events.jsonl"), `\n${JSON.stringify({ seq: ending.lastSeq + 1, ts: Date.now(), type: "run_end", status: "interrupted", turns: 0, costUsd: 0, durationMs: 0 })}\n`, { mode: 0o600 });
        } catch {
          this.recoveryProblem = "Some prior turns could not be recovered. Their files were left unchanged; other conversations remain available.";
        }
      }
    }
    // Upkeep after the start: trimmed tool results a day old go, off the launch path.
    const folders = this.store.conversations.flatMap((conversation) => conversation.runs.length ? [dirname(dirname(this.store.runDirectory(conversation.id, conversation.runs[0]!)))] : []);
    setTimeout(() => void sweepToolResults(folders).catch(() => {}), 30_000).unref?.();
  }
  activeState(): ActiveRunRef[] {
    return [...this.active.values()].filter((run) => !run.warm).map((run) => ({ conversationId: run.conversationId, runId: run.runId }));
  }
  slots(): RunSlots {
    return { active: this.activeState(), queued: this.waiting.map((waiter) => ({ ...waiter.entry })), limit: this.limit };
  }
  private emitSlots(): void { this.emit({ type: "state", ...this.slots() }); }
  isBusy(): boolean { return this.active.size > 0 || this.starting.size > 0 || this.waiting.length > 0; }
  /** Whether this conversation is running, starting or waiting for a run slot. */
  isWorking(id: string): boolean {
    return this.active.has(id) || this.startingIds.has(id) || this.waiting.some((waiter) => waiter.entry.conversationId === id);
  }
  /** Waits for a run slot. A start holds its slot until its run ends or the start fails. */
  private async acquire(conversationId: string | null): Promise<void> {
    if (this.active.size + this.starting.size <= this.limit) return;
    await new Promise<void>((resolve, reject) => {
      this.waiting.push({ entry: { conversationId, since: Date.now() }, resolve, reject });
      this.emitSlots();
    });
  }
  /** Lets waiting starts take the slots that are free. */
  private pump(): void {
    let woke = false;
    // `starting` already counts each waiter's own start, so a waiter proceeds while the others still count.
    while (this.waiting.length && this.active.size + this.starting.size - this.waiting.length < this.limit) {
      const waiter = this.waiting.shift()!;
      waiter.resolve();
      woke = true;
    }
    if (woke) this.emitSlots();
  }
  private readonly changing = new Set<string>();
  changeConversation(id: string, change: "fork" | "refresh-connectors"): Promise<Conversation>;
  changeConversation(id: string, change: "archive" | "restore" | "delete"): Promise<void>;
  async changeConversation(id: string, change: "fork" | "refresh-connectors" | "archive" | "restore" | "delete"): Promise<Conversation | void> {
    const thread = this.store.get(id);
    if (this.isWorking(id) || this.changing.has(id)) {
      throw new Error("Wait for the conversation's current action to finish.");
    }
    this.changing.add(id);
    try {
      if (change === "fork" || change === "delete") {
        for (const run of thread.runs) await waitForPreviousRunner(this.store.runDirectory(id, run), run);
      }
      if (change === "fork" || change === "refresh-connectors") {
        const accounts = await this.connectors?.connectedAccounts() ?? [];
        if (change === "fork") return await this.store.forkConversation(id, accounts);
        return await this.store.setConnectors(id, accounts);
      }
      if (change === "delete") {
        await this.store.deleteConversation(id);
        this.approvals.clear(id);
        this.notify((listener) => listener.deleted?.(id));
      } else await this.store.setArchived(id, change === "archive");
      if (change === "archive" || change === "delete") this.browser?.end(id);
    } finally { this.changing.delete(id); }
  }
  private workspaceLookup?: { key: string; origin: string; label?: string };

  private async gateway() {
    const gateway = desktopGateway(this.env, await this.credentials());
    if (!gateway) throw new Error("Sign in with Experiential to connect to the remote gateway.");
    return gateway;
  }
  /** The signed-in gateway (base URL, key, trace headers), for host-side calls such as Crew's voice. */
  async gatewayConfig() {
    return this.gateway();
  }
  async accountUsage() {
    return readAccountUsage(await this.gateway(), this.credits);
  }
  async state(refreshConnection = false): Promise<DesktopState> {
    const state: DesktopState = { projects: [], conversations: [], ...this.slots(), browserChats: [], account: null, connected: false, models: [], promotionStatus: "loading", problem: this.recoveryProblem };
    let loginRead = false;
    try {
      const saved = await this.credentials();
      const gateway = desktopGateway(this.env, saved);
      loginRead = true;
      if (!gateway) { this.catalog.reset(); this.credits.clear(); }
      if (!gateway || this.workspaceLookup?.key !== gateway.apiKey || refreshConnection) this.workspaceLookup = undefined;
      if (gateway && saved?.accountEmail) state.account = { label: saved.accountEmail, kind: "member" };
      if (gateway && !this.closed) {
        state.models = await this.catalog.get(gateway, saved?.catalogId, refreshConnection);
        state.promotionStatus = this.catalog.promotionStatus;
        state.connected = true;
        const origin = platformOrigin(gateway);
        if (!state.account && origin) {
          if (this.workspaceLookup?.origin !== origin || this.workspaceLookup.key !== gateway.apiKey) {
            const client = new PlatformClient({ origin, apiKey: gateway.apiKey, timeoutMs: 2000 });
            const lookup = this.workspaceLookup = { key: gateway.apiKey, origin, label: "" };
            void client.whoami().then((account) => {
              if (this.closed || this.workspaceLookup !== lookup || typeof account.org_name !== "string") return;
              lookup.label = redactKeys(account.org_name.trim()).slice(0, 160);
              if (lookup.label) this.emit({ type: "connection-changed" });
            }).catch(() => {});
          }
          const label = this.workspaceLookup.label;
          if (label) state.account = { label, kind: "workspace" };
        }
        if (!state.models.length) state.problem = "This account has no available models.";
      }
    } catch (error) {
      if (!loginRead) { this.catalog.reset(); this.credits.clear(); this.workspaceLookup = undefined; state.loginUnreadable = true; }
      state.problem = (error as Error).message.replace(" Check EXP_API_KEY, or run `exp-code login` to save a new key.", " Sign in with Experiential again.");
    }
    // Local work may change while the gateway is responding.
    state.projects = [...this.store.projects];
    const saved = this.store.savedConversations;
    const listed = this.listed;
    state.conversations = listed ? [...saved, ...this.store.conversations.filter((entry) => !saved.includes(entry) && listed(entry))].sort((a, b) => b.updatedAt - a.updatedAt) : saved;
    Object.assign(state, this.slots());
    state.browserChats = this.browser?.activeChats ?? [];
    return state;
  }
  async send(target: ConversationTarget, message: string, model: string, skill?: SkillRef, additions?: RunAdditions): Promise<Conversation> {
    if (this.closed) throw new Error("The app is closing.");
    const known = typeof target === "string" ? target : null;
    if (known !== null && this.isWorking(known)) throw new Error("This conversation is already working. Stop it before sending another message.");
    let started!: () => void;
    const start = new Promise<void>((resolve) => { started = resolve; });
    this.starting.add(start);
    if (known !== null) this.startingIds.add(known);
    let created: Conversation | undefined;
    const toolsAbort = new AbortController();
    let sessions: ConnectorSession[] = [...additions?.tools ?? []];
    let launched = false;
    let missingConnectors = "";
    try {
      await this.acquire(known);
      if (typeof message !== "string") throw new Error("Invalid message.");
      const prompt = skill === undefined ? message : `/skill:${skill?.name}${message.trim() ? ` ${message.trim()}` : ""}`;
      // A retry carries the failed turn's message and what was sent into it, each within the message limit.
      checkedText(prompt, additions?.retryOf ? MAX_RETRY_TEXT : 100_000, "Message");
      checkedText(model, 512, "Model");
      if (typeof target !== "string" && (!target || (target.project !== null && typeof target.project !== "string"))) {
        throw new Error("Choose a project or start a chat.");
      }
      const gateway = await this.gateway();
      const selected = (await fetchGatewayModels(gateway)).find((entry) => entry.id === model);
      if (!selected) throw new Error("This model is unavailable. Refresh the model list and choose another.");
      if (typeof target === "string" && this.changing.has(target)) throw new Error("Wait for the conversation's current action to finish.");
      const connectors = typeof target === "string" ? this.store.get(target).connectors ?? [] : await this.connectors?.connectedAccounts() ?? [];
      if (this.connectors) {
        const unavailable: { id: ConnectorId; name: string; signedOut: boolean }[] = [];
        sessions = [...await this.connectors.sessions(connectors, toolsAbort.signal, (name, id, signedOut) => unavailable.push({ id, name, signedOut })), ...sessions];
        if (unavailable.length) {
          unavailable.sort((x, y) => x.name.localeCompare(y.name));
          // The chat offers Reconnect for each one; the bot is told so it can say what is missing instead of guessing.
          this.emit({ type: "connectors-unavailable", conversationId: typeof target === "string" ? target : null, connectors: unavailable });
          missingConnectors = unavailable.map((entry) => `${entry.name} is not connected right now${entry.signedOut ? " (its sign-in ended)" : ""}: its tools are missing from this message. If the task needs it, say so in one sentence; the user sees a Reconnect button above the chat.`).join("\n");
        }
      }
      if (this.closed) throw new Error("The app is closing.");
      let conversation: Conversation;
      if (typeof target === "string") {
        conversation = this.store.get(target);
      } else {
        conversation = await this.store.newConversation(target.project ?? undefined, connectors);
        created = conversation;
      }
      const { id } = conversation;
      if (conversation.archived || this.changing.has(id)) throw new Error("Restore the conversation and finish any pending action before sending.");
      if (known === null) {
        if (this.isWorking(id)) throw new Error("This conversation is already working. Stop it before sending another message.");
        this.startingIds.add(id);
      }
      for (const previous of conversation.runs) await waitForPreviousRunner(this.store.runDirectory(id, previous), previous);
      const workspace = await this.store.workingDirectory(id);
      if (!(await stat(workspace)).isDirectory()) throw new Error("The workspace folder is no longer available.");
      const runId = randomUUID();
      const directory = this.store.runDirectory(id, runId);
      await mkdir(directory, { recursive: true, mode: 0o700 });
      const spec: RunInput = { runId, sessionId: id, model, prompt, attachments: [...additions?.attachments ?? []], vision: selected.vision === true, reasoningEffort: supportedEffort(selected, additions?.reasoningEffort), webSearch: true, gatewayBaseUrl: gateway.baseUrl, callbackUrl: null, eventsUrl: null, restored: false,
        instructions: [(await this.standingInstructions?.().catch(() => ""))?.trim(), additions?.instructions, BROWSER_INSTRUCTIONS].filter(Boolean).join("\n\n"),
        ...(additions?.agents?.length ? { agents: additions.agents } : {}),
        ...(additions?.rules?.trim() ? { rules: additions.rules } : {}),
        ...(additions?.toolPolicy ? { toolPolicy: additions.toolPolicy } : {}),
        ...(additions?.media ? { media: additions.media } : {}),
        ...(additions?.context?.trim() || missingConnectors ? { context: [additions?.context?.trim(), missingConnectors].filter(Boolean).join("\n\n") } : {}),
        ...(additions?.fallbackModels?.length ? { fallbackModels: additions.fallbackModels } : {}),
        ...(additions?.warm ? { warm: true } : {}),
      };
      const previous = { title: conversation.title, updatedAt: conversation.updatedAt };
      let child: ChildProcess;
      try {
        const skills = await this.skills.forRun(id, directory, skill);
        await writeJson(join(directory, "run.json"), spec);
        if (additions?.rerunnable) {
          // A transcript too large to read only costs Retry its rewind: it reruns on top instead.
          const base = await sessionLeaf(this.store.directory(id)).catch(() => undefined);
          await writeJson(join(directory, RERUN_FILE), { ...base !== undefined ? { base } : {}, skill: skill ?? null, retryOf: additions.retryOf ?? null } satisfies RerunRecord);
        }
        if (!additions?.warm) {
          conversation.runs.push(runId);
          if (conversation.title === "New conversation") conversation.title = prompt.trim().replace(/\s+/g, " ").slice(0, 80);
          conversation.updatedAt = Date.now();
          await this.store.save();
        }
        if (this.closed) throw new Error("The app is closing.");
        const env = runnerEnvironment(this.env, gateway.apiKey);
        // The shell registers its commands' process groups, so the app can list and stop servers a chat started.
        env.EXP_CODE_PROCESS_LOG = this.processLog(id);
        if (this.browser?.enabled) env.EXP_CODE_DESKTOP_BROWSER = "1";
        if (this.confinement?.enabled) {
          env.EXP_CODE_CONFINE_SHELL = "1";
          const stub = this.confinement.sandboxExecOverride;
          if (stub) env.EXP_CODE_SANDBOX_EXEC = stub;
        }
        if (additions?.crewBotId) { env.EXP_CODE_CREW_BOT_ID = additions.crewBotId; env.EXP_CODE_CREW_RUN_ID = runId; }
        const args = [this.runner, runId, "--session-dir", this.store.directory(id), "--work-dir", workspace];
        if (platformToolsEnabled(this.env)) args.push("--platform-tools");
        for (const path of skills) args.push("--skill", path);
        for (const name of this.skills.hiddenBuiltins()) args.push("--without-skill", name);
        // Its error output is kept (the last few lines only, scrubbed) so a runner that dies says why in Details.
        child = spawn(this.executable, args, {
          cwd: workspace, env, detached: true, stdio: ["ignore", "ignore", "pipe", "ipc"],
        });
      } catch (error) {
        conversation.runs = conversation.runs.filter((entry) => entry !== runId);
        Object.assign(conversation, previous);
        await this.store.save();
        await rm(directory, { recursive: true, force: true });
        throw error;
      }
      let done!: () => void;
      const stderrTail: string[] = [];
      child.stderr?.setEncoding("utf8");
      child.stderr?.on("data", (chunk: string) => { stderrTail.push(chunk); while (stderrTail.join("").length > STDERR_TAIL && stderrTail.length > 1) stderrTail.shift(); });
      const run: ActiveRun = { stderrTail, warm: additions?.warm === true, ...additions?.retryOf ? { retryOf: additions.retryOf } : {}, toolsAbort, conversationId: id, runId, index: conversation.runs.length - 1, steers: new Map(), child, directory, tail: new EventTail(join(directory, "events.jsonl")), poll: Promise.resolve(), timer: setInterval(() => this.poll(run), 100), done: new Promise((resolve) => { done = resolve; }) };
      // A bot that chose its tools by name gets exactly those; otherwise big connectors are reached through search (connector-menu.ts).
      const explicitToolSelection = Boolean(additions?.toolPolicy?.allow);
      // Long results are kept in the conversation's folder for tool_result_read, which every run gets.
      const conversationFolder = dirname(dirname(directory));
      // First, so connectors added later append after it and a chat's tool list keeps its order.
      const served = [toolResultsSession(conversationFolder), ...applyToolPolicy(sessions, additions?.toolPolicy)];
      serveDesktopTools(child, explicitToolSelection ? capHostTools(served) : served, workspace, async (request, signal) => {
        if (request.provider === "local") {
          // Listeners judge a tool call against everything the run did before it (an earlier hand-off's
          // result): the run's log is read up to now first, instead of waiting for the next 100 ms poll.
          await this.poll(run);
          await this.beforeTool(id, runId, request);
          for (const listener of this.listeners) await listener.review?.({ conversationId: id, runId }, { tool: request.tool, arguments: request.arguments });
          // A Crew bot's plain read or listing inside its own chat folder never asks.
          if (additions?.crewBotId && !request.sensitive && plainRead(workspace, request.tool, request.arguments)) return true;
        }
        return this.approvals.confirm(conversation, request, signal, { runId, settled: (outcome, review) => this.settledApproval(run, outcome, review) });
      }, toolsAbort.signal, { spillDir: conversationFolder, explicitToolSelection, ...(additions?.gate ? { gate: additions.gate } : {}) });
      this.active.set(id, run);
      launched = true;
      if (this.browser?.enabled) child.on("message", (message) => this.browserRequest(run, message));
      child.once("disconnect", () => run.toolsAbort.abort());
      if (!run.warm) this.notify((listener) => listener.started?.({ conversationId: id, runId }));
      child.once("error", () => this.emit({ type: "error", message: "Exp Desktop could not start. Rebuild the desktop app and try again." }));
      const pid = child.pid;
      if (pid && !run.warm) runnerPids.set(pid, id);
      child.once("close", (code: number | null, signal: NodeJS.Signals | null) => {
        if (pid) runnerPids.delete(pid);
        run.exit = { code, signal };
        toolsAbort.abort();
        void this.finish(run).catch((error: Error) => this.emit({ type: "error", message: error.message })).finally(done);
      });
      return conversation;
    } catch (error) {
      toolsAbort.abort();
      await Promise.allSettled(sessions.map(session => session.close()));
      if (created && !created.runs.length) await this.store.deleteConversation(created.id);
      throw error;
    } finally {
      this.starting.delete(start);
      if (known !== null) this.startingIds.delete(known);
      if (created) this.startingIds.delete(created.id);
      started();
      if (!launched) this.pump();
      this.emitSlots();
    }
  }
  /**
   * Retry: runs the conversation's latest turn again when it did not finish, with the same message
   * (no second copy of it) on the transcript as it stood before that turn. Idempotent: a second call
   * while one is starting returns the same start, and a call while the conversation works or after
   * its latest turn finished changes nothing.
   */
  retry(id: string, model?: string): Promise<Conversation> {
    const pending = this.retrying.get(id);
    if (pending) return pending;
    const start = this.rerun(id, model).finally(() => this.retrying.delete(id));
    this.retrying.set(id, start);
    return start;
  }
  private readonly retrying = new Map<string, Promise<Conversation>>();
  private async rerun(id: string, model?: string): Promise<Conversation> {
    const conversation = this.store.get(id);
    if (this.isWorking(id)) return conversation;
    const failed = conversation.runs.at(-1);
    if (!failed) throw new Error("This conversation has nothing to try again.");
    const directory = this.store.runDirectory(id, failed);
    // The latest turn's message and how it ended.
    const events = (await readFile(join(directory, "events.jsonl"), "utf8").catch(() => "")).split("\n").map((line) => parseRunEvent(line));
    const start = events.find((event) => event?.type === "run_start");
    const end = events.findLast((event) => event?.type === "run_end");
    if (start?.type !== "run_start" || !start.prompt.trim()) throw new Error("This message can't be sent again.");
    if (end?.type !== "run_end" || end.status === "complete") return conversation;
    const record = await readFile(join(directory, RERUN_FILE), "utf8").then((text) => rerunRecord(JSON.parse(text)), () => null);
    if (this.isWorking(id)) return conversation;
    // Back to the transcript before the failed turn, so the model never reads the message twice.
    const transcript = this.store.directory(id);
    const leaf = record && record.base !== undefined ? await sessionLeaf(transcript) : undefined;
    if (record && record.base !== undefined) await continueFrom(transcript, record.base);
    const skill = record?.skill ?? undefined;
    const message = skill ? start.prompt.replace(/^\/skill:\S+\s?/, "") : start.prompt;
    // The rewind also took back what the person sent into the turn (steering): the rerun carries
    // it after the message, once, as the window still shows it. Without a rewind the transcript
    // already holds it.
    const steering = record && record.base !== undefined
      ? events.flatMap((event) => event?.type === "user_message" && event.text.trim() ? [event.text] : []) : [];
    const prompt = [message, ...steering].join("\n\n");
    try {
      return await this.send(id, prompt, model ?? start.model, skill, { rerunnable: true, retryOf: failed });
    } catch (error) {
      // The retry never started: the next message continues where the failed turn left off, as the window shows.
      if (leaf !== undefined) await continueFrom(transcript, leaf).catch(() => {});
      throw error;
    }
  }
  /** Lets listeners see a local tool request first (a file snapshot); bounded in time, never blocking. */
  private async beforeTool(conversationId: string, runId: string, request: ToolRequest): Promise<void> {
    await Promise.all(this.listeners.map(async (listener) => {
      if (!listener.beforeTool) return;
      let timer: ReturnType<typeof setTimeout> | undefined;
      // A listener that fails, even after the time limit, is reported; the tool goes ahead either way.
      const seen = Promise.resolve().then(() => listener.beforeTool!(conversationId, runId, { ...request, arguments: { ...request.arguments } }))
        .catch((error: Error) => this.emit({ type: "error", message: error.message }));
      await Promise.race([seen, new Promise<void>((resolve) => { timer = setTimeout(resolve, BEFORE_TOOL_MS); })]);
      clearTimeout(timer);
    }));
  }
  private browserRequest(run: ActiveRun, value: unknown): void {
    if (!this.browser || this.active.get(run.conversationId) !== run || !value || typeof value !== "object"
      || !("type" in value) || value.type !== "host-browser" || !("action" in value)
      || !("id" in value) || typeof value.id !== "string" || !/^[a-f\d-]{36}$/.test(value.id)) return;
    const id = value.id;
    const reply = (ok: boolean, text: string) => {
      if (run.child.connected) run.child.send({ type: "host-browser-result", id, ok, text }, () => {});
    };
    void this.browser.request(run.conversationId, this.store.get(run.conversationId).title, value.action, run.toolsAbort.signal)
      .then((text) => reply(true, text), (error: Error) => reply(false, error.message));
  }
  private poll(run: ActiveRun): Promise<void> {
    run.poll = run.poll.then(async () => {
      const events = await run.tail.read();
      for (const event of events) {
        // The runner names the inbox request it took (its acknowledgement); after its end it reads nothing more.
        if (event.type === "user_message" && event.requestId !== undefined) this.settleSteer(run, event.requestId, true);
        if (event.type === "run_end") {
          run.status = event.status;
          this.settleSteers(run);
        }
      }
      if (events.length && !run.warm) {
        this.emit({ type: "events", conversationId: run.conversationId, runId: run.runId, index: run.index, events, ...run.retryOf ? { retryOf: run.retryOf } : {} });
        this.notify((listener) => listener.events?.({ conversationId: run.conversationId, runId: run.runId }, events));
      }
    }).catch((error: Error) => {
      this.emit({ type: "error", message: error.message });
      this.kill(run, "SIGTERM");
    });
    return run.poll;
  }
  private settleSteer(run: ActiveRun, requestId: string, delivered: boolean): void {
    const settle = run.steers.get(requestId);
    run.steers.delete(requestId);
    settle?.(delivered);
  }
  /** The run will read no more steering: every message it did not acknowledge was not delivered. */
  private settleSteers(run: ActiveRun): void {
    for (const requestId of [...run.steers.keys()]) this.settleSteer(run, requestId, false);
  }
  private kill(run: ActiveRun, signal: NodeJS.Signals): void {
    if (!run.child.pid) return;
    try {
      process.kill(-run.child.pid, signal);
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== "ESRCH") this.emit({ type: "error", message: "Could not stop the agent process. Check the running command before retrying." });
    }
  }
  /**
   * Keeps how a shown approval ended with its turn. A card the runner withdrew while the turn went on
   * (its wait ran out) expired; one withdrawn because the turn stopped or ended was cancelled.
   */
  private settledApproval(run: ActiveRun, outcome: ApprovalOutcome, review: ToolApproval): void {
    const ended = outcome === "cancelled" && !run.stopTimer && !run.toolsAbort.signal.aborted && !run.status ? "expired" : outcome;
    const record = { ...approvalRecord(review, ended), ...(this.approvals.byVoice(review.id) ? { byVoice: true as const } : {}) };
    void appendApprovalRecord(run.directory, record).catch(() => {});
    if (!run.warm) this.emit({ type: "approval-settled", conversationId: run.conversationId, runId: run.runId, record });
  }
  private async finish(run: ActiveRun): Promise<void> {
    this.approvals.endRun(run.runId);
    run.toolsAbort.abort();
    clearInterval(run.timer);
    clearTimeout(run.stopTimer);
    this.kill(run, "SIGKILL");
    try {
      await this.poll(run);
      if (!run.tail.ended) {
        // A run the user stopped before its runner could answer the stop was stopped, not interrupted.
        run.status = run.stopTimer ? "aborted" : "interrupted";
        const events: RunEvent[] = [];
        // A runner that never started still shows the message the user sent.
        if (run.tail.lastSeq === 0) {
          const spec = await readFile(join(run.directory, "run.json"), "utf8").then((text) => JSON.parse(text) as RunInput, () => null);
          if (spec) events.push({ seq: 1, ts: Date.now(), type: "run_start", runId: run.runId, model: spec.model, prompt: spec.prompt, attachments: spec.attachments, restored: false });
        }
        // A runner that died on its own (not stopped by the person, not closed with the app) says how,
        // so the turn's ending reads as a crash and not as an app restart.
        const died = runnerDiedWith(runnerDied(run.exit, Boolean(run.stopTimer) || this.closed), run.stderrTail.join(""));
        if (died) events.push({ seq: run.tail.lastSeq + events.length + 1, ts: Date.now(), type: "error", code: RUNNER_EXITED, message: died });
        events.push({ seq: run.tail.lastSeq + events.length + 1, ts: Date.now(), type: "run_end", status: run.status, turns: 0, costUsd: 0, durationMs: 0 });
        // The same scrub the runner's own log applies: no credential-shaped text on disk.
        await appendFile(join(run.directory, "events.jsonl"), `\n${events.map((event) => scrubSecrets(JSON.stringify(event)).text).join("\n")}\n`, { mode: 0o600 });
        if (!run.warm) this.emit({ type: "events", conversationId: run.conversationId, runId: run.runId, index: run.index, events, ...run.retryOf ? { retryOf: run.retryOf } : {} });
      }
    } finally {
      this.settleSteers(run);
      if (this.active.get(run.conversationId) === run) this.active.delete(run.conversationId);
      this.credits.clear();
      this.pump();
      this.emitSlots();
      // A cache refresh is not a run anyone watches: listeners hear of neither its start nor its end.
      if (!run.warm) this.notify((listener) => listener.ended?.({ conversationId: run.conversationId, runId: run.runId, status: run.status ?? "interrupted" }));
      // A refresh leaves no trace in the conversation's folder.
      if (run.warm) await rm(run.directory, { recursive: true, force: true }).catch(() => {});
    }
  }
  /**
   * Sends a message into a conversation's running turn (the runner reads it from the run's inbox and
   * hands it to the model mid-turn). Resolves true once the runner acknowledges it (its user_message
   * event names the request), and false when the conversation has no run to steer or the run ends
   * without taking it: a finishing runner no longer reads its inbox, so the caller queues the
   * message as a follow-up instead.
   */
  async steer(conversationId: string, text: string): Promise<boolean> {
    checkedText(text, 100_000, "Message");
    const run = this.active.get(conversationId);
    if (!run || run.stopTimer || run.status) return false;
    const requestId = randomUUID();
    const delivered = new Promise<boolean>((resolve) => run.steers.set(requestId, resolve));
    try {
      await appendFile(join(run.directory, "inbox.jsonl"), `${JSON.stringify({ type: "steer", text, requestId })}\n`, { mode: 0o600 });
    } catch (error) {
      run.steers.delete(requestId);
      throw error;
    }
    // The runner reads it now rather than at its next poll. A run that ended meanwhile settles it as not delivered.
    if (run.child.connected) run.child.send({ kind: "inbox-nudge" }, () => {});
    return delivered;
  }
  /** The signed-in gateway, for host modules that call it directly (a summary, a transcription). */
  gatewayConnection() { return this.gateway(); }
  /** Stops a conversation's run, or withdraws its start while it waits for a slot. Without an id, stops every run. */
  /**
   * Stops a run: the runner is asked first, then signalled after `graceMs` (8 s by default; Crew's
   * Stop all work asks for less, as the person wants everything to stop now). `stalled` names the
   * minutes without progress when the watchdog stops a turn.
   */
  async stop(conversationId?: string, options: { stalled?: number; graceMs?: number } | number = {}): Promise<void> {
    const { stalled, graceMs = 8000 } = typeof options === "number" ? { stalled: undefined, graceMs: options } : options;
    if (conversationId === undefined) {
      await Promise.all([...this.active.keys(), ...this.waiting.flatMap((waiter) => waiter.entry.conversationId ?? [])].map((id) => this.stop(id, graceMs)));
      return;
    }
    const queued = this.waiting.findIndex((waiter) => waiter.entry.conversationId === conversationId);
    if (queued >= 0) {
      const [waiter] = this.waiting.splice(queued, 1);
      waiter!.reject(new Error("Stopped before it started."));
      this.emitSlots();
      return;
    }
    const run = this.active.get(conversationId);
    if (!run || run.stopTimer) return;
    run.stopTimer = setTimeout(() => {
      this.kill(run, "SIGTERM");
      run.stopTimer = setTimeout(() => this.kill(run, "SIGKILL"), 1500);
    }, graceMs);
    try {
      await appendFile(join(run.directory, "inbox.jsonl"), `${JSON.stringify({ type: "stop", requestId: randomUUID(), ...stalled ? { stalled } : {} })}\n`, { mode: 0o600 });
      // The runner reads the stop now, before the cancelled tools answer on the same pipe.
      if (run.child.connected) run.child.send({ kind: "inbox-nudge" }, () => {});
    } catch {
      this.kill(run, "SIGTERM");
    } finally {
      run.toolsAbort.abort();
    }
  }
  async close(): Promise<void> {
    this.closed = true;
    this.approvals.clear();
    this.credits.clear();
    for (const waiter of this.waiting.splice(0)) waiter.reject(new Error("The app is closing."));
    await Promise.all([this.catalog.close(), ...this.starting, this.browser?.close()]);
    // A quit is not the person stopping the turn: the runner ends it as interrupted (SIGTERM), not aborted.
    const runs = [...this.active.values()];
    await Promise.all(runs.map(async (run) => {
      run.toolsAbort.abort();
      this.kill(run, "SIGTERM");
      const force = setTimeout(() => this.kill(run, "SIGKILL"), 8000);
      try { await run.done; } finally { clearTimeout(force); }
    }));
  }
}
