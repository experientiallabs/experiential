import { spawn, type ChildProcess } from "node:child_process";
import { randomUUID } from "node:crypto";
import { appendFile, mkdir, rm, stat } from "node:fs/promises";
import { dirname, join } from "node:path";
import type { SavedCredentials } from "../../../src/auth/credentials.js";
import { PlatformClient, platformOrigin, redactKeys } from "../../../src/platform/client.js";
import { platformToolsEnabled } from "../../../src/platform/settings.js";
import { fetchGatewayModels } from "../../../src/gateway/models.js";
import type { RunAgent, RunEvent } from "../../../src/runner/protocol.js";
import type { RunInput } from "../../../src/runner/runner.js";
import type { Conversation, ConversationTarget, DesktopEvent, DesktopState, SkillRef } from "../shared.js";
import { DesktopSkills } from "./skills.js";
import { EventTail } from "./event-tail.js";
import { desktopGateway } from "./connection.js";
import { AccountCredits, readAccountUsage } from "./account-usage.js";
import { DesktopModelCache } from "./model-cache.js";
import type { DesktopConnectors } from "./connectors.js";
import { serveDesktopTools, type ConnectorSession } from "./connector-tools.js";
import { ToolApprovals } from "./tool-approvals.js";
import type { HostBrowserAccess } from "./host-browser-access.js";
import { runEnding, waitForPreviousRunner } from "./recovery.js";
import { checkedText, ConversationStore, writeJson } from "./storage.js";

/** Give tools an ordinary local environment without inheriting unrelated application secrets. */
export function runnerEnvironment(env: NodeJS.ProcessEnv, key: string): NodeJS.ProcessEnv {
  const result: NodeJS.ProcessEnv = { ELECTRON_RUN_AS_NODE: "1", AGENT_GATEWAY_KEY: key, DO_NOT_TRACK: "1" };
  for (const name of ["PATH", "HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "TMPDIR", "TMP", "TEMP", "SYSTEMROOT", "WINDIR", "EXP_CODE_HOME"]) {
    if (env[name] !== undefined) result[name] = env[name];
  }
  return result;
}
const BROWSER_INSTRUCTIONS = "Use only the host_browser tool for this chat's Chrome tab group. List and select shared tabs, or open a background tab in the group. If a relevant tab is missing, the user can drag it into this chat's group. If the tool is absent, the user can enable Browser access in Settings and send another message. Honor a declined or ended browser session, including when using shell commands.";
/** What a host adds to one run: standing instructions ahead of the app's own, and agents it may delegate to. */
export interface RunAdditions { instructions?: string; agents?: RunAgent[] }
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
  done: Promise<void>;
}
export class DesktopService {
  readonly skills: DesktopSkills;
  private active: ActiveRun | null = null;
  private starting: Promise<void> | null = null;
  private closed = false;
  private recoveryProblem: string | null = null;
  private readonly credits = new AccountCredits();
  private readonly catalog: DesktopModelCache;
  readonly approvals = new ToolApprovals(() => this.emit({ type: "tool-review" }));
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
  }
  activeState(): DesktopState["active"] {
    return this.active ? { conversationId: this.active.conversationId, runId: this.active.runId } : null;
  }
  isBusy(): boolean { return this.active !== null || this.starting !== null; }
  private readonly changing = new Set<string>();
  changeConversation(id: string, change: "fork" | "refresh-connectors"): Promise<Conversation>;
  changeConversation(id: string, change: "archive" | "restore" | "delete"): Promise<void>;
  async changeConversation(id: string, change: "fork" | "refresh-connectors" | "archive" | "restore" | "delete"): Promise<Conversation | void> {
    const thread = this.store.get(id);
    if (this.starting || this.active?.conversationId === id || this.changing.has(id)) {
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
  async accountUsage() {
    return readAccountUsage(await this.gateway(), this.credits);
  }
  async state(refreshConnection = false): Promise<DesktopState> {
    const state: DesktopState = { projects: [], conversations: [], active: null, browserChats: [], account: null, connected: false, models: [], promotionStatus: "loading", problem: this.recoveryProblem };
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
      if (!loginRead) { this.catalog.reset(); this.credits.clear(); this.workspaceLookup = undefined; }
      state.problem = (error as Error).message.replace(" Check EXP_API_KEY, or run `exp-code login` to save a new key.", " Sign in with Experiential again.");
    }
    // Local work may change while the gateway is responding.
    state.projects = [...this.store.projects];
    state.conversations = this.store.savedConversations;
    state.active = this.activeState();
    state.browserChats = this.browser?.activeChats ?? [];
    return state;
  }
  async send(target: ConversationTarget, message: string, model: string, skill?: SkillRef, additions?: RunAdditions): Promise<Conversation> {
    if (this.closed) throw new Error("The app is closing.");
    if (this.active || this.starting) throw new Error("Stop the current run before starting another.");
    let started!: () => void;
    this.starting = new Promise((resolve) => { started = resolve; });
    let created: Conversation | undefined;
    const toolsAbort = new AbortController();
    let sessions: ConnectorSession[] = [];
    try {
      if (typeof message !== "string") throw new Error("Invalid message.");
      const prompt = skill === undefined ? message : `/skill:${skill?.name}${message.trim() ? ` ${message.trim()}` : ""}`;
      checkedText(prompt, 100_000, "Message");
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
        const unavailable: string[] = [];
        sessions = await this.connectors.sessions(connectors, toolsAbort.signal, name => unavailable.push(name));
        if (unavailable.length) {
          const names = unavailable.sort();
          const list = names.length > 1 ? `${names.slice(0, -1).join(", ")} and ${names.at(-1)}` : names[0];
          this.emit({ type: "error", message: `Continuing without ${list} for this turn. Check Settings → Connectors.` });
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
      for (const previous of conversation.runs) await waitForPreviousRunner(this.store.runDirectory(id, previous), previous);
      const workspace = await this.store.workingDirectory(id);
      if (!(await stat(workspace)).isDirectory()) throw new Error("The workspace folder is no longer available.");
      const runId = randomUUID();
      const directory = this.store.runDirectory(id, runId);
      await mkdir(directory, { recursive: true, mode: 0o700 });
      const spec: RunInput = { runId, sessionId: id, model, prompt, attachments: [], vision: selected.vision === true, reasoningEffort: null, webSearch: true, gatewayBaseUrl: gateway.baseUrl, callbackUrl: null, eventsUrl: null, restored: false,
        instructions: additions?.instructions ? `${additions.instructions}\n\n${BROWSER_INSTRUCTIONS}` : BROWSER_INSTRUCTIONS,
        ...(additions?.agents?.length ? { agents: additions.agents } : {}),
      };
      const previous = { title: conversation.title, updatedAt: conversation.updatedAt };
      let child: ChildProcess;
      try {
        const skills = await this.skills.forRun(id, directory, skill);
        await writeJson(join(directory, "run.json"), spec);
        conversation.runs.push(runId);
        if (conversation.title === "New conversation") conversation.title = prompt.trim().replace(/\s+/g, " ").slice(0, 80);
        conversation.updatedAt = Date.now();
        await this.store.save();
        if (this.closed) throw new Error("The app is closing.");
        const env = runnerEnvironment(this.env, gateway.apiKey);
        if (this.browser?.enabled) env.EXP_CODE_DESKTOP_BROWSER = "1";
        const args = [this.runner, runId, "--session-dir", this.store.directory(id), "--work-dir", workspace];
        if (platformToolsEnabled(this.env)) args.push("--platform-tools");
        for (const path of skills) args.push("--skill", path);
        child = spawn(this.executable, args, {
          cwd: workspace, env, detached: true, stdio: ["ignore", "ignore", "ignore", "ipc"],
        });
      } catch (error) {
        conversation.runs = conversation.runs.filter((entry) => entry !== runId);
        Object.assign(conversation, previous);
        await this.store.save();
        await rm(directory, { recursive: true, force: true });
        throw error;
      }
      let done!: () => void;
      const run: ActiveRun = { toolsAbort, conversationId: id, runId, index: conversation.runs.length - 1, child, directory, tail: new EventTail(join(directory, "events.jsonl")), poll: Promise.resolve(), timer: setInterval(() => this.poll(run), 100), done: new Promise((resolve) => { done = resolve; }) };
      serveDesktopTools(child, sessions, workspace, (request, signal) => this.approvals.confirm(conversation, request, signal), toolsAbort.signal);
      this.active = run;
      if (this.browser?.enabled) child.on("message", (message) => this.browserRequest(run, message));
      child.once("disconnect", () => run.toolsAbort.abort());
      this.emit({ type: "state", active: this.activeState() });
      child.once("error", () => this.emit({ type: "error", message: "exp-code could not start. Rebuild the desktop app and try again." }));
      child.once("close", () => {
        toolsAbort.abort();
        void this.finish(run).catch((error: Error) => this.emit({ type: "error", message: error.message })).finally(done);
      });
      return conversation;
    } catch (error) {
      toolsAbort.abort();
      await Promise.allSettled(sessions.map(session => session.close()));
      if (created && !created.runs.length) await this.store.deleteConversation(created.id);
      throw error;
    } finally { this.starting = null; started(); }
  }
  private browserRequest(run: ActiveRun, value: unknown): void {
    if (!this.browser || this.active !== run || !value || typeof value !== "object"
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
      if (events.length) this.emit({ type: "events", conversationId: run.conversationId, runId: run.runId, index: run.index, events });
    }).catch((error: Error) => {
      this.emit({ type: "error", message: error.message });
      this.kill(run, "SIGTERM");
    });
    return run.poll;
  }
  private kill(run: ActiveRun, signal: NodeJS.Signals): void {
    if (!run.child.pid) return;
    try {
      process.kill(-run.child.pid, signal);
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== "ESRCH") this.emit({ type: "error", message: "Could not stop the agent process. Check the running command before retrying." });
    }
  }
  private async finish(run: ActiveRun): Promise<void> {
    run.toolsAbort.abort();
    clearInterval(run.timer);
    clearTimeout(run.stopTimer);
    this.kill(run, "SIGKILL");
    try {
      await this.poll(run);
      if (!run.tail.ended) {
        const event: RunEvent = { seq: run.tail.lastSeq + 1, ts: Date.now(), type: "run_end", status: "interrupted", turns: 0, costUsd: 0, durationMs: 0 };
        await appendFile(join(run.directory, "events.jsonl"), `\n${JSON.stringify(event)}\n`, { mode: 0o600 });
        this.emit({ type: "events", conversationId: run.conversationId, runId: run.runId, index: run.index, events: [event] });
      }
    } finally {
      if (this.active === run) this.active = null;
      this.credits.clear();
      this.emit({ type: "state", active: this.activeState() });
    }
  }
  async stop(): Promise<void> {
    const run = this.active;
    if (!run || run.stopTimer) return;
    run.toolsAbort.abort();
    run.stopTimer = setTimeout(() => {
      this.kill(run, "SIGTERM");
      run.stopTimer = setTimeout(() => this.kill(run, "SIGKILL"), 1500);
    }, 8000);
    try {
      await appendFile(join(run.directory, "inbox.jsonl"), `${JSON.stringify({ type: "stop", requestId: randomUUID() })}\n`, { mode: 0o600 });
    } catch {
      this.kill(run, "SIGTERM");
    }
  }
  async close(): Promise<void> {
    this.closed = true;
    this.approvals.clear();
    this.credits.clear();
    await Promise.all([this.catalog.close(), this.starting, this.browser?.close()]);
    const run = this.active;
    if (!run) return;
    await this.stop();
    await run.done;
  }
}
