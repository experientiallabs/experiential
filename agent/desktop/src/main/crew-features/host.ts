import { mkdir, readFile } from "node:fs/promises";
import { join } from "node:path";
import type { HostTool } from "../../../../src/runner/host-tools.js";
import { CREW_FEATURE_ID, CREW_HANDLER_NAME, type Conversation, type CrewBot, type CrewChannel, type CrewChat, type CrewChatKind, type DesktopEvent, type DesktopModel } from "../../shared.js";
import type { ConnectorSession } from "../connector-tools.js";
import type { LocalApp } from "../local-apps.js";
import type { CrewHooks, CrewRosterStore, CrewRunPlan } from "../crew.js";
import type { RunAdditions, RunListener } from "../service.js";
import { writeJson } from "../storage.js";
import type { CrewFeature, CrewFeatureContext, CrewTool } from "./types.js";

const TOOL_NAME = /^[a-z][a-z0-9_]{1,63}$/;
const DATA_FILE = /^[a-z0-9][a-z0-9_-]{0,63}\.json$/;
/** The runner's own tools and the connectors' prefixes. A feature tool never replaces one. */
export const RESERVED_TOOL_NAMES = new Set(["read", "write", "edit", "bash", "grep", "find", "ls", "ask_user", "subagent", "todo_write", "web_search", "web_fetch",
  "host_browser", "generate_image", "edit_image", "speak", "transcribe", "generate_video"]);
const RESERVED_PREFIXES = ["experiential_", "github_", "slack_"];

/** The parts of the app the feature host needs. Injected so it can be tested without Electron. */
export interface CrewFeatureApp {
  /** `<app data>/crew`: each feature keeps its files in its own folder below it. */
  root: string;
  roster: CrewRosterStore;
  listen(listener: RunListener): void;
  emit(event: DesktopEvent): void;
  /** Registers one trusted IPC handler. */
  handle(channel: string, action: (...args: unknown[]) => unknown): void;
  send(chat: CrewChat, prompt: string): Promise<Conversation>;
  stop(conversationId: string): Promise<void>;
  /** The last catalog's models, without waiting. */
  models?(): DesktopModel[];
  localApps?(conversationId: string): Promise<LocalApp[]>;
  stopLocalApp?(conversationId: string, group: number): Promise<void>;
  transcribe?(audio: Buffer, mimeType: string): Promise<string>;
}

/** Checks a registry before anything runs: unique ids, handler names and tool names. */
export function checkFeatures(features: readonly CrewFeature[]): void {
  const ids = new Set<string>();
  for (const feature of features) {
    if (!CREW_FEATURE_ID.test(feature.id)) throw new Error(`Crew feature id "${feature.id}" must be lowercase letters and digits, with up to two hyphens.`);
    if (ids.has(feature.id)) throw new Error(`Two Crew features use the id "${feature.id}".`);
    ids.add(feature.id);
    for (const name of Object.keys(feature.handlers ?? {})) {
      if (!CREW_HANDLER_NAME.test(name)) throw new Error(`Crew feature "${feature.id}" has an invalid handler name "${name}".`);
    }
  }
}

function toolProblem(name: string): string | null {
  if (!TOOL_NAME.test(name)) return "must be lowercase letters, digits and underscores";
  if (RESERVED_TOOL_NAMES.has(name) || RESERVED_PREFIXES.some((prefix) => name.startsWith(prefix))) return "is one of exp-code's own tools";
  return null;
}

/** Runs the registered Crew features: their IPC handlers, data folders, run additions and hooks. */
export class CrewFeatureHost implements CrewHooks {
  private readonly contexts = new Map<string, CrewFeatureContext>();
  constructor(private readonly features: readonly CrewFeature[], private readonly app: CrewFeatureApp) {
    checkFeatures(features);
  }

  context(feature: CrewFeature): CrewFeatureContext {
    const existing = this.contexts.get(feature.id);
    if (existing) return existing;
    const dataDir = join(this.app.root, feature.id);
    const file = (name: string) => {
      if (!DATA_FILE.test(name)) throw new Error(`Crew feature data files are named like "items.json"; "${name}" is not.`);
      return join(dataDir, name);
    };
    const context: CrewFeatureContext = {
      id: feature.id, dataDir,
      readJson: async <T>(name: string, fallback: T) => {
        try { return JSON.parse(await readFile(file(name), "utf8")) as T; }
        catch (error) { if ((error as NodeJS.ErrnoException).code === "ENOENT") return fallback; throw error; }
      },
      writeJson: async (name, value) => {
        const path = file(name);
        await mkdir(dataDir, { recursive: true, mode: 0o700 });
        await writeJson(path, value);
      },
      roster: () => this.app.roster.roster(),
      chatFor: (id) => this.app.roster.chatFor(id),
      setExtension: (chat, value) => this.app.roster.setExtension(chat, feature.id, value),
      emit: (name, payload) => this.app.emit({ type: "crew-feature", feature: feature.id, name, payload }),
      send: (chat, prompt) => this.app.send(chat, prompt),
      stop: (conversationId) => this.app.stop(conversationId),
      model: (id) => this.app.models?.().find((entry) => entry.id === id),
      localApps: async (conversationId) => this.app.localApps?.(conversationId) ?? [],
      transcribe: async (audio, mimeType) => { if (!this.app.transcribe) throw new Error("Transcription is unavailable."); return this.app.transcribe(audio, mimeType); },
      stopLocalApp: async (conversationId, group) => { if (!this.app.stopLocalApp) throw new Error("Local apps are unavailable."); await this.app.stopLocalApp(conversationId, group); },
    };
    this.contexts.set(feature.id, context);
    return context;
  }

  /** Registers handlers, migrates extension data, listens for runs and calls each feature's onReady. */
  async start(): Promise<void> {
    for (const feature of this.features) {
      const ctx = this.context(feature);
      for (const [name, handler] of Object.entries(feature.handlers ?? {})) {
        this.app.handle(`desktop:crew-${feature.id}:${name}`, (...args) => handler(ctx, ...args));
      }
      if (feature.migrateExtension) await this.app.roster.migrateExtensions(feature.id, (value, kind) => feature.migrateExtension!(value, kind));
    }
    this.app.roster.hooks = this;
    this.app.listen({
      started: (run) => this.runEvent(run.conversationId, run.runId, (feature, event, ctx) => feature.onRunStart?.(event, ctx)),
      ended: (run) => {
        // The reply is unread until the user opens the chat.
        void this.app.roster.replied(run.conversationId).catch((error: Error) => this.report("Crew", error));
        this.runEvent(run.conversationId, run.runId, (feature, event, ctx) => feature.onRunEnd?.({ ...event, status: run.status }, ctx));
      },
      events: (run, events) => {
        const chat = this.app.roster.chatFor(run.conversationId);
        if (!chat) return;
        for (const feature of this.features) {
          try { feature.onRunEvents?.({ chat, conversationId: run.conversationId, runId: run.runId }, events, this.context(feature)); }
          catch (error) { this.report(feature.title, error as Error); }
        }
      },
      deleted: (conversationId) => this.each((feature, ctx) => feature.onConversationDeleted?.(conversationId, ctx)),
    });
    await Promise.all(this.features.map(async (feature) => {
      try { await feature.onReady?.(this.context(feature)); } catch (error) { this.report(feature.title, error as Error); }
    }));
  }

  private report(title: string, error: Error): void {
    this.app.emit({ type: "error", message: `${title}: ${error.message}` });
  }
  private each(action: (feature: CrewFeature, ctx: CrewFeatureContext) => unknown): void {
    for (const feature of this.features) {
      void Promise.resolve().then(() => action(feature, this.context(feature))).catch((error: Error) => this.report(feature.title, error));
    }
  }
  private runEvent(conversationId: string, runId: string, action: (feature: CrewFeature, event: { chat: CrewChat; conversationId: string; runId: string }, ctx: CrewFeatureContext) => unknown): void {
    const chat = this.app.roster.chatFor(conversationId);
    if (chat) this.each((feature, ctx) => action(feature, { chat, conversationId, runId }, ctx));
  }

  async removed(kind: CrewChatKind, record: CrewBot | CrewChannel): Promise<void> {
    await Promise.all(this.features.map(async (feature) => {
      try { await feature.onRemoved?.(kind, record, this.context(feature)); } catch (error) { this.report(feature.title, error as Error); }
    }));
  }

  /** The instructions and tools every feature adds to this run. */
  async extend(plan: CrewRunPlan): Promise<RunAdditions> {
    const instructions: string[] = [];
    const tools: ConnectorSession[] = [];
    const names = new Set<string>();
    for (const feature of this.features) {
      const ctx = this.context(feature);
      const text = feature.instructions?.(plan, ctx)?.trim();
      if (text) instructions.push(text);
      const offered = feature.tools?.(plan, ctx) ?? [];
      for (const tool of offered) {
        const problem = toolProblem(tool.name) ?? (names.has(tool.name) ? "is offered by two features" : null);
        if (problem) throw new Error(`${feature.title}: the tool name "${tool.name}" ${problem}.`);
        names.add(tool.name);
      }
      if (offered.length) tools.push(toolSession(feature, offered, plan));
    }
    const gates = this.features.flatMap((feature) => feature.holdTools?.(plan, this.context(feature)) ?? []);
    const gate = gates.length ? async (tool: string, signal: AbortSignal) => { for (const hold of gates) await hold(tool, signal); } : undefined;
    return { ...(instructions.length ? { instructions: instructions.join("\n\n") } : {}), ...(tools.length ? { tools } : {}), ...(gate ? { gate } : {}) };
  }
}

/** A feature's tools as one session of host tools, the shape connector tools use. */
export function toolSession(feature: CrewFeature, tools: readonly CrewTool[], plan: CrewRunPlan): ConnectorSession {
  const byName = new Map(tools.map((tool) => [tool.name, tool]));
  return {
    tools: tools.map((tool): HostTool => ({ name: tool.name, description: tool.description, schema: tool.parameters, readOnly: tool.readOnly === true })),
    close: async () => {},
    async call(name, args, signal, confirm) {
      const tool = byName.get(name);
      if (!tool) throw new Error("This tool is unavailable.");
      if (tool.approval !== "never") {
        const approved = await confirm({ provider: `crew-${feature.id}`, providerName: feature.title, account: plan.speaker.name, tool: name, arguments: args, connectionId: "crew" }, signal);
        signal.throwIfAborted();
        if (!approved) throw new Error("The user declined this tool request.");
      }
      const result = await tool.run(args, { plan, signal });
      const text = typeof result === "string" ? result : result && typeof result === "object" && typeof result.text === "string" ? result.text : null;
      if (text === null) throw new Error(`${feature.title}: the tool "${name}" returned no text.`);
      const clipped = text.length > 40_000 ? `${text.slice(0, 40_000)}\n[Output truncated]` : text;
      return typeof result === "string" ? clipped : { text: clipped, ...(result.images?.length ? { images: result.images } : {}) };
    },
  };
}
