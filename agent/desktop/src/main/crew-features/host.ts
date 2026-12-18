import { mkdir, readFile } from "node:fs/promises";
import { join } from "node:path";
import type { HostTool } from "../../../../src/runner/host-tools.js";
import { CREW_FEATURE_ID, CREW_HANDLER_NAME, type Conversation, type CrewBot, type CrewChannel, type CrewChat, type CrewChatKind, type DesktopEvent } from "../../shared.js";
import type { ConnectorSession } from "../connector-tools.js";
import type { CrewHooks, CrewRosterStore, CrewRunPlan } from "../crew.js";
import type { RunAdditions, RunListener } from "../service.js";
import { writeJson } from "../storage.js";
import type { CrewAppServices, CrewFeature, CrewFeatureContext, CrewTool } from "./types.js";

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
  /** Services features may reach; tests that do not use them may leave them out. */
  services?: CrewAppServices;
}

const unavailable = (name: string) => () => Promise.reject(new Error(`${name} is not available here.`));
/** Stand-ins for a host started without app services (unit tests of other features). */
const NO_SERVICES: CrewAppServices = {
  workingDirectory: unavailable("The working folder"), gateway: async () => null,
  skills: { list: unavailable("Skills"), read: unavailable("Skills"), save: unavailable("Skills"), remove: unavailable("Skills"), excludeAppSkills: () => {} },
  reveal: unavailable("Show in folder"), openPath: unavailable("Open"), pickFiles: async () => [], pickSaveTarget: async () => null, confirm: async () => false,
};

/** What features add to one run: the service's additions plus instructions per teammate, by bot id. */
export type CrewRunExtras = RunAdditions & { teammateInstructions?: Record<string, string> };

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
      app: this.app.services ?? NO_SERVICES,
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

  /** The instructions, recalled context, teammate instructions and tools every feature adds to this run. */
  async extend(plan: CrewRunPlan): Promise<CrewRunExtras> {
    const instructions: string[] = [];
    const context: string[] = [];
    const teammates: Record<string, string[]> = {};
    const tools: ConnectorSession[] = [];
    const names = new Set<string>();
    for (const feature of this.features) {
      const ctx = this.context(feature);
      const text = (await feature.instructions?.(plan, ctx))?.trim();
      if (text) instructions.push(text);
      const recalled = (await feature.context?.(plan, ctx))?.trim();
      if (recalled) context.push(recalled);
      for (const teammate of plan.teammates) {
        const extra = (await feature.teammateInstructions?.(plan, teammate, ctx))?.trim();
        if (extra) (teammates[teammate.id] ??= []).push(extra);
      }
      const offered = feature.tools?.(plan, ctx) ?? [];
      for (const tool of offered) {
        const problem = toolProblem(tool.name) ?? (names.has(tool.name) ? "is offered by two features" : null);
        if (problem) throw new Error(`${feature.title}: the tool name "${tool.name}" ${problem}.`);
        names.add(tool.name);
      }
      if (offered.length) tools.push(toolSession(feature, offered, plan));
    }
    const teammateInstructions = Object.fromEntries(Object.entries(teammates).map(([id, parts]) => [id, parts.join("\n\n")]));
    return {
      ...(instructions.length ? { instructions: instructions.join("\n\n") } : {}),
      ...(context.length ? { context: context.join("\n\n") } : {}),
      ...(Object.keys(teammateInstructions).length ? { teammateInstructions } : {}),
      ...(tools.length ? { tools } : {}),
    };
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
      if (typeof result !== "string") throw new Error(`${feature.title}: the tool "${name}" returned no text.`);
      return result.length > 40_000 ? `${result.slice(0, 40_000)}\n[Output truncated]` : result;
    },
  };
}
