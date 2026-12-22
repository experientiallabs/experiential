import { mkdir, readFile } from "node:fs/promises";
import { join } from "node:path";
import { boundedText } from "../connector-session.js";
import type { HostTool } from "../../../../src/runner/host-tools.js";
import type { RunMediaDefaults } from "../../../../src/runner/protocol.js";
import type { GatewayConfig } from "../../../../src/gateway/config.js";
import { checkedToolPolicy, mergeToolPolicies, type ToolPolicy } from "../../../../src/runner/tool-policy.js";
import { CREW_FEATURE_ID, CREW_HANDLER_NAME, type Conversation, type CrewBot, type CrewChannel, type CrewChat, type CrewChatKind, type DesktopEvent, type DesktopModel, type SkillRef, type Turn } from "../../shared.js";
import type { ConnectorSession } from "../connector-tools.js";
import type { LocalApp } from "../local-apps.js";
import type { ChiefTeam, CrewHooks, CrewRosterStore, CrewRunPlan } from "../crew.js";
import type { RunAdditions, RunListener } from "../service.js";
import { writeJson } from "../storage.js";
import { missingServices, type CrewAppServices } from "./services.js";
import type { CrewConnectorSession, CrewFeature, CrewFeatureContext, CrewTool, CrewWorkspace } from "./types.js";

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
  send(chat: CrewChat, prompt: string, skill?: SkillRef, options?: { model?: string; handOff?: boolean }): Promise<Conversation>;
  stop?(conversationId: string): Promise<void>;
  steer?(conversationId: string, text: string): Promise<boolean>;
  working?(conversationId: string): boolean;
  connectorSessions?(conversationId: string, signal: AbortSignal): Promise<CrewConnectorSession[]>;
  workspace?(conversationId: string): Promise<CrewWorkspace>;
  history?(conversationId: string): Promise<Turn[]>;
  /** The signed-in gateway, for host-side model calls (rooms routing, voice, images); null when signed out. */
  gateway?(): Promise<GatewayConfig | null>;
  /** A conversation's working folder. */
  workingDirectory?(conversationId: string): Promise<string>;
  newConversation?(project?: string): Promise<Conversation>;
  forkConversation?(conversationId: string): Promise<Conversation>;
  deleteConversation?(conversationId: string): Promise<void>;
  /** What features reach beyond the roster (`ctx.app`). */
  services?: CrewAppServices;
  /** The last catalog's models, without waiting. */
  models?(): DesktopModel[];
  localApps?(conversationId: string): Promise<LocalApp[]>;
  stopLocalApp?(conversationId: string, group: number): Promise<void>;
  transcribe?(audio: Buffer, mimeType: string): Promise<string>;
}


/** What features add to one run: the service's additions plus instructions per teammate, by bot id. */
export type CrewRunExtras = RunAdditions & { teammateInstructions?: Record<string, string>; teammateExcludedTools?: Record<string, string[]> };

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

export function toolProblem(name: string): string | null {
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
      send: (chat, prompt, skill, options) => options?.model || options?.handOff ? this.app.send(chat, prompt, skill, options) : skill ? this.app.send(chat, prompt, skill) : this.app.send(chat, prompt),
      runTurn: async (request) => {
        const { conversation, runId } = await this.app.roster.runTurn(request);
        return { conversationId: conversation.id, runId };
      },
      history: async (id) => this.app.history ? this.app.history(id) : [],
      stop: async (id) => { await this.app.stop?.(id); },
      steer: async (id, text) => this.app.steer ? this.app.steer(id, text) : false,
      working: (id) => this.app.working?.(id) ?? false,
      connectorSessions: async (id, signal) => this.app.connectorSessions ? this.app.connectorSessions(id, signal) : [],
      workspace: (id) => { if (!this.app.workspace) throw new Error("Conversations are unavailable."); return this.app.workspace(id); },
      gateway: async () => this.app.gateway ? this.app.gateway() : null,
      workingDirectory: (id) => { if (!this.app.workingDirectory) throw new Error("Conversations are unavailable."); return this.app.workingDirectory(id); },
      newConversation: (project) => { if (!this.app.newConversation) throw new Error("Conversations are unavailable."); return this.app.newConversation(project); },
      forkConversation: (id) => { if (!this.app.forkConversation) throw new Error("Conversations are unavailable."); return this.app.forkConversation(id); },
      deleteConversation: async (id) => { await this.app.deleteConversation?.(id); },
      saveChannel: (id, draft) => this.app.roster.saveChannel(id, draft),
      saveBot: (id, draft, origin) => this.app.roster.saveBot(id, draft, origin),
      removeBot: (id) => this.app.roster.removeBot(id),
      app: this.app.services ?? missingServices,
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
      // Delivered at once and in order (a pointer box streams the reply's text); an async handler's failure is still reported.
      events: (run, events) => {
        const chat = this.app.roster.chatFor(run.conversationId);
        if (!chat) return;
        for (const feature of this.features) {
          try { void Promise.resolve(feature.onRunEvents?.({ chat, conversationId: run.conversationId, runId: run.runId }, events, this.context(feature))).catch((error: Error) => this.report(feature.title, error)); }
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

  /** Whether a feature keeps this message instead of running it now. */
  async hold(plan: CrewRunPlan): Promise<boolean> {
    for (const feature of this.features) {
      if (await feature.holdSend?.(plan, this.context(feature))) return true;
    }
    return false;
  }
  /** Whether a feature's spend cap keeps this message waiting. */
  capped(plan: CrewRunPlan): boolean {
    return this.features.some((feature) => {
      try { return feature.capped?.(plan, this.context(feature)) === true; } catch (error) { this.report(feature.title, error as Error); return false; }
    });
  }
  /** Hands a channel message to the first feature that takes it. */
  async dispatch(channel: CrewChannel, prompt: string, skill?: SkillRef, thread?: string, mode?: "queue" | "steer"): Promise<boolean | "steered"> {
    for (const feature of this.features) {
      const taken = feature.dispatch ? await feature.dispatch({ channel, prompt, ...(skill ? { skill } : {}), ...(thread ? { thread } : {}), ...(mode ? { mode } : {}) }, this.context(feature)) : false;
      if (taken) return taken;
    }
    return false;
  }
  chiefTeam(chief: CrewBot, bots: readonly CrewBot[]): ChiefTeam | null {
    for (const feature of this.features) {
      const team = feature.chiefTeam?.(chief, bots, this.context(feature));
      if (team) return team;
    }
    return null;
  }
  owner(conversationId: string): CrewChat | null {
    for (const feature of this.features) {
      const chat = feature.owner?.(conversationId, this.context(feature));
      if (chat) return chat;
    }
    return null;
  }

  /** The instructions, recalled context, teammate instructions, tools, tool policy, media and model every feature adds to this run. */
  async extend(plan: CrewRunPlan): Promise<CrewRunExtras> {
    const instructions: string[] = [];
    const rules: string[] = [];
    const context: string[] = [];
    const teammates: Record<string, string[]> = {};
    const withheld: Record<string, string[]> = {};
    const tools: ConnectorSession[] = [];
    const names = new Set<string>();
    const policies: ToolPolicy[] = [];
    let media: RunMediaDefaults | undefined;
    let model: string | undefined;
    for (const feature of this.features) {
      const ctx = this.context(feature);
      model = await feature.model?.(plan, ctx) ?? model;
      const defaults = await feature.media?.(plan, ctx);
      if (defaults) media = { ...media, ...defaults };
      const text = (await feature.instructions?.(plan, ctx))?.trim();
      if (text) instructions.push(text);
      const rule = (await feature.rules?.(plan, ctx))?.trim();
      if (rule) rules.push(rule);
      const recalled = (await feature.context?.(plan, ctx))?.trim();
      if (recalled) context.push(recalled);
      for (const teammate of plan.teammates) {
        const extra = (await feature.teammateInstructions?.(plan, teammate, ctx))?.trim();
        if (extra) (teammates[teammate.id] ??= []).push(extra);
        for (const name of feature.teammateExcludedTools?.(plan, teammate, ctx) ?? []) (withheld[teammate.id] ??= []).push(name);
      }
      const offered = feature.tools?.(plan, ctx) ?? [];
      for (const tool of offered) {
        const problem = toolProblem(tool.name) ?? (names.has(tool.name) ? "is offered by two features" : null);
        if (problem) throw new Error(`${feature.title}: the tool name "${tool.name}" ${problem}.`);
        names.add(tool.name);
      }
      if (offered.length) tools.push(toolSession(feature, offered, plan));
      const policy = feature.toolPolicy?.(plan, ctx);
      if (policy) {
        try { policies.push(checkedToolPolicy(policy)); }
        catch (error) { throw new Error(`${feature.title}: ${(error as Error).message}`); }
      }
    }
    const toolPolicy = mergeToolPolicies(policies);
    const teammateInstructions = Object.fromEntries(Object.entries(teammates).map(([id, parts]) => [id, parts.join("\n\n")]));
    // Features that hold this run's tool calls (the user took the screen from the bot) run before each call.
    const gates = this.features.flatMap((feature) => feature.holdTools?.(plan, this.context(feature)) ?? []);
    const gate = gates.length ? async (tool: string, signal: AbortSignal) => { for (const hold of gates) await hold(tool, signal); } : undefined;
    return {
      ...(instructions.length ? { instructions: instructions.join("\n\n") } : {}),
      ...(rules.length ? { rules: rules.join("\n\n") } : {}),
      ...(context.length ? { context: context.join("\n\n") } : {}),
      ...(Object.keys(teammateInstructions).length ? { teammateInstructions } : {}),
      ...(Object.keys(withheld).length ? { teammateExcludedTools: withheld } : {}),
      ...(tools.length ? { tools } : {}),
      ...(toolPolicy ? { toolPolicy } : {}), ...(media ? { media } : {}), ...(model ? { model } : {}),
      ...(gate ? { gate } : {}),
    };
  }
}

/** A feature's tools as one session of host tools, the shape connector tools use. */
export function toolSession(feature: CrewFeature, tools: readonly CrewTool[], plan: CrewRunPlan): ConnectorSession {
  const byName = new Map(tools.map((tool) => [tool.name, tool]));
  return {
    tools: tools.map((tool): HostTool => ({ name: tool.name, description: tool.description, schema: tool.parameters, readOnly: tool.readOnly === true })),
    close: async () => {},
    async call(name, args, signal, confirm, context) {
      const tool = byName.get(name);
      if (!tool) throw new Error("This tool is unavailable.");
      const approval = typeof tool.approval === "function" ? tool.approval(args) : tool.approval ?? "first-use";
      if (approval !== "never") {
        const approved = await confirm({ provider: `crew-${feature.id}`, providerName: feature.title, account: plan.speaker.name, tool: name, arguments: args, connectionId: "crew",
          ...(approval === "outbound" || approval === "destructive" || approval === "app-settings" ? { sensitive: approval } : {}) }, signal);
        signal.throwIfAborted();
        if (!approved && tool.declined) return tool.declined(args);
        if (!approved) throw new Error("The user declined this tool request.");
      }
      const result = await tool.run(args, { plan, signal });
      const text = typeof result === "string" ? result : result && typeof result === "object" && typeof result.text === "string" ? result.text : null;
      if (text === null) throw new Error(`${feature.title}: the tool "${name}" returned no text.`);
      // A long answer is kept for tool_result_read; the model gets the start and how to read on.
      const clipped = await boundedText(text, 40_000, `${feature.id}-${name}`, context);
      return typeof result === "string" ? clipped : { text: clipped, ...(result.images?.length ? { images: result.images } : {}) };
    },
  };
}
