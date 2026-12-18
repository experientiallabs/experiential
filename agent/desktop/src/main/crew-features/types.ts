import type { RunEndStatus, RunEvent } from "../../../../src/runner/protocol.js";
import type { Conversation, CrewBot, CrewChannel, CrewChat, CrewChatKind, CrewRoster, DesktopModel } from "../../shared.js";
import type { CrewRunPlan } from "../crew.js";
import type { LocalApp } from "../local-apps.js";

export type { CrewRunPlan };

/** What a feature's host module can reach. One context per feature, made by the feature host. */
export interface CrewFeatureContext {
  /** The feature's id, as registered. */
  readonly id: string;
  /** `<app data>/crew/<feature id>/`, private to the user. Created on first write. */
  readonly dataDir: string;
  /** Reads `<dataDir>/<file>` as JSON, or `fallback` when the file does not exist yet. */
  readJson<T>(file: string, fallback: T): Promise<T>;
  /** Writes `<dataDir>/<file>` atomically, readable only by the user. */
  writeJson(file: string, value: unknown): Promise<void>;
  roster(): CrewRoster;
  /** The bot or channel a conversation belongs to. */
  chatFor(conversationId: string): CrewChat | null;
  /** Saves this feature's data on a bot or channel: `extensions[<feature id>]`. Undefined removes it. */
  setExtension(chat: CrewChat, value: unknown): Promise<void>;
  /** Sends an event to the feature's renderer module (`useCrewFeatureEvent`). */
  emit(name: string, payload?: unknown): void;
  /** Sends a message to a bot or channel as if the user typed it (a trigger, for example). */
  send(chat: CrewChat, prompt: string): Promise<Conversation>;
  /** Stops a conversation's run (or withdraws its queued start); it ends as stopped. */
  stop(conversationId: string): Promise<void>;
  /** A model of the last catalog read (its capabilities, such as `vision`), or undefined when unknown. */
  model(id: string): DesktopModel | undefined;
  /** Servers a conversation's shell commands started that still listen (local apps), and stopping one. */
  localApps(conversationId: string): Promise<LocalApp[]>;
  stopLocalApp(conversationId: string, group: number): Promise<void>;
  /** Speech to text through the signed-in gateway (its own transcription model). */
  transcribe(audio: Buffer, mimeType: string): Promise<string>;
}

/** One run of a bot or channel, as lifecycle hooks see it. */
export interface CrewRunEvent { chat: CrewChat; conversationId: string; runId: string }

/**
 * A tool the bots can call, served by the feature's host module over the run's IPC pipe. Subagents
 * (teammates a lead delegates to) get it too.
 */
export interface CrewTool {
  /** Lowercase letters, digits and underscores; unique across features and the runner's own tools. */
  name: string;
  /** What the model reads to decide when to call it. */
  description: string;
  /** JSON Schema of the arguments object. */
  parameters: Record<string, unknown>;
  readOnly?: boolean;
  /**
   * `first-use` (the default): the user approves the first call in each chat, like a connector tool.
   * `never`: no approval, for tools that only read or change Crew's own data.
   */
  approval?: "first-use" | "never";
  /** The tool's text result, or text with pictures for the model to see. A thrown error becomes the tool's error. */
  run(args: Record<string, unknown>, call: { plan: CrewRunPlan; signal: AbortSignal }): Promise<string | CrewToolResult> | string | CrewToolResult;
}

/** A tool result with pictures (a screenshot, for example), which the model sees after the text. At most four. */
export interface CrewToolResult { text: string; images?: { data: string; mimeType: "image/png" | "image/jpeg" }[] }

/** Handlers typed by a feature's API interface; arguments arrive from the renderer unchecked, so they are `unknown`. */
export type CrewHandlers<Api> = {
  [K in keyof Api]: Api[K] extends (...args: infer A) => Promise<infer R>
    ? (ctx: CrewFeatureContext, ...args: { [I in keyof A]: unknown }) => R | Promise<R>
    : never;
};
export type CrewHandler = (ctx: CrewFeatureContext, ...args: unknown[]) => unknown;

/** A Crew feature's host module. List it once in `crew-features/index.ts`. */
export interface CrewFeature {
  /** Names its IPC channels (`desktop:crew-<id>:<handler>`), its data folder and its extensions key. */
  id: string;
  /** Shown on approvals of its tools and in errors. */
  title: string;
  /** Renderer-callable actions, by name. */
  handlers?: Record<string, CrewHandler>;
  /** Tools this run's bots may call. */
  tools?(plan: CrewRunPlan, ctx: CrewFeatureContext): CrewTool[];
  /**
   * Holds this run's tool calls (every tool, the runner's own included) until the promise resolves:
   * for example while the user has taken the screen from the bot. Called before each call.
   */
  holdTools?(plan: CrewRunPlan, ctx: CrewFeatureContext): ((tool: string, signal: AbortSignal) => Promise<void>) | undefined;
  /** Standing instructions added to this run, after the bot's own. */
  instructions?(plan: CrewRunPlan, ctx: CrewFeatureContext): string | undefined;
  /** Rewrites this feature's extension data at startup when its format changed; return it unchanged otherwise. */
  migrateExtension?(value: unknown, kind: CrewChatKind): unknown;
  onReady?(ctx: CrewFeatureContext): void | Promise<void>;
  onRunStart?(run: CrewRunEvent, ctx: CrewFeatureContext): void | Promise<void>;
  onRunEnd?(run: CrewRunEvent & { status: RunEndStatus }, ctx: CrewFeatureContext): void | Promise<void>;
  /** A run's new events as they arrive (its reply's text deltas, tool calls). Keep it cheap. */
  onRunEvents?(run: CrewRunEvent, events: RunEvent[], ctx: CrewFeatureContext): void;
  /** A bot or channel was removed; its conversation is already gone. */
  onRemoved?(kind: CrewChatKind, record: CrewBot | CrewChannel, ctx: CrewFeatureContext): void | Promise<void>;
  /** Any conversation was deleted, Crew's or not. */
  onConversationDeleted?(conversationId: string, ctx: CrewFeatureContext): void | Promise<void>;
}

/** Declares a feature with handlers checked against its renderer-facing API interface. */
export function defineCrewFeature<Api = Record<string, never>>(feature: Omit<CrewFeature, "handlers"> & { handlers?: CrewHandlers<Api> }): CrewFeature {
  return feature as CrewFeature;
}
