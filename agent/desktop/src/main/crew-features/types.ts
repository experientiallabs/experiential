import type { RunEndStatus } from "../../../../src/runner/protocol.js";
import type { Conversation, CrewBot, CrewChannel, CrewChat, CrewChatKind, CrewInboxItem, CrewRoster, CrewSearchResult, DesktopModel } from "../../shared.js";
import type { CrewRunPlan } from "../crew.js";

export type { CrewRunPlan };

/** App services every feature may use: search, threads, models and the inbox. */
export interface CrewAppServices {
  /** Searches message text of every conversation (or one); see `CrewApi.search`. */
  search(query: string, options?: { limit?: number; conversationId?: string }): Promise<CrewSearchResult>;
  /** Renames a conversation (a bot's thread or a channel). */
  renameConversation(conversationId: string, title: string): Promise<void>;
  /** Makes a thread its bot's main conversation. */
  setMainThread(chat: CrewChat): Promise<void>;
  /** A new thread with a bot, in its working folder. */
  newThread(botId: string): Promise<CrewChat>;
  /** Waits for the conversation's current run (or the next one to start) to end; its final answer text. */
  waitForRun(conversationId: string, signal?: AbortSignal): Promise<{ status: string; text: string }>;
  /** The gateway's models for this account. */
  models(): Promise<DesktopModel[]>;
  /** Puts an item in the user's inbox. */
  postInbox(item: Pick<CrewInboxItem, "kind" | "chat" | "conversationId" | "botId" | "headline" | "text"> & { options?: string[] }): Promise<CrewInboxItem>;
}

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
  readonly app: CrewAppServices;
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
  /** The tool's text result. A thrown error becomes the tool's error. */
  run(args: Record<string, unknown>, call: { plan: CrewRunPlan; signal: AbortSignal }): Promise<string> | string;
}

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
  /** Standing instructions added to this run, after the bot's own. */
  instructions?(plan: CrewRunPlan, ctx: CrewFeatureContext): string | undefined;
  /** Rewrites this feature's extension data at startup when its format changed; return it unchanged otherwise. */
  migrateExtension?(value: unknown, kind: CrewChatKind): unknown;
  onReady?(ctx: CrewFeatureContext): void | Promise<void>;
  onRunStart?(run: CrewRunEvent, ctx: CrewFeatureContext): void | Promise<void>;
  onRunEnd?(run: CrewRunEvent & { status: RunEndStatus }, ctx: CrewFeatureContext): void | Promise<void>;
  /** A bot or channel was removed; its conversation is already gone. */
  onRemoved?(kind: CrewChatKind, record: CrewBot | CrewChannel, ctx: CrewFeatureContext): void | Promise<void>;
  /** Any conversation was deleted, Crew's or not. */
  onConversationDeleted?(conversationId: string, ctx: CrewFeatureContext): void | Promise<void>;
}

/** Declares a feature with handlers checked against its renderer-facing API interface. */
export function defineCrewFeature<Api = Record<string, never>>(feature: Omit<CrewFeature, "handlers"> & { handlers?: CrewHandlers<Api> }): CrewFeature {
  return feature as CrewFeature;
}
