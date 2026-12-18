import type { RunEndStatus } from "../../../../src/runner/protocol.js";
import type { Conversation, CrewBot, CrewChannel, CrewChat, CrewChatKind, CrewRoster, RunSlots, Turn } from "../../shared.js";
import type { CrewRunPlan } from "../crew.js";
import type { DesktopSkills } from "../skills.js";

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
  /** The app's services a feature may reach (files, skills, the gateway, native dialogs). */
  readonly app: CrewAppServices;
}

/** The gateway a feature calls with the signed-in user's own key: `baseUrl` ends in `/v1`. */
export interface CrewGateway { baseUrl: string; apiKey: string }

/**
 * App services shared by every feature. Kept narrow and injected, so features stay testable
 * without Electron; tests pass fakes.
 */
export interface CrewAppServices {
  /** The folder a conversation's runs work in (a bot's private folder, or a channel's). */
  workingDirectory(conversationId: string): Promise<string>;
  /** The signed-in gateway, or null when the user is signed out. */
  gateway(): Promise<CrewGateway | null>;
  /** The skill libraries (per conversation, app-wide and built in). */
  skills: Pick<DesktopSkills, "list" | "read" | "save" | "remove" | "excludeAppSkills">;
  /** Shows a file or folder in the system file manager. */
  reveal(path: string): Promise<void>;
  /** Opens a file with its default app (a PDF in the system viewer, for example). */
  openPath(path: string): Promise<void>;
  /** Native open dialog; [] when cancelled. */
  pickFiles(options: { title: string; filters?: { name: string; extensions: string[] }[]; folders?: boolean; multiple?: boolean }): Promise<string[]>;
  /** Native save dialog; null when cancelled. */
  pickSaveTarget(options: { title: string; defaultName: string }): Promise<string | null>;
  /** A yes/no question in a native dialog; destructive actions confirm here. */
  confirm(message: string, detail: string, action: string): Promise<boolean>;
  /** A conversation's saved turns (bounded like the window's history), to read how a run ended. */
  history?(conversationId: string): Promise<Turn[]>;
  /** The app's run slots: running and waiting conversations, and how many may run at once. */
  runSlots?(): RunSlots;
  /** Whether a conversation is running, starting or waiting for a slot. */
  isWorking?(conversationId: string): boolean;
  /** Stops a conversation's run (an unattended run past its limits, for example). */
  stop?(conversationId: string): Promise<void>;
  /** Local transcript search (Package 2's index); absent until it lands. */
  search?(query: string, options: { botId?: string; limit?: number }): Promise<{ conversationId: string; turnIndex: number; snippet: string }[]>;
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
  instructions?(plan: CrewRunPlan, ctx: CrewFeatureContext): string | undefined | Promise<string | undefined>;
  /**
   * Context recalled for this message (relevant memory, for example), placed before the user's
   * message in the model's input for this turn only. The system prompt stays byte-stable.
   */
  context?(plan: CrewRunPlan, ctx: CrewFeatureContext): string | undefined | Promise<string | undefined>;
  /** Text added to a teammate's instructions when the answering bot can delegate to it. */
  teammateInstructions?(plan: CrewRunPlan, teammate: CrewBot, ctx: CrewFeatureContext): string | undefined | Promise<string | undefined>;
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
