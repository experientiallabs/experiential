import type { RunEndStatus, RunEvent, RunMediaDefaults, ToolPolicy } from "../../../../src/runner/protocol.js";
import type { GatewayConfig } from "../../../../src/gateway/config.js";
import type { ConnectorSession } from "../connector-tools.js";
import type { Conversation, CrewBot, CrewBotDraft, CrewChannel, CrewChannelDraft, CrewChat, CrewChatKind, CrewRoster, DesktopModel, SkillRef, Turn } from "../../shared.js";
import type { ChiefTeam, CrewRunPlan, CrewTurnRequest } from "../crew.js";
import type { CrewAppServices } from "./services.js";
import type { LocalApp } from "../local-apps.js";

export type { CrewRunPlan, CrewTurnRequest, ToolPolicy };
/** What a host-side model call needs from the gateway: its OpenAI-compatible root, the key and the headers every call carries. */
export interface CrewGateway { baseUrl: string; apiKey: string; headers?: Readonly<Record<string, string>> }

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
  /** Sends a message to a bot or channel as if the user typed it (a trigger, for example); `model` answers instead of the bot's own. */
  send(chat: CrewChat, prompt: string, skill?: SkillRef, options?: { model?: string; handOff?: boolean }): Promise<Conversation>;
  /** Starts one member's turn in a channel with its own instructions (a feature that runs rounds). */
  runTurn(request: CrewTurnRequest): Promise<{ conversationId: string; runId: string }>;
  /** A conversation's turns, as the transcript shows them. */
  history(conversationId: string): Promise<Turn[]>;
  /** Stops a conversation's run, or withdraws it while it waits for a run slot. */
  stop(conversationId: string): Promise<void>;
  /** Hands text to a conversation's running turn (the runner's inbox); false when nothing runs there or the run ended without taking it. */
  steer(conversationId: string, text: string): Promise<boolean>;
  /** Whether a conversation is running, starting or waiting for a run slot. */
  working(conversationId: string): boolean;
  /** The signed-in gateway (root, key, trace headers), or null before sign-in. Models are reached only through it. */
  gateway(): Promise<GatewayConfig | null>;
  /** A conversation's working folder (the bot's or channel's files). */
  workingDirectory(conversationId: string): Promise<string>;
  /** A new conversation (in a project folder, or a private one), for a feature that keeps threads. */
  newConversation(project?: string): Promise<Conversation>;
  /** A copy of a conversation with its turns so far. */
  forkConversation(conversationId: string): Promise<Conversation>;
  deleteConversation(conversationId: string): Promise<void>;
  /** Creates (id null) or changes a channel, with the roster's own checks. */
  saveChannel(id: string | null, draft: CrewChannelDraft): Promise<CrewChannel>;
  /** Creates (id null) or changes a bot, with the roster's own checks. */
  /** `origin` says who made the change, for the bot's History: the person in the app unless given. */
  saveBot(id: string | null, draft: CrewBotDraft, origin?: import("../../shared.js").CrewChangeOrigin): Promise<CrewBot>;
  /** Removes a bot after the user confirms in the app's dialog; false when they decline. */
  removeBot(id: string): Promise<boolean>;
  /**
   * Opens the connectors a conversation may use, one session each. The caller closes them.
   * A connector that cannot open is left out.
   */
  connectorSessions(conversationId: string, signal: AbortSignal): Promise<CrewConnectorSession[]>;
  /** Where a conversation works: its folder, whether the app owns it (a private folder), and its last activity. */
  workspace(conversationId: string): Promise<CrewWorkspace>;
  /** A model of the last catalog read (its capabilities, such as `vision`), or undefined when unknown. */
  model(id: string): DesktopModel | undefined;
  /** Servers a conversation's shell commands started that still listen (local apps), and stopping one. */
  localApps(conversationId: string): Promise<LocalApp[]>;
  stopLocalApp(conversationId: string, group: number): Promise<void>;
  /** Speech to text through the signed-in gateway (its own transcription model). */
  transcribe(audio: Buffer, mimeType: string): Promise<string>;
  /** The app beyond the roster: skills, connectors, models, history, runs and dialogs (`services.ts`). */
  readonly app: CrewAppServices;
}

export interface CrewWorkspace { path: string; private: boolean; updatedAt: number }

/** One connector's tools, opened for a feature (an app-event poll, for example). */
export interface CrewConnectorSession {
  id: string; name: string; session: ConnectorSession;
  /** Which signed-in account of the connector this session is, when the host knows it (a connector can hold several). */
  account?: { connectionId: string; label: string };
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
   * `outbound`: the user approves every call (allow once or deny), for a tool that can send data off
   * this computer; no level or grant skips it.
   * `destructive`: the same, for a tool that removes something of the user's (a bot); its card asks in
   * the tool's own words.
   * A function decides per call from the arguments (a wait on a URL is outbound, on a file is not).
   */
  approval?: CrewToolApproval | ((args: Record<string, unknown>) => CrewToolApproval);
  /** The tool's answer when the user declines it; without it a declined call fails as declined. */
  declined?(args: Record<string, unknown>): string;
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

/** How a feature tool is approved; see `CrewTool.approval`. */
export type CrewToolApproval = "first-use" | "never" | "outbound" | "destructive" | "app-settings";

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
  /** A model for this run instead of the speaker's own (the last feature that names one wins). */
  model?(plan: CrewRunPlan, ctx: CrewFeatureContext): string | undefined | Promise<string | undefined>;
  /** Default media models and speech voice for this run's media tools (later features win per field). */
  media?(plan: CrewRunPlan, ctx: CrewFeatureContext): RunMediaDefaults | undefined | Promise<RunMediaDefaults | undefined>;
  /**
   * Holds this run's tool calls (every tool, the runner's own included) until the promise resolves:
   * for example while the user has taken the screen from the bot. Called before each call.
   */
  holdTools?(plan: CrewRunPlan, ctx: CrewFeatureContext): ((tool: string, signal: AbortSignal) => Promise<void>) | undefined;
  /** Standing instructions added to this run, after the bot's own. */
  instructions?(plan: CrewRunPlan, ctx: CrewFeatureContext): string | undefined | Promise<string | undefined>;
  /** The person's rules for this run, followed exactly: placed ahead of the skill list (`RunAdditions.rules`). */
  rules?(plan: CrewRunPlan, ctx: CrewFeatureContext): string | undefined | Promise<string | undefined>;
  /**
   * Context recalled for this message (relevant memory, for example), placed before the user's
   * message in the model's input for this turn only. The system prompt stays byte-stable.
   */
  context?(plan: CrewRunPlan, ctx: CrewFeatureContext): string | undefined | Promise<string | undefined>;
  /** Text added to a teammate's instructions when the answering bot can delegate to it. */
  teammateInstructions?(plan: CrewRunPlan, teammate: CrewBot, ctx: CrewFeatureContext): string | undefined | Promise<string | undefined>;
  /**
   * Tools of this run a teammate may not use when the answering bot delegates to it. A teammate runs
   * with the lead's tools, so a per-bot permission (editing team files, for example) is withheld here
   * from a teammate whose own setting is off.
   */
  teammateExcludedTools?(plan: CrewRunPlan, teammate: CrewBot, ctx: CrewFeatureContext): readonly string[] | undefined;
  /**
   * Called before a message runs. Return true to keep the message instead (the feature sends it later
   * with `ctx.send`). The send then returns the unchanged conversation. A paused bot needs no feature:
   * the run scheduler keeps its messages; a spend cap answers `capped` instead.
   */
  holdSend?(plan: CrewRunPlan, ctx: CrewFeatureContext): boolean | Promise<boolean>;
  /**
   * True when this message must wait for a spend cap: it waits in the run scheduler's one queue with
   * the reason `cap` and starts on its own once no feature says so (the feature calls `ctx.app.queue.wake()`
   * when its caps change). Called for every message the scheduler considers, so keep it fast and synchronous.
   */
  capped?(plan: CrewRunPlan, ctx: CrewFeatureContext): boolean;
  /**
   * Which tools this run may list and call (`allow`, `deny`, `scopes`) and its tool-call limit
   * (`maxToolCalls`), for the run's own tools, connectors and every feature's tools. All features'
   * policies merge: allow lists intersect, deny lists and scopes add up, the lowest limit wins.
   * A thrown error stops the message from starting, with that error.
   */
  toolPolicy?(plan: CrewRunPlan, ctx: CrewFeatureContext): ToolPolicy | undefined;
  /** Rewrites this feature's extension data at startup when its format changed; return it unchanged otherwise. */
  migrateExtension?(value: unknown, kind: CrewChatKind): unknown;
  onReady?(ctx: CrewFeatureContext): void | Promise<void>;
  onRunStart?(run: CrewRunEvent, ctx: CrewFeatureContext): void | Promise<void>;
  onRunEnd?(run: CrewRunEvent & { status: RunEndStatus }, ctx: CrewFeatureContext): void | Promise<void>;
  /** New events of a Crew run, in order (tool calls, model turns, the end). Keep it quick. */
  onRunEvents?(run: CrewRunEvent, events: RunEvent[], ctx: CrewFeatureContext): void | Promise<void>;
  /** A bot or channel was removed; its conversation is already gone. */
  onRemoved?(kind: CrewChatKind, record: CrewBot | CrewChannel, ctx: CrewFeatureContext): void | Promise<void>;
  /**
   * Takes a message sent to a channel instead of the roster's single run of its responder (the
   * rounds feature): resolve true once the message is taken (its first run launched, or queued).
   * False leaves it to the roster. The first feature that takes it wins.
   */
  dispatch?(message: { channel: CrewChannel; prompt: string; skill?: SkillRef; thread?: string; mode?: "queue" | "steer" }, ctx: CrewFeatureContext): Promise<boolean | "steered"> | boolean | "steered";
  /** The channel (and thread) a conversation the feature keeps belongs to, so its runs reach hooks and unread marks. */
  owner?(conversationId: string, ctx: CrewFeatureContext): CrewChat | null;
  /**
   * Who the crew's Chief of Staff hands work to, from `bots` (every other active bot): the
   * departments feature answers with each department's chief. Null leaves every bot. The first
   * feature that answers wins.
   */
  chiefTeam?(chief: CrewBot, bots: readonly CrewBot[], ctx: CrewFeatureContext): ChiefTeam | null;
  /** Any conversation was deleted, Crew's or not. */
  onConversationDeleted?(conversationId: string, ctx: CrewFeatureContext): void | Promise<void>;
}

/** Declares a feature with handlers checked against its renderer-facing API interface. */
export function defineCrewFeature<Api = Record<string, never>>(feature: Omit<CrewFeature, "handlers"> & { handlers?: CrewHandlers<Api> }): CrewFeature {
  return feature as CrewFeature;
}
