import type { AccountUsage, ActiveRun, ConnectorStatus, Conversation, CrewChat, CrewInboxItem, CrewQueueItem, CrewThreadFolder, CrewSearchResult, DesktopModel, RunSlots, SkillDraft, SkillRef, SkillSummary, ToolApproval, Turn } from "../../shared.js";
import type { CrewGateway } from "./types.js";
import type { CrewRosterStore } from "../crew.js";
import type { RunListener } from "../service.js";
import type { CredentialEncryption } from "../credentials.js";
import type { DesktopSkills } from "../skills.js";
import type { CustomServerSpec } from "../../connector-spec.js";

/** A file the user picks in a native dialog. `null` when they cancel. */
export interface CrewDialogs {
  /** An existing file (or, with `folder`, a folder) to read. */
  open(options: { title: string; folder?: boolean; filters?: { name: string; extensions: string[] }[] }): Promise<string | null>;
  /** Where to write a new file. */
  save(options: { title: string; defaultName: string; filters?: { name: string; extensions: string[] }[] }): Promise<string | null>;
}

/**
 * The parts of the app beyond the roster that a feature may use: creating bots and channels,
 * their skills, the connector directory, models, run history and state, and file dialogs. The
 * app passes one set to every feature (`ctx.app`); tests pass fakes.
 */
export interface CrewAppServices extends CrewRosterServices {
  /** The app's version, as `exp-code --version` prints it. */
  version: string;
  /** Creates and edits bots and channels, with the same checks as the editors. */
  roster: Pick<CrewRosterStore, "saveBot" | "saveChannel" | "setConnectors" | "speakers" | "removeBot" | "removeChannel" | "newThread" | "renameThread" | "archiveThread" | "deleteThread">;
  conversation(id: string): Conversation;
  skills: {
    /** A conversation's skills with the app's and the built-in ones; `null` lists only the app's and the built-in ones. */
    list(conversationId: string | null): Promise<SkillSummary[]>;
    read(conversationId: string | null, ref: SkillRef): Promise<SkillDraft>;
    /** Adds a skill to a conversation's own library (`chat` scope). */
    add(conversationId: string, draft: SkillDraft): Promise<void>;
    /** Removes one of a conversation's own skills. */
    remove(conversationId: string, name: string): Promise<void>;
    /** The shared library's skills a conversation's runs load (what is off or taken off its list left out). */
    shared?(conversationId: string): Promise<SkillSummary[]>;
  };
  connectors(): Promise<ConnectorStatus[]>;
  /** The account's gateway models; empty when signed out. */
  models(): Promise<DesktopModel[]>;
  history(conversationId: string): Promise<Turn[]>;
  /** The folder a conversation's runs work in (a bot's private folder, or a channel's folder). */
  workingDirectory(conversationId: string): Promise<string>;
  activeRuns(): ActiveRun[];
  /** Tool requests of this conversation that wait for the user. */
  approvals(conversationId: string): ToolApproval[];
  stop(conversationId: string): Promise<void>;
  /** Observes runs; listeners stay for the app's lifetime. */
  listen(listener: RunListener): void;
  dialogs: CrewDialogs;
  /** The account's credits and daily allowances, read from the gateway. */
  accountUsage(): Promise<AccountUsage>;
  /** The operating system's credential encryption, the one the app's saved login and connectors use. */
  encryption: CredentialEncryption;
  /**
   * Calls one tool of a connected account (for example `github_create_or_update_file`) on the
   * user's behalf, for an action the user started in the window. Throws when it is not connected.
   */
  callConnectorTool(connector: string, tool: string, args: Record<string, unknown>, signal?: AbortSignal): Promise<string>;
  /** D-014: copies one conversation's "Always allow" grants of a connector to another; returns how many were added. Absent in tests that do not need it. */
  copyToolGrants?(from: string, to: string, provider: string): Promise<number>;
  /** Opens an https://github.com/ page in the user's browser. */
  openGitHub(url: string): Promise<void>;
  /** The app's own skill library (every bot and channel uses it). Absent in hosts built without it (tests). */
  appSkills?: {
    list(): Promise<SkillSummary[]>;
    read(name: string): Promise<SkillDraft>;
    add(draft: SkillDraft): Promise<void>;
    remove(name: string): Promise<void>;
  };
  /** Quits and opens the app again (a staged backup restore applies on the next start). */
  restart?(): void;
  /**
   * Saves a custom MCP server in the connector directory. `enabled: false` saves it switched off
   * without connecting; `test: true` connects and turns it on once it answers (a failed test leaves
   * it saved but off, with the reason on the status).
   */
  addCustomServer(spec: CustomServerSpec, options: { enabled: boolean; test?: boolean; addedBy?: "bot" }): Promise<ConnectorStatus>;
  /** True when the app runs without a window (`exp-code crew serve`): nobody can answer a question. */
  headless?: boolean;
  /**
   * Asks the user an Allow/Deny question in the app window (a native sheet the page cannot answer
   * for them). False when denied, aborted, or there is no window.
   */
  ask?(question: { message: string; detail: string; allow: string }, signal?: AbortSignal): Promise<boolean>;
  /** Reads `crew/roster.json` again after it was replaced on disk (a backup restore), and refreshes the window. */
  reloadRoster?(): Promise<void>;
  /** The signed-in gateway (root, key, trace headers), or null when the user is signed out. */
  gateway(): Promise<CrewGateway | null>;
  /** The skill libraries themselves (per conversation, app-wide and built in), for the skills feature; `skills` above is a chat's own. */
  skillLibrary: Pick<DesktopSkills, "list" | "read" | "pathOf" | "save" | "remove" | "excludeAppSkills" | "hideBuiltins">;
  /** Shows a file or folder in the system file manager. */
  reveal(path: string): Promise<void>;
  /** Opens a file with its default app (a PDF in the system viewer, for example). */
  openPath(path: string): Promise<void>;
  /** Native open dialog for one or several files or folders; [] when cancelled. */
  pickFiles(options: { title: string; filters?: { name: string; extensions: string[] }[]; folders?: boolean; multiple?: boolean }): Promise<string[]>;
  /** Native save dialog; null when cancelled. Same dialog as `dialogs.save`, without filters. */
  pickSaveTarget(options: { title: string; defaultName: string }): Promise<string | null>;
  /** A yes/no question in a native dialog; destructive actions confirm here. False without a window. */
  confirm(message: string, detail: string, action: string): Promise<boolean>;
  /** The app's run slots: running and waiting conversations, and how many may run at once. */
  runSlots?(): RunSlots;
  /** Whether a conversation is running, starting or waiting for a slot. */
  isWorking?(conversationId: string): boolean;
  /** A conversation's own turn limit in minutes (the roster's `setTurnLimit`), or null for the default. */
  turnLimit?(conversationId: string): number | null;
  /** The crew's Chief of Staff (Settings), who gets problem reports when the person chose no one; null when none is set. */
  chiefOfStaff?(): string | null;
  /** Local transcript search over one bot's conversations, for memory recall (an adapter over `searchMessages`). */
  search?(query: string, options: { botId?: string; limit?: number }): Promise<{ conversationId: string; turnIndex: number; snippet: string }[]>;
}

/** The roster's own services (main/crew/wiring.ts): message search, a bot's threads, run waits and the inbox. */
export interface CrewRosterServices {
  /** Searches message text of every conversation (or one); see `CrewApi.search`. */
  searchMessages(query: string, options?: { limit?: number; conversationId?: string }): Promise<CrewSearchResult>;
  /** Renames a conversation (a bot's thread or a channel). */
  renameConversation(conversationId: string, title: string): Promise<void>;
  /** Makes a thread its bot's main conversation. */
  setMainThread(chat: CrewChat): Promise<void>;
  /** A new thread with a bot, in its working folder. */
  newThread(botId: string): Promise<CrewChat>;
  /** A bot's thread folders (the sidebar's), and a thread's folder or done mark: what bots' chat_folders and close_thread change. */
  threadFolders: {
    save(botId: string, folder: { name: string; icon: string }): Promise<CrewThreadFolder>;
    setMeta(chat: CrewChat, meta: { folder?: string | null; done?: boolean }): Promise<void>;
  };
  /** Waits for the conversation's current run (or the next one to start) to end; its final answer text. */
  waitForRun(conversationId: string, signal?: AbortSignal): Promise<{ status: string; text: string }>;
  /** Puts an item in the user's inbox. */
  postInbox(item: Pick<CrewInboxItem, "kind" | "chat" | "conversationId" | "botId" | "headline" | "text"> & { options?: string[] }): Promise<CrewInboxItem>;
  /** The run scheduler's one queue of waiting messages (main/crew/scheduler.ts). */
  queue: {
    list(): CrewQueueItem[];
    /** Withdraws a waiting message. */
    cancel(id: string): Promise<void>;
    /** Takes over messages an older queue kept; resolves to how many it took. */
    adopt(items: readonly CrewQueueItem[]): Promise<number>;
    /** Something that keeps messages waiting changed (a cap was raised or reset): start what can start. */
    wake(): void;
  };
  /** The one pause state: a bot's `paused` flag (`setFlags`) and Pause every bot (`pauseAll`). */
  pause: {
    bot(botId: string, paused: boolean): Promise<void>;
    all(paused: boolean): Promise<void>;
  };
}

/** Members a feature reads with `?.` to check whether the host has them; a host without services answers undefined for these. */
const OPTIONAL_SERVICES = new Set<PropertyKey>(["then", "runSlots", "isWorking", "search", "appSkills", "restart", "headless", "ask", "reloadRoster"]);

/** Services for a host built without them (tests of other features): every use says so. */
export const missingServices: CrewAppServices = new Proxy({} as CrewAppServices, {
  get: (_target, name) => {
    if (OPTIONAL_SERVICES.has(name)) return undefined;
    // Signed out and nothing picked, like an app with no window; every other use says what is missing.
    if (name === "gateway") return async () => null;
    if (name === "history") return async () => [];
    if (name === "pickFiles") return async () => [];
    if (name === "pickSaveTarget") return async () => null;
    if (name === "confirm") return async () => false;
    throw new Error(`This Crew host has no app services (${String(name)}).`);
  },
});

/** A test's services: the members it gives, every other one as in `missingServices`. */
export function testServices(given: Partial<CrewAppServices>): CrewAppServices {
  return new Proxy(given as CrewAppServices, {
    get: (target, name, receiver) => Object.hasOwn(target, name) ? Reflect.get(target, name, receiver) : (missingServices as unknown as Record<PropertyKey, unknown>)[name],
  });
}
