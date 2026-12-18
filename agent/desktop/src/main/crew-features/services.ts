import type { AccountUsage, ActiveRun, ConnectorStatus, Conversation, DesktopModel, SkillDraft, SkillRef, SkillSummary, ToolApproval, Turn } from "../../shared.js";
import type { CrewRosterStore } from "../crew.js";
import type { RunListener } from "../service.js";
import type { CredentialEncryption } from "../credentials.js";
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
export interface CrewAppServices {
  /** The app's version, as `exp-code --version` prints it. */
  version: string;
  /** Creates and edits bots and channels, with the same checks as the editors. */
  roster: Pick<CrewRosterStore, "saveBot" | "saveChannel" | "setConnectors" | "speakers" | "removeBot" | "removeChannel">;
  conversation(id: string): Conversation;
  skills: {
    list(conversationId: string): Promise<SkillSummary[]>;
    read(conversationId: string, ref: SkillRef): Promise<SkillDraft>;
    /** Adds a skill to a conversation's own library (`chat` scope). */
    add(conversationId: string, draft: SkillDraft): Promise<void>;
    /** Removes one of a conversation's own skills. */
    remove(conversationId: string, name: string): Promise<void>;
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
  addCustomServer(spec: CustomServerSpec, options: { enabled: boolean; test?: boolean }): Promise<ConnectorStatus>;
  /** True when the app runs without a window (`exp-code crew serve`): nobody can answer a question. */
  headless?: boolean;
  /**
   * Asks the user an Allow/Deny question in the app window (a native sheet the page cannot answer
   * for them). False when denied, aborted, or there is no window.
   */
  ask?(question: { message: string; detail: string; allow: string }, signal?: AbortSignal): Promise<boolean>;
  /** Reads `crew/roster.json` again after it was replaced on disk (a backup restore), and refreshes the window. */
  reloadRoster?(): Promise<void>;
}

/** Services for a host built without them (tests of other features): every use says so. */
export const missingServices: CrewAppServices = new Proxy({} as CrewAppServices, {
  get: (_target, name) => { if (name === "then") return undefined; throw new Error(`This Crew host has no app services (${String(name)}).`); },
});
