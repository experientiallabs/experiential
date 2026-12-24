import type { RunEvent, RunEventType } from "../../src/runner/protocol.js";
import type { TokenPrices } from "../../src/gateway/token-prices.js";
import type { CrewApi, CrewInboxItem, CrewPlaces, CrewQueueItem } from "./crew-types.js";
import type { HomeFacts } from "./home.js";
import type { ConnectorTransport, CustomServerSpec } from "./connector-spec.js";
import type { CapabilityChange, ToolChanges } from "./connector-capabilities.js";
import type { SetupApi } from "./main/setup/service.js";
import type { CloudApi, CloudEvent } from "./cloud-types.js";

export * from "./crew-types.js";

export type { RunEvent, RunEventType };
export const PLAYWRIGHT_EXTENSION_URL = "https://chromewebstore.google.com/detail/playwright-extension/mmlmfjhmonkocbjadbfplnigmagldckm";
export const PLATFORM_CREDITS_URL = "https://platform.experientiallabs.ai/credits";
export type AppearancePreference = "system" | "light" | "dark";
/** Connectors with their own sign-in and a fixed tool set. Every other connector is a remote MCP server. */
export const builtinConnectorIds = ["github", "slack"] as const;
export type BuiltinConnectorId = typeof builtinConnectorIds[number];
/** A built-in id, a directory id (see connector-directory.ts), or a custom connector id. */
export type ConnectorId = string;
export const CONNECTOR_ID = /^[a-z0-9][a-z0-9-]{0,62}$/;
/** Upper bound on the connectors one chat can carry. */
export const MAX_CHAT_CONNECTORS = 100;
export interface ConnectorSelection { id: ConnectorId; connectionId: string }
export type { ConnectorTransport, CustomServerSpec } from "./connector-spec.js";
/** One signed-in account of a connector. A connector can hold several, each with its own label. */
export interface ConnectorAccount {
  connectionId: string;
  label: string;
  /** "" for the first account; a short slug for each added one (it suffixes the account's tool names). */
  slot: string;
  /** Its sign-in ended or was refused: reconnect to keep using it. */
  signedOut?: true;
}
/** A custom server's saved settings as the settings screen shows them. Secret values never leave the host. */
export interface CustomServerView {
  transport: ConnectorTransport;
  url?: string;
  command?: string;
  args?: string[];
  /** Names of saved headers and environment variables; their values stay in the host. */
  headerNames: string[];
  envNames: string[];
  timeoutMs: number;
  resultLimit: number;
  oauthClient?: { clientId: string; scopes?: string; redirectUrl?: string; secretSaved: boolean };
  /** It is signed in through the browser, so it can hold more than one account. */
  signsIn: boolean;
}
export interface ConnectorStatus {
  id: ConnectorId;
  name: string;
  kind: BuiltinConnectorId | "remote";
  description: string;
  /** The MCP server URL of a remote connector. */
  url?: string;
  category?: string;
  custom?: true;
  label?: string;
  connectionId?: string;
  configured: boolean;
  pending?: { code?: string; url?: string };
  problem?: string;
  /** Every signed-in account, the first one included. */
  accounts?: ConnectorAccount[];
  /** A custom server's settings. */
  server?: CustomServerView;
  /** False for a server that is saved but off: its tools are never offered. */
  enabled?: boolean;
  /** Why a saved server is off (its last test failed), or why the server is not healthy. */
  offReason?: string;
  /** The server refused its keys: the settings ask for them again. */
  keysRefused?: { status: number; names: string[] };
  /** Tools the server offered at its last successful connection. */
  toolCount?: number;
  /** Open MCP App views of its tools in the chat. */
  showAppsInChat?: boolean;
  /** How its tools changed at the last connection: saved permissions for changed tools no longer apply. */
  toolChanges?: ToolChanges;
  /** An edit changed what the server runs, reaches or receives: it stays off until the person turns it on again. */
  capabilityChange?: CapabilityChange[];
  /** The person marked this server read-only: its calls are not asked as outbound. A server's own claim never counts. */
  readOnlyByUser?: boolean;
  /** "On this computer" preset it was added from. */
  preset?: string;
  /** Header or variable names saved without a value (an import leaves keys out): the row asks for them. */
  missingKeys?: string[];
  /** The last sign-in did not finish: the person declined it in the browser, or it failed. Cleared by the next try. */
  signInFailed?: "declined" | "failed";
}
/** A saved "Always allow" for one tool in one conversation (a Crew bot), until the server's settings change. */
export interface ToolGrant {
  id: string;
  conversationId: string;
  provider: ConnectorId;
  providerName: string;
  account: string;
  /** The connected account the grant was given for: another account of the same connector asks again. */
  connectionId: string;
  tool: string;
  configHash: string;
  createdAt: number;
}
export interface AboutInfo { version: string; electron: string; chrome: string; node: string; platform: string }
export interface ToolRequest {
  provider: ConnectorId | "local";
  /** The connector's display name, such as Linear. Absent for local tools. */
  providerName?: string;
  account: string;
  tool: string;
  arguments: Record<string, unknown>;
  /**
   * Set by the host for a call that leaves this computer (a connector write that sends or posts) or
   * writes outside the chat's folder. No level, allowlist or saved grant covers it: it asks every
   * time, and only "Allow once" or "Deny" answer it. `destructive`: a Crew tool that removes something
   * of the user's (a bot), asked the same way with its own words.
   */
  sensitive?: ToolSensitivity;
  /** The server's own annotation says the tool only reads: shown as a hint, never trusted to skip a review. */
  serverSaysReadOnly?: true;
}
/**
 * Why a call is asked every time: it leaves this computer, writes outside the chat's folder, or is a
 * command under the safety floor (it could erase a home folder or a disk, or stop the computer).
 */
/** `app-settings`: a bot changing Crew's own settings, asked every time like the others. */
export type ToolSensitivity = "outbound" | "outside-workspace" | "destructive" | "app-settings";
export interface ToolApproval extends ToolRequest {
  id: string;
  conversationId: string;
  conversationTitle: string;
  /** Present when this tool may be always allowed: what the grant covers. */
  alwaysAllow?: "bot" | "conversation";
  /** At "Review for me": why the review asked the person instead of letting the call run. */
  autoReview?: string;
}
/** `allow-turn`: this call and the same tool's later calls in this turn (one request), never a sensitive one. */
export type ToolDecision = "allow-chat" | "allow-once" | "allow-turn" | "allow-always" | "deny";
/** How a shown approval ended: the person's answer, no answer in time, or the turn stopped first. */
export type ApprovalOutcome = ToolDecision | "expired" | "cancelled";
/** An answered approval, kept with its turn (`approvals.jsonl` in the run's folder) so the transcript says how it ended. */
export interface ApprovalRecord {
  id: string;
  provider: ToolRequest["provider"];
  providerName?: string;
  tool: string;
  /** Scrubbed of credential-shaped text. */
  arguments: Record<string, unknown>;
  outcome: ApprovalOutcome;
  at: number;
  /** Answered aloud on a voice call. */
  byVoice?: true;
}
export type SkillScope = "chat" | "app" | "builtin";
export const skillCategories = { coding: "Coding", "documents-data": "Document processing" } as const;
export type SkillCategory = keyof typeof skillCategories;
export function skillCategory(value: unknown): SkillCategory | undefined {
  return typeof value === "string" && Object.hasOwn(skillCategories, value) ? value as SkillCategory : undefined;
}
export interface SkillRef { scope: SkillScope; name: string }
export interface SkillSummary extends SkillRef { description: string; category?: SkillCategory }
export interface SkillDraft {
  name: string;
  description: string;
  instructions: string;
  category?: SkillCategory;
  manualOnly?: true;
}
export type PromotionStatus = "loading" | "partial" | "ready";

export interface Conversation {
  id: string;
  title: string;
  workspace: string;
  updatedAt: number;
  runs: string[];
  /** The connected accounts whose tools this conversation can use. Older chats start empty. */
  connectors?: ConnectorSelection[];
  forkedFrom?: { id: string; runCount: number };
  sidebarPosition?: number;
  archived?: boolean;
  temporary?: true;
}
export interface ChatDraft { project: string | null }
export type ConversationTarget = string | ChatDraft;
export type DropEdge = "before" | "after";
export interface OpenedProject { workspace: string; latest: Conversation | null }
export interface Turn {
  id: string;
  index: number;
  events: RunEvent[];
  loadError?: string;
  /** The failed turn this one answers again (Retry): it shows no second copy of the message. */
  retryOf?: string;
  /** Approvals answered during this turn, oldest first. */
  approvals?: ApprovalRecord[];
}
export interface DesktopModel {
  id: string;
  /** The catalog's display name, when it differs from the id. */
  name?: string;
  /** For an alias such as experiential-large: the model it serves right now. */
  resolvesTo?: { id: string; name?: string };
  contextWindow?: number;
  prices?: TokenPrices;
  /** Effective catalog discount applied to the gateway's published token rates. */
  discountPercent?: number;
  priceIsUpperBound?: boolean;
  promotion?: string;
  /** Whether the model takes pictures as input (Crew's computer use needs it), when the catalog says. */
  vision?: boolean;
  /** Whether the model calls tools, when the catalog says. */
  tools?: boolean;
  /** Whether the model reasons, when the gateway listing says. */
  reasoning?: boolean;
  /** The reasoning efforts its route takes (`supported_reasoning_efforts`), when the listing says. */
  reasoningEfforts?: string[];
}
export interface DailyModelAllowance {
  used: number;
  limit: number;
  unit: "tokens" | "credits";
  model?: { slug: string; name: string };
  percent: number;
}
export interface AccountUsage {
  balanceCredits: number | null;
  /** Null when the plan could not be read, empty when it reports no daily allowance. */
  daily: DailyModelAllowance[] | null;
}
/**
 * A message the classic app queued while its conversation's turn ran (a follow-up). It starts after
 * the turn ends (`busy`), waits for the person after they stopped the turn (`stopped`), or could not
 * start (`failed`, with the problem).
 */
export interface FollowUp {
  id: string;
  conversationId: string;
  text: string;
  model: string;
  since: number;
  reason: "busy" | "stopped" | "failed";
  problem?: string;
}
/** A run in progress. Each conversation has at most one. */
export interface ActiveRun { conversationId: string; runId: string }
/** A message waiting for a free run slot; a new chat has no conversation yet. */
export interface QueuedStart { conversationId: string | null; since: number }
/** The runs in progress and the starts waiting for one of the app's `limit` run slots. */
export interface RunSlots { active: ActiveRun[]; queued: QueuedStart[]; limit: number }
export interface DesktopState extends RunSlots {
  browserChats: string[];
  projects: string[];
  conversations: Conversation[];
  account: { label: string; kind: "member" | "workspace" } | null;
  connected: boolean;
  models: DesktopModel[];
  promotionStatus: PromotionStatus;
  problem: string | null;
  /** The saved sign-in exists but cannot be read or unlocked here; signing out (resetting it) lets the person sign in again. */
  loginUnreadable?: boolean;
}
export type DesktopEvent =
  | { type: "connectors-changed" }
  | { type: "open-settings" }
  /** File menu: open the setup import, or export everything. */
  | { type: "open-setup"; action: "import" | "export" }
  | { type: "tool-review" }
  /** An approval shown during a turn ended (answered, expired or cancelled). */
  | { type: "approval-settled"; conversationId: string; runId: string; record: ApprovalRecord }
  | { type: "browser-chats"; chats: string[] }
  | { type: "events"; conversationId: string; runId: string; index: number; events: RunEvent[]; retryOf?: string }
  | { type: "connection-changed" }
  | ({ type: "state" } & RunSlots)
  /** Crew's roster changed in the host (a reply arrived for a bot, for example). */
  | { type: "crew-roster" }
  /** The classic app's follow-ups changed. */
  | { type: "follow-ups"; items: FollowUp[] }
  /** Crew's waiting messages changed. */
  | { type: "crew-queue"; items: CrewQueueItem[] }
  | { type: "crew-inbox"; items: CrewInboxItem[] }
  | { type: "crew-places"; places: CrewPlaces }
  /** Someone in a channel was stopped or let go. */
  | { type: "crew-holds"; channelId: string }
  /** An event a Crew feature's host module sent to its renderer module. */
  | { type: "crew-feature"; feature: string; name: string; payload: unknown }
  /**
   * A conversation's run started without these connectors: their sign-in ended or they did not answer.
   * The chat offers to reconnect each one in place.
   */
  | { type: "connectors-unavailable"; conversationId: string | null; connectors: { id: ConnectorId; name: string; signedOut: boolean }[] }
  | CloudEvent
  | { type: "error"; message: string };
/** Which renderer the app opens: the classic chat app or Crew, a team of bots in a chat app. */
export type DesktopVariant = "classic" | "crew";
export interface FilePreview {
  path: string;
  text?: string;
  image?: string;
  truncated: boolean;
}
/** Only product actions cross the renderer boundary. Credentials and process handles stay in main. */
export interface DesktopApi {
  connectors(): Promise<ConnectorStatus[]>;
  connect(id: ConnectorId, clientId?: string): Promise<void>;
  /** Adds a remote MCP server by name and URL and signs in to it. */
  addConnector(name: string, url: string): Promise<void>;
  /** Saves a custom server (command or URL); with `test`, connects and turns it on when it answers. */
  addCustomServer(spec: CustomServerSpec, options: { enabled: boolean; test?: boolean; preset?: string }): Promise<ConnectorStatus>;
  /** Changes a custom server. A blank header or variable value keeps the saved one. Tests it again. */
  updateCustomServer(id: ConnectorId, spec: CustomServerSpec, options?: { clientSecret?: string | null; oauthClient?: { clientId: string; scopes?: string; redirectUrl?: string } | null }): Promise<ConnectorStatus>;
  testConnector(id: ConnectorId): Promise<ConnectorStatus>;
  setConnectorEnabled(id: ConnectorId, enabled: boolean): Promise<ConnectorStatus>;
  setConnectorOptions(id: ConnectorId, options: { showAppsInChat?: boolean; readOnly?: boolean; timeoutMs?: number; resultLimit?: number }): Promise<void>;
  /** Signs in another account of a connector, under a label unique for it. */
  addAccount(id: ConnectorId, label: string): Promise<void>;
  /** Signs the chosen account in again, in its own slot, leaving the connector's other accounts as they are. */
  reconnectAccount(id: ConnectorId, connectionId: string): Promise<void>;
  /** Signs one account out (revoking its tokens where the server offers it) and forgets it. */
  disconnectAccount(id: ConnectorId, connectionId: string): Promise<void>;
  /** Opens the waiting sign-in page again. */
  reopenSignIn(id: ConnectorId): Promise<void>;
  /** Finishes a waiting sign-in with the redirect URL pasted from another computer's browser. */
  completeSignIn(id: ConnectorId, redirectUrl: string): Promise<void>;
  /** Saved "Always allow" grants, of one conversation or one connector when given. */
  toolGrants(filter?: { conversationId?: string; provider?: ConnectorId }): Promise<ToolGrant[]>;
  removeToolGrant(id: string): Promise<void>;
  cancelConnect(id: ConnectorId): Promise<void>;
  disconnect(id: ConnectorId): Promise<void>;
  /** Every tool request waiting for a decision, oldest first, across conversations. */
  toolReviews(): Promise<ToolApproval[]>;
  decideTool(id: string, decision: ToolDecision, via?: "voice"): Promise<void>;
  appearance(preference?: AppearancePreference): Promise<AppearancePreference>;
  browserAccess(enabled?: boolean): Promise<boolean>;
  /** "Keep commands in the chat's folder": reads it, or turns it on or off. */
  shellConfinement(enabled?: boolean): Promise<{ enabled: boolean; available: boolean }>;
  takeBrowserControl(conversationId: string): Promise<void>;
  /** The tabs a chat holds in the user's Chrome now (site and title). */
  browserTabs(conversationId: string): Promise<{ site: string; title: string }[]>;
  state(refreshConnection?: boolean): Promise<DesktopState>;
  accountUsage(): Promise<AccountUsage>;
  openBrowserExtension(): Promise<void>;
  openCredits(): Promise<void>;
  about(): Promise<AboutInfo>;
  openNotices(): Promise<void>;
  login(): Promise<void>;
  /** Signs out: forgets the saved login and connector grants; runs already going finish. */
  logout(): Promise<void>;
  cancelLogin(): Promise<void>;
  chooseWorkspace(): Promise<OpenedProject | null>;
  forkConversation(id: string): Promise<Conversation>;
  refreshConnectors(id: string): Promise<Conversation>;
  moveConversation(id: string, targetId: string, edge: DropEdge): Promise<string[]>;
  setArchived(id: string, archived: boolean): Promise<void>;
  deleteConversation(id: string): Promise<boolean>;
  history(id: string): Promise<Turn[]>;
  skills(id: string | null): Promise<SkillSummary[]>;
  readSkill(id: string | null, skill: SkillRef): Promise<SkillDraft>;
  saveSkill(id: string | null, scope: Exclude<SkillScope, "builtin">, draft: SkillDraft, create: boolean): Promise<void>;
  removeSkill(id: string | null, skill: SkillRef): Promise<void>;
  importSkill(): Promise<SkillDraft | null>;
  send(target: ConversationTarget, prompt: string, model: string, skill?: SkillRef): Promise<Conversation>;
  /** The empty conversation screen's local facts: the signed-in first name, the project folder's facts, recent conversations. */
  homeFacts(target: { conversationId?: string; project?: string | null }): Promise<HomeFacts>;
  /** Sends a message into the conversation's running turn; false when no turn runs there. */
  steer(conversationId: string, text: string): Promise<boolean>;
  /**
   * Runs the latest turn again after it failed, with the same message and no second copy of it, on
   * `model` or the turn's own. Idempotent: a repeat while it starts or runs starts nothing.
   */
  retry(conversationId: string, model?: string): Promise<Conversation>;
  /** The classic app's follow-ups: queue one for after the turn, list, remove, send one now, or let a stopped queue go on. */
  followUps: {
    list(): Promise<FollowUp[]>;
    add(conversationId: string, text: string, model: string): Promise<FollowUp>;
    remove(id: string): Promise<void>;
    steer(id: string): Promise<void>;
    resume(conversationId: string): Promise<void>;
  };
  /** Stops one conversation's run. */
  stop(conversationId: string): Promise<void>;
  preview(id: string, path: string): Promise<FilePreview>;
  reveal(id: string, path: string): Promise<void>;
  copyText(text: string): Promise<void>;
  /** Bringing a setup in and exporting it (both variants); the classic app's instructions and skill switches. */
  setup: SetupApi & {
    /** The classic app's "Your instructions"; with a value, saves it. */
    instructions(value?: string): Promise<string>;
    /** Shared skills switched off in the classic app. */
    skillsOff(): Promise<string[]>;
    setSkillOn(name: string, on: boolean): Promise<string[]>;
  };
  onEvent(callback: (event: DesktopEvent) => void): () => void;
  crew: CrewApi;
  /** Cloud sessions (cloud agents), both variants; hidden unless the account has early access. */
  cloud: CloudApi;
}
declare global {
  interface Window { desktop: DesktopApi }
}
