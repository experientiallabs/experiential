import type { RunEvent, RunEventType } from "../../src/runner/protocol.js";
import type { TokenPrices } from "../../src/gateway/token-prices.js";
import type { CrewApi, CrewInboxItem, CrewPlaces, CrewQueueItem } from "./crew-types.js";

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
  pending?: { code?: string };
  problem?: string;
}
export interface AboutInfo { version: string; electron: string; chrome: string; node: string; platform: string }
export interface ToolRequest {
  provider: ConnectorId | "local";
  /** The connector's display name, such as Linear. Absent for local tools. */
  providerName?: string;
  account: string;
  tool: string;
  arguments: Record<string, unknown>;
}
export interface ToolApproval extends ToolRequest {
  id: string;
  conversationId: string;
  conversationTitle: string;
}
export type ToolDecision = "allow-chat" | "allow-once" | "deny";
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
}
export type DesktopEvent =
  | { type: "connectors-changed" }
  | { type: "open-settings" }
  | { type: "tool-review" }
  | { type: "browser-chats"; chats: string[] }
  | { type: "events"; conversationId: string; runId: string; index: number; events: RunEvent[] }
  | { type: "connection-changed" }
  | ({ type: "state" } & RunSlots)
  /** Crew's roster changed in the host (a reply arrived for a bot, for example). */
  | { type: "crew-roster" }
  /** Crew's waiting messages changed. */
  | { type: "crew-queue"; items: CrewQueueItem[] }
  | { type: "crew-inbox"; items: CrewInboxItem[] }
  | { type: "crew-places"; places: CrewPlaces }
  /** Someone in a channel was stopped or let go. */
  | { type: "crew-holds"; channelId: string }
  /** An event a Crew feature's host module sent to its renderer module. */
  | { type: "crew-feature"; feature: string; name: string; payload: unknown }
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
  cancelConnect(id: ConnectorId): Promise<void>;
  disconnect(id: ConnectorId): Promise<void>;
  /** Every tool request waiting for a decision, oldest first, across conversations. */
  toolReviews(): Promise<ToolApproval[]>;
  decideTool(id: string, decision: ToolDecision): Promise<void>;
  appearance(preference?: AppearancePreference): Promise<AppearancePreference>;
  browserAccess(enabled?: boolean): Promise<boolean>;
  takeBrowserControl(conversationId: string): Promise<void>;
  state(refreshConnection?: boolean): Promise<DesktopState>;
  accountUsage(): Promise<AccountUsage>;
  openBrowserExtension(): Promise<void>;
  openCredits(): Promise<void>;
  about(): Promise<AboutInfo>;
  openNotices(): Promise<void>;
  login(): Promise<void>;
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
  /** Stops one conversation's run. */
  stop(conversationId: string): Promise<void>;
  preview(id: string, path: string): Promise<FilePreview>;
  reveal(id: string, path: string): Promise<void>;
  copyText(text: string): Promise<void>;
  onEvent(callback: (event: DesktopEvent) => void): () => void;
  crew: CrewApi;
}
declare global {
  interface Window { desktop: DesktopApi }
}
