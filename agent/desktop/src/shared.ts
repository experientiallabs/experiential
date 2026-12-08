import type { RunEvent } from "../../src/runner/protocol.js";
import type { TokenPrices } from "../../src/gateway/token-prices.js";

export type { RunEvent };
export const PLATFORM_CREDITS_URL = "https://platform.experientiallabs.ai/credits";
export type AppearancePreference = "system" | "light" | "dark";
export type PromotionStatus = "loading" | "partial" | "ready";

export interface Conversation {
  id: string;
  title: string;
  workspace: string;
  updatedAt: number;
  runs: string[];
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
export interface DesktopState {
  browserChats: string[];
  projects: string[];
  conversations: Conversation[];
  active: { conversationId: string; runId: string } | null;
  account: { label: string; kind: "member" | "workspace" } | null;
  connected: boolean;
  models: DesktopModel[];
  promotionStatus: PromotionStatus;
  problem: string | null;
}
export type DesktopEvent =
  | { type: "browser-chats"; chats: string[] }
  | { type: "events"; conversationId: string; runId: string; index: number; events: RunEvent[] }
  | { type: "connection-changed" }
  | { type: "state"; active: DesktopState["active"] }
  | { type: "error"; message: string };
export interface FilePreview {
  path: string;
  text?: string;
  image?: string;
  truncated: boolean;
}
/** Only product actions cross the renderer boundary. Credentials and process handles stay in main. */
export interface DesktopApi {
  appearance(preference?: AppearancePreference): Promise<AppearancePreference>;
  browserAccess(enabled?: boolean): Promise<boolean>;
  takeBrowserControl(conversationId: string): Promise<void>;
  state(refreshConnection?: boolean): Promise<DesktopState>;
  accountUsage(): Promise<AccountUsage>;
  openCredits(): Promise<void>;
  login(): Promise<void>;
  cancelLogin(): Promise<void>;
  chooseWorkspace(): Promise<OpenedProject | null>;
  forkConversation(id: string): Promise<Conversation>;
  moveConversation(id: string, targetId: string, edge: DropEdge): Promise<string[]>;
  setArchived(id: string, archived: boolean): Promise<void>;
  deleteConversation(id: string): Promise<boolean>;
  history(id: string): Promise<Turn[]>;
  send(target: ConversationTarget, prompt: string, model: string): Promise<Conversation>;
  stop(): Promise<void>;
  preview(id: string, path: string): Promise<FilePreview>;
  reveal(id: string, path: string): Promise<void>;
  copyText(text: string): Promise<void>;
  onEvent(callback: (event: DesktopEvent) => void): () => void;
}
declare global {
  interface Window { desktop: DesktopApi }
}
