import type { RunEvent } from "../../src/runner/protocol.js";
import type { TokenPrices } from "../../src/gateway/token-prices.js";

export type { RunEvent };
export type AppearancePreference = "system" | "light" | "dark";
export type PromotionStatus = "loading" | "partial" | "ready";

export interface Conversation {
  id: string;
  title: string;
  workspace: string;
  updatedAt: number;
  runs: string[];
  archived?: boolean;
}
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
export interface DesktopState {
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
  state(refreshConnection?: boolean): Promise<DesktopState>;
  login(): Promise<void>;
  cancelLogin(): Promise<void>;
  chooseWorkspace(): Promise<Conversation | null>;
  newConversation(project: string): Promise<Conversation>;
  setArchived(id: string, archived: boolean): Promise<void>;
  deleteConversation(id: string): Promise<boolean>;
  history(id: string): Promise<Turn[]>;
  send(id: string, prompt: string, model: string): Promise<string>;
  stop(): Promise<void>;
  preview(id: string, path: string): Promise<FilePreview>;
  reveal(id: string, path: string): Promise<void>;
  copyText(text: string): Promise<void>;
  onEvent(callback: (event: DesktopEvent) => void): () => void;
}
declare global {
  interface Window { desktop: DesktopApi }
}
