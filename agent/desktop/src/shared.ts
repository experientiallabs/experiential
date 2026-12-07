import type { RunEvent } from "../../src/runner/protocol.js";
import type { TokenPrices } from "../../src/gateway/token-prices.js";

export type { RunEvent };
export const PLATFORM_CREDITS_URL = "https://platform.experientiallabs.ai/credits";
export type AppearancePreference = "system" | "light" | "dark";

export interface Conversation {
  id: string;
  title: string;
  workspace: string;
  updatedAt: number;
  runs: string[];
  archived?: boolean;
  temporary?: true;
}
export interface ProjectChatSelection {
  selectedId?: string | null;
  sendingId?: string | null;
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
  promotion?: string;
}
export interface DailyModelAllowance {
  model?: { slug: string; name: string };
  percent: number;
}
export interface AccountUsage {
  balanceCredits: number | null;
  /** Null when the plan could not be read, empty when it reports no daily allowance. */
  daily: DailyModelAllowance[] | null;
}
export interface DesktopState {
  projects: string[];
  conversations: Conversation[];
  active: { conversationId: string; runId: string } | null;
  account: { label: string; kind: "member" | "workspace" } | null;
  connected: boolean;
  models: DesktopModel[];
  problem: string | null;
}
export type DesktopEvent =
  | { type: "events"; conversationId: string; runId: string; index: number; events: RunEvent[] }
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
  accountUsage(): Promise<AccountUsage>;
  openCredits(): Promise<void>;
  modelCatalog(): Promise<DesktopModel[]>;
  login(): Promise<void>;
  cancelLogin(): Promise<void>;
  chooseWorkspace(): Promise<Conversation | null>;
  newConversation(project?: string, selection?: ProjectChatSelection): Promise<Conversation>;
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
