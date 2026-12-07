import type { RunEvent } from "../../src/runner/protocol.js";
import type { TokenPrices } from "../../src/gateway/token-prices.js";

export type { RunEvent };
export type AppearancePreference = "system" | "light" | "dark";
export type SkillScope = "chat" | "app" | "builtin";
export interface SkillRef { scope: SkillScope; name: string }
export interface SkillSummary extends SkillRef { description: string }
export interface SkillDraft {
  name: string;
  description: string;
  instructions: string;
  manualOnly?: true;
}

export interface Conversation {
  id: string;
  title: string;
  workspace: string;
  updatedAt: number;
  runs: string[];
  archived?: boolean;
  temporary?: true;
}
export interface ChatDraft { project: string | null }
export type ConversationTarget = string | ChatDraft;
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
  promotion?: string;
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
  chooseWorkspace(): Promise<OpenedProject | null>;
  setArchived(id: string, archived: boolean): Promise<void>;
  deleteConversation(id: string): Promise<boolean>;
  history(id: string): Promise<Turn[]>;
  skills(id: string | null): Promise<SkillSummary[]>;
  readSkill(id: string | null, skill: SkillRef): Promise<SkillDraft>;
  saveSkill(id: string | null, scope: Exclude<SkillScope, "builtin">, draft: SkillDraft, create: boolean): Promise<void>;
  removeSkill(id: string | null, skill: SkillRef): Promise<void>;
  importSkill(): Promise<SkillDraft | null>;
  send(target: ConversationTarget, prompt: string, model: string, skill?: SkillRef): Promise<Conversation>;
  stop(): Promise<void>;
  preview(id: string, path: string): Promise<FilePreview>;
  reveal(id: string, path: string): Promise<void>;
  copyText(text: string): Promise<void>;
  onEvent(callback: (event: DesktopEvent) => void): () => void;
}
declare global {
  interface Window { desktop: DesktopApi }
}
