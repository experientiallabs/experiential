import type { RunEvent } from "../../src/runner/protocol.js";

export type { RunEvent };
export interface PlatformAccount {
  sessionId: string;
  userId: string;
  email: string | null;
  organization: { id: string; name: string } | null;
}
export type Destination = "chat" | "platform";
export interface ShellState {
  destination: Destination;
  platformError: string | null;
  platformHost: string;
  canGoBack: boolean;
  account: PlatformAccount | null;
}
export interface Conversation {
  id: string;
  title: string;
  workspace: string;
  updatedAt: number;
  runs: string[];
  owner?: string;
}
export interface Turn {
  id: string;
  index: number;
  events: RunEvent[];
  loadError?: string;
}
export interface DesktopState {
  conversations: Conversation[];
  active: { conversationId: string; runId: string } | null;
  connected: boolean;
  models: { id: string; vision: boolean }[];
  problem: string | null;
  legacyCount?: number;
}
export type DesktopEvent =
  | { type: "shell"; shell: ShellState }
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
  shell(): Promise<ShellState>;
  navigate(destination: Destination): Promise<void>;
  retryPlatform(): Promise<void>;
  back(): Promise<void>;
  logout(): Promise<string | null>;
  importConversations(): Promise<void>;
  state(refreshConnection?: boolean): Promise<DesktopState>;
  login(expected: PlatformAccount | null): Promise<void>;
  chooseWorkspace(): Promise<Conversation | null>;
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
