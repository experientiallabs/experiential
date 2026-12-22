import { createContext, useContext } from "react";
import type { CrewBot, CrewChat, CrewChannel, CrewFolder, CrewQueueItem, CrewSearchHit, CrewSettings, CrewColor, CrewReplyStyle } from "../../shared.js";
import type { StarterSet } from "../../crew-starters.js";
import type { CrewActivity } from "./slots/types.js";
import type { RowLine } from "../../crew-rows.js";
import { t } from "./locales/use-locale.js";

/** The right-hand panel's own tabs for a bot; features add more (`profileTabs` with `place: "panel"`). */
export type CrewPanelTab = "activity" | "threads" | "files";

/** A ready-made bot the New bot editor opens prefilled with; nothing is made until Create. */
export interface NewBotPreset { name: string; role: string; personality: string; color: CrewColor; replyStyle: CrewReplyStyle; asks?: StarterSet }

/** What a bot or channel row shows beside its activity. */
export interface CrewChatStatus extends CrewActivity {
  paused: boolean;
  archived: boolean;
  /** The last turn ended with an error. */
  failed: boolean;
  /** What the bot is doing right now, such as "Running a command"; null when idle. */
  step: string | null;
  /** Messages waiting to start for this chat. */
  waiting: number;
  /** When the chat last changed (epoch ms), for the row's time label. */
  updatedAt: number | null;
  /** The newest last line of its conversations (the bot's reply, or the person's message), when known. */
  last?: RowLine | null;
}

/**
 * The Crew window's own actions, beside `CrewView` (which slot entries of other features use).
 * Sidebar, palette, panels and dialogs read it with `useCrewShell()`.
 */
export interface CrewShell {
  /** Waiting messages, oldest first. */
  queue: CrewQueueItem[];
  status(chat: CrewChat): CrewChatStatus;
  /** The conversation a chat opens: a bot's thread, its main conversation, or a channel's. */
  conversationOf(chat: CrewChat): string | null;
  openPalette(): void;
  openShortcuts(): void;
  openGallery(): void;
  openArchived(): void;
  /** Opens a bot's settings in the right panel, at a section (`identity`, `instructions`, `model`, ... or a feature page's id). */
  openSettings(botId: string, section?: string): void;
  /** Opens a channel's settings in the right panel, at a section (`instructions`, `turn-limit`, `folder`, ... or a feature page's id). */
  openChannelSettings(channelId: string, section?: string): void;
  /** Shows the right panel at a tab for the open chat: a `CrewPanelTab` or a feature's panel tab id. */
  openPanel(tab: string): void;
  /** The New bot dialog; `folder` preselects where the bot's threads work. */
  /** Opens the New bot editor, in a place's folder and prefilled from a ready-made bot when given. */
  newBot(folder?: CrewFolder, preset?: NewBotPreset): void;
  newChannel(): void;
  /** Creates a thread with a bot and opens it. */
  newThread(botId: string): Promise<void>;
  /** A channel's editor, or a bot's settings. */
  edit(chat: CrewChat): void;
  /** Removes a bot with a few seconds to undo. */
  removeBot(bot: CrewBot): void;
  removeChannel(channel: CrewChannel): void;
  /** A short notice at the bottom of the window, with an optional Undo. */
  toast(text: string, undo?: () => void | Promise<unknown>): void;
  /** Runs a host action: shows its error, then rereads the roster and the queue. */
  run(action: () => Promise<unknown>): Promise<void>;
  toggleSidebar(): void;
  /** Focuses the message box. */
  focusComposer(): void;
  /** The record whose name is being edited in place in the sidebar (bot or channel id, or thread conversation id). */
  renaming: string | null;
  setRenaming(id: string | null): void;
  /** Opens the message's chat and scrolls to it, highlighted for a moment. */
  reveal(hit: CrewSearchHit): void;
  /** Shows or hides the inbox in the right panel. */
  toggleInbox(): void;
  inboxOpen: boolean;
  /** Settings every bot shares (chief of staff, turn limits, cache warming), as last read. */
  crewSettings: CrewSettings | null;
  refreshSettings(): Promise<void>;
}

export const CrewShellContext = createContext<CrewShell | null>(null);

export function useCrewShell(): CrewShell {
  const shell = useContext(CrewShellContext);
  if (!shell) throw new Error("useCrewShell is available inside the Crew window.");
  return shell;
}

/** Same chat: same kind and id, and the same thread (a bot's main conversation has none). */
export function sameChat(a: CrewChat | null | undefined, b: CrewChat | null | undefined): boolean {
  return !!a && !!b && a.kind === b.kind && a.id === b.id && (a.thread ?? null) === (b.thread ?? null);
}

/** "now", "5m", "3h", "Tue", "Mar 4": a compact time label for rows. */
export function shortTime(at: number | null, now = Date.now()): string {
  if (!at) return "";
  const minutes = Math.floor((now - at) / 60_000);
  if (minutes < 1) return t("shellui.time.now");
  if (minutes < 60) return t("shellui.time.minutes", { count: minutes });
  if (minutes < 24 * 60) return t("shellui.time.hours", { count: Math.floor(minutes / 60) });
  const date = new Date(at);
  if (minutes < 7 * 24 * 60) return date.toLocaleDateString(undefined, { weekday: "short" });
  return date.toLocaleDateString(undefined, { month: "short", day: "numeric" });
}

/** Whether the platform's command key is Cmd (macOS) or Ctrl. */
export const isMac = typeof navigator !== "undefined" && /Mac/.test(navigator.platform);
