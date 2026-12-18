import type { ReactNode } from "react";
import type { CrewBot, CrewChannel, CrewChat, CrewChatKind, CrewRoster, DesktopState, RunEvent, RunEventType, ToolApproval, Turn } from "../../../shared.js";
import type { ToolView } from "../../events.js";

/** Where a bot or channel stands: what the sidebar, header and profile show. */
export interface CrewActivity {
  working: boolean;
  /** Waiting for one of the app's run slots. */
  queued: boolean;
  /** A tool request of this chat waits for the user. */
  awaitingApproval: boolean;
  unread: boolean;
}

/** What every slot entry can read and do. Read it with `useCrewView()`. */
export interface CrewView {
  roster: CrewRoster;
  state: DesktopState;
  selected: CrewChat | null;
  /** The open bot, or the open channel and its answering lead. */
  bot?: CrewBot;
  channel?: CrewChannel;
  conversationId: string | null;
  turns: Turn[];
  reviews: ToolApproval[];
  activity(chat: CrewChat): CrewActivity;
  select(chat: CrewChat): void;
  /** Rereads the roster and the app state. */
  refresh(): Promise<void>;
  /** Shows a problem in the window's error strip. */
  report(problem: string): void;
  /** Appends text to the open chat's message box. */
  insert(text: string): void;
}

/** A sidebar section below Bots and Channels, such as Triggers. */
export interface SidebarSection { id: string; order?: number; render(view: CrewView): ReactNode }
/** A card in the transcript for a tool call (`tool`) or for each event of a kind (`event`). */
export type MessageRenderer =
  | { id: string; order?: number; tool: string; render(props: { tool: ToolView; toolId: string; turn: Turn; running: boolean; view: CrewView }): ReactNode }
  | { id: string; order?: number; event: RunEventType; render(props: { event: RunEvent; turn: Turn; running: boolean; view: CrewView }): ReactNode };
/** A tab of the right-hand profile panel, beside About. */
export interface ProfileTab {
  id: string;
  order?: number;
  label: string;
  appliesTo: readonly CrewChatKind[];
  render(props: { chat: CrewChat; bot?: CrewBot; channel?: CrewChannel; view: CrewView }): ReactNode;
}
/** A control beside the model name under the message box, such as a microphone. */
export interface ComposerAccessory { id: string; order?: number; render(props: { chat: CrewChat; view: CrewView }): ReactNode }
/** A strip above the message box for the open chat (above any tool review); return null to show nothing. */
export interface ComposerBanner { id: string; order?: number; render(props: { chat: CrewChat; view: CrewView }): ReactNode }
/** Under one reply, after its text: `text` is the reply as written. */
export interface MessageFooter { id: string; order?: number; render(props: { turn: Turn; text: string; running: boolean; speaker?: CrewBot; view: CrewView }): ReactNode }
/** A control in the window's header, right of the chat's name. */
export interface HeaderAction { id: string; order?: number; render(view: CrewView): ReactNode }
/** A section of Settings, after the app's own. */
export interface SettingsSectionEntry { id: string; order?: number; label: string; render(view: CrewView): ReactNode }
/** An item of a bot's or channel's context menu. `appliesTo` defaults to bots. */
export interface ChatMenuItem {
  id: string;
  order?: number;
  label: string;
  appliesTo?: readonly CrewChatKind[];
  /** Leave the item out for this record. */
  hidden?(record: CrewBot | CrewChannel, view: CrewView): boolean;
  run(record: CrewBot | CrewChannel, view: CrewView): void | Promise<void>;
}
/** Anything drawn over the whole window: a dialog, a panel, a toast. */
export interface Overlay { id: string; order?: number; render(view: CrewView): ReactNode }
