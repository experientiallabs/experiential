import type { ReactNode, RefObject } from "react";
import type { CrewBot, CrewChannel, CrewChat, CrewChatKind, CrewRoster, DesktopState, RunEvent, RunEventType, ToolApproval, Turn } from "../../../shared.js";
import type { ToolView } from "../../events.js";
import type { ConfirmRequest } from "../ConfirmDialog.js";

export type { ConfirmRequest };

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
  /** Opens a chat; null opens Home. */
  select(chat: CrewChat | null): void;
  /** Rereads the roster and the app state. */
  refresh(): Promise<void>;
  /** Shows a problem in the window's error strip. */
  report(problem: string): void;
  /** Appends text to the open chat's message box. */
  insert(text: string): void;
  /** Opens a bot's or channel's settings (its editor), from anywhere: a face, a map card. */
  openSettings(chat: CrewChat): void;
  /** Asks before an action with the app's own dialog; resolves true when confirmed. */
  confirm(request: ConfirmRequest): Promise<boolean>;
}

/** A sidebar section below Bots and Channels, such as Triggers. */
export interface SidebarSection { id: string; order?: number; render(view: CrewView): ReactNode }
/** A card in the transcript for a tool call (`tool`) or for each event of a kind (`event`). */
export type MessageRenderer =
  | { id: string; order?: number; tool: string; render(props: { tool: ToolView; toolId: string; turn: Turn; running: boolean; view: CrewView }): ReactNode }
  | { id: string; order?: number; event: RunEventType; render(props: { event: RunEvent; turn: Turn; running: boolean; view: CrewView }): ReactNode;
      /** For "error" events: true when the card replaces the transcript's own error line. */
      replaces?(event: RunEvent): boolean };
/**
 * Draws the user's message of a turn. `bubble` is the usual bubble (or the previous entry's result);
 * return it unchanged for turns the feature does not own, such as a run an automation started.
 */
export interface PromptRenderer { id: string; order?: number; render(props: { turn: Turn; prompt: string; bubble: ReactNode; view: CrewView }): ReactNode }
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
/**
 * Something that works with the message box itself: a menu over the field (mentions), a mode the
 * next message is sent in, or the field's placeholder for this chat.
 */
export interface ComposerAddon {
  id: string;
  order?: number;
  /** The field's placeholder for this chat; the first addon that returns one wins. */
  placeholder?(props: { chat: CrewChat; view: CrewView }): string | undefined;
  /** True when this addon draws a channel's @ menu; the message box then keeps its own list closed. */
  mentions?: boolean;
  /** Drawn above the box. `input` is the field; `value` and `setValue` its text. */
  render?(props: ComposerAddonProps): ReactNode;
}
export interface ComposerAddonProps { chat: CrewChat; view: CrewView; input: RefObject<HTMLTextAreaElement | null>; value: string; setValue(value: string): void }
/** What a turn decoration reads. */
export interface TurnProps { turn: Turn; running: boolean; view: CrewView }
/** Marks around one turn of the transcript: rows above or below it, its prompt hidden, its text rewritten. */
export interface TurnDecoration {
  id: string;
  order?: number;
  /** Leaves out the user bubble, for a turn that no person typed (a bot woke another bot). */
  hidePrompt?(props: TurnProps): boolean;
  /** Rewrites the reply's text before it is drawn (hides a control block, for example). */
  text?(text: string, props: TurnProps): string;
  above?(props: TurnProps): ReactNode;
  below?(props: TurnProps): ReactNode;
}
/** Rows of the open chat's transcript that belong to no turn (a skipped member, a queued message), placed by time. */
export interface TimelineSource { id: string; order?: number; rows(view: CrewView): readonly { key: string; at: number; node: ReactNode }[] }
/**
 * Runs a goal ("Work until done", `/goal`) for a chat: one goal concept, whoever owns it. `applies`
 * picks the chats it owns; `start` gets the goal as the person wrote it.
 */
export interface ComposerGoal { id: string; order?: number; applies(props: { chat: CrewChat; view: CrewView }): boolean; start(text: string, props: { chat: CrewChat; view: CrewView }): Promise<void> }
/** A strip above the message box for the open chat (above any tool review); return null to show nothing. */
export interface ComposerBanner { id: string; order?: number; render(props: { chat: CrewChat; view: CrewView }): ReactNode }
/** Under one reply, after its text: `text` is the reply as written. */
export interface MessageFooter { id: string; order?: number; render(props: { turn: Turn; text: string; running: boolean; speaker?: CrewBot; view: CrewView }): ReactNode }
/** A control in the window's header, right of the chat's name. */
export interface HeaderAction { id: string; order?: number; render(view: CrewView): ReactNode }
/** A section of Settings, after the app's own. */
export interface SettingsSectionEntry {
  id: string; order?: number; label: string; render(view: CrewView): ReactNode;
  /** Row titles settings search finds in this section (translated). */
  rows?(): string[];
  /** Hidden while Advanced mode is off; search still finds it. */
  advanced?: boolean;
}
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
/**
 * A view that takes the place of the open chat's transcript and message box (a channel's feed of
 * threads, for example). The first entry that applies wins.
 */
export interface MainView { id: string; order?: number; applies(view: CrewView): boolean; render(view: CrewView): ReactNode }
/** Anything drawn over the whole window: a dialog, a panel, a toast. */
export interface Overlay { id: string; order?: number; render(view: CrewView): ReactNode }
