import type { ReactNode, RefObject } from "react";
import type { CrewBot, CrewChannel, CrewChat, CrewChatKind, CrewRoster, DesktopState, RunEvent, RunEventType, SkillRef, ToolApproval, Turn } from "../../../shared.js";
import type { ToolView } from "../../events.js";
import type { ConfirmRequest } from "../../ui/index.js";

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
  /** Runs one of the open chat's skills now, as a message of its own (the bot settings' Run). */
  runSkill?(skill: SkillRef): void;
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
/**
 * Where a bot's or channel's page lives. `panel`: the right-hand panel, which is about what the bot or
 * channel is doing (Activity, Threads, Files, Screen). `settings`: a section of its settings (the gear).
 * `work`: a work view (Board, Automations, Data, ...) opened from the panel's menu and Cmd+K on the
 * Workspace, filtered to that bot or channel.
 */
export type ProfilePlace = "panel" | "settings" | "work";
export interface ProfileTabProps { chat: CrewChat; bot?: CrewBot; channel?: CrewChannel; view: CrewView }
/** A page of a bot or channel, drawn where `place` says. */
export interface ProfileTab {
  id: string;
  order?: number;
  label: string;
  appliesTo: readonly CrewChatKind[];
  place: ProfilePlace;
  /**
   * A settings page that is also a panel tab while this returns true (Screen while the bot uses a
   * computer). A hook, called once per render of the panel.
   */
  usePanel?(props: ProfileTabProps): boolean;
  /** A work view's own page, filtered to this bot or channel. Without it the Workspace draws `render` on a page of its own. */
  openWork?(props: ProfileTabProps): void;
  /** More words the settings search matches. */
  keywords?(): string[];
  /** The short value beside the page in the settings list (a channel's Room: "Lead: Nova"). Not a hook. */
  summary?(props: ProfileTabProps): string | undefined;
  render(props: ProfileTabProps): ReactNode;
}
/** A control beside the model name under the message box, such as a microphone. */
/**
 * A row of the message box's "+" menu, after the app's own (attach, goal). `label` and `hint` are
 * functions so they follow the language; `run` gets the open conversation (null before it exists).
 */
/** `hidden` leaves the row out for now (an expert row outside Advanced mode); read when the menu opens. */
export interface ComposerMenuItem { id: string; order?: number; label(): string; hint?(): string; icon?: ReactNode; hidden?(): boolean; run(props: { conversationId: string | null }): void }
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
  /** Leaves out the bot's message, for a finished turn with nothing to show (a member that passed, which a row already says). */
  hideReply?(props: TurnProps): boolean;
  /** Rewrites the reply's text before it is drawn (hides a control block, for example). */
  text?(text: string, props: TurnProps): string;
  above?(props: TurnProps): ReactNode;
  below?(props: TurnProps): ReactNode;
  /** A small mark in the reply's header, beside its time (an icon with its tooltip, never a line). */
  head?(props: TurnProps): ReactNode;
}
/** Rows of the open chat's transcript that belong to no turn (a skipped member, a queued message), placed by time. */
export interface TimelineSource { id: string; order?: number; rows(view: CrewView): readonly { key: string; at: number; node: ReactNode }[] }
/**
 * Runs a goal ("Work until done", `/goal`) for a chat: one goal concept, whoever owns it. `applies`
 * picks the chats it owns; `start` gets the goal as the person wrote it.
 */
export interface ComposerGoal { id: string; order?: number; applies(props: { chat: CrewChat; view: CrewView }): boolean; start(text: string, props: { chat: CrewChat; view: CrewView }): Promise<void> }
/** A strip above the message box for the open chat (above any tool review); return null to show nothing. */
export interface ComposerBanner {
  id: string; order?: number; render(props: { chat: CrewChat; view: CrewView }): ReactNode;
  /** Inside the message box's frame, above the field (a call in progress, attached pictures), not above the box. */
  inside?: boolean;
}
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
  /**
   * "share": the item shares or saves the chat (copy link, export, template, skill); in a bot's row menu
   * these sit together under More › Share and save, so the More list stays short.
   */
  group?: "share";
  /** Leave the item out for this record. */
  hidden?(record: CrewBot | CrewChannel, view: CrewView): boolean;
  run(record: CrewBot | CrewChannel, view: CrewView): void | Promise<void>;
}
/**
 * A view that takes the place of the open chat's transcript and message box (a channel's feed of
 * threads, for example). The first entry that applies wins.
 */
export interface MainView {
  id: string; order?: number; applies(view: CrewView): boolean; render(view: CrewView): ReactNode;
  /** Draws the window header's chat part instead of the chat's own heading and the header actions (a chat that is not local). */
  header?(view: CrewView): ReactNode;
  /** Draws the right-hand panel instead of the bot's or channel's own (the Inbox still wins). */
  panel?(view: CrewView): ReactNode;
}
/** Anything drawn over the whole window: a dialog, a panel, a toast. */
export interface Overlay { id: string; order?: number; render(view: CrewView): ReactNode }

/** What a message menu item reads: the message (its side and words), its turn, the chat and the view. */
export interface MessageMenuProps {
  side: "bot" | "user";
  turn: Turn;
  /** The message as written: the reply's text, or what the person typed. */
  text: string;
  /** The bot that answered (bot messages; a user message in a bot's chat names that bot too). */
  speaker?: CrewBot;
  chat: CrewChat;
  conversationId: string;
  running: boolean;
  view: CrewView;
}
/** An entry of a message's "..." and right-click menu. `appliesTo` defaults to both sides. */
export interface MessageMenuItem {
  id: string;
  order?: number;
  appliesTo?: readonly ("bot" | "user")[];
  /** Translated at render time, so the label follows the window's language. */
  label(props: MessageMenuProps): string;
  hint?(props: MessageMenuProps): string | undefined;
  icon?: ReactNode;
  danger?: boolean;
  /** Leave the item out for this message (an empty reply, a chat without a team). */
  hidden?(props: MessageMenuProps): boolean;
  run(props: MessageMenuProps): void | Promise<void>;
}
/** One chip in the message box's row: something that goes with the next message. */
export interface ComposerChipItem {
  key: string;
  label: string;
  title?: string;
  icon?: ReactNode;
  /** Added before the message when it is sent; a chip with text makes an empty box sendable. */
  text?: string;
  /** The person took the chip out (its x). */
  remove(): void;
  /** The message went out with this chip in it. */
  sent?(): void;
}
/**
 * Chips beside the model chip for the open chat. `use` is a React hook (called once per render of
 * the message box, in registration order), so it can read the feature's own store.
 */
export interface ComposerChipSource { id: string; order?: number; use(props: { chat: CrewChat; view: CrewView }): readonly ComposerChipItem[] }
/** Under (or instead of) an empty chat's own line, per bot or channel. `appliesTo` defaults to both. */
export interface EmptyState {
  id: string;
  order?: number;
  appliesTo?: readonly CrewChatKind[];
  /** True: the first entry that renders something takes the place of the chat's own empty line. */
  replace?: boolean;
  render(props: { chat: CrewChat; bot?: CrewBot; channel?: CrewChannel; view: CrewView }): ReactNode;
}
/** What a pane beside the chat column reads; `payload` is what `openSidePane` was given. */
export interface SidePaneProps { chat: CrewChat; conversationId: string; payload: unknown; view: CrewView; close(): void }
/** A pane beside the chat (a file, a picture): opened with `openSidePane`, one per conversation. */
export interface SidePane {
  id: string;
  order?: number;
  /** The pane's heading. */
  title(props: SidePaneProps): string;
  /** The close button's label (default "Close panel"). */
  closeLabel?(props: SidePaneProps): string;
  /** Header controls beside the close button. */
  actions?(props: SidePaneProps): ReactNode;
  render(props: SidePaneProps): ReactNode;
}
/** One "/" command a feature adds to the message box's menu, after the built-in ones and before skills. */
export interface SlashCommandItem {
  /** What follows the slash: lowercase letters, digits and hyphens. */
  name: string;
  description: string;
  /** Shown after the description: the inputs it takes, for example. */
  hint?: string;
  /** A short word drawn at the row's end ("workflow"). */
  tag?: string;
  icon?: ReactNode;
  /** Picking it leaves "/name " in the field for the text that follows. */
  takesText?: boolean;
  /** Refuses a message that has attachments, with this text. */
  refusesAttachments?: string;
  /**
   * Runs instead of sending when the message is "/name ..." (`text` is the rest). Without `run`,
   * the message is sent as written and the host reads it (a saved workflow).
   */
  run?(text: string): void | Promise<void>;
}
/**
 * The commands a feature adds for the open chat. `use` is a React hook (called on each render of the
 * chat, in registration order), so the list can follow the feature's own store.
 */
export interface SlashCommandSource { id: string; order?: number; use(props: { chat: CrewChat; view: CrewView }): readonly SlashCommandItem[] }
/** One command a feature adds to the command palette's Commands group. */
export interface PaletteCommand {
  id: string;
  order?: number;
  /** The row's text; a function so it follows the language. */
  label(view: CrewView): string;
  /** More words the search matches. */
  keywords?(view: CrewView): string[];
  /** Leaves the row out (nothing to open in this chat). */
  hidden?(view: CrewView): boolean;
  /** Runs after the palette closed and focus went back. */
  run(view: CrewView): void;
}
