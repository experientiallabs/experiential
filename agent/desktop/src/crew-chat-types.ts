import type { CrewChat, CrewQueueReason, CrewStagedFile } from "./crew-types.js";
import type { SkillRef } from "./shared.js";

/**
 * The Crew chat surface's host actions (feature id `chat`): sending while a bot works, edits and
 * branches, find, export, pins, reactions and attachments. Main implements them in
 * `main/crew/conversation-actions.ts`; the renderer calls them through `crewFeature<ChatApi>("chat")`.
 */

/** How a message joins a conversation that is already working. */
export type SendMode = "auto" | "steer" | "queue" | "restart";

/** A file staged for the next message: copied into the conversation's folder when it is sent. */
export type AttachmentRef = CrewStagedFile;

export interface ChatSendOptions {
  mode?: SendMode;
  attachments?: AttachmentRef[];
  /** A gateway model that answers this message instead of the bot's own. */
  model?: string;
  /** A reasoning effort for this message instead of the bot's own (the chat's effort chip). */
  effort?: string;
  skill?: SkillRef;
  /** A fork of the chat's conversation to send in (the fork panel). */
  conversationId?: string;
}

/** What happened to a message. */
export type SendResult =
  | { delivered: "started"; conversationId: string; runId?: string }
  | { delivered: "steered"; conversationId: string }
  | { delivered: "queued"; conversationId: string; id: string };

/** A message waiting for the bot's current turn to finish. */
export interface QueuedMessage {
  id: string;
  conversationId: string;
  chat: CrewChat;
  text: string;
  attachments: AttachmentRef[];
  model?: string;
  createdAt: number;
  /** Why it has not started yet (the run scheduler's reason), and for `failed` what went wrong. */
  reason: CrewQueueReason;
  problem?: string;
  /** The bot that will answer it. */
  botId: string;
}

/** One conversation's queue, from the run scheduler. `paused`: the user stopped the bot, so the queue waits for them. */
export interface ConversationQueue { items: QueuedMessage[]; paused: boolean }

/** How one run of a conversation relates to the others. */
export interface RunLink {
  /** The run it follows in the transcript, or null for the first. */
  parent: string | null;
  /** It started a new model session ("Fresh start"): earlier messages are not sent to the model. */
  fresh?: boolean;
  /** It answers a message the user edited, or regenerates a reply. */
  kind?: "edit" | "regenerate";
  /** Queued messages that started together as this run (joined by a blank line into its prompt): each is drawn as its own message. */
  parts?: string[];
}

/** A conversation's local state beside its runs. */
export interface ConversationMeta {
  /** Runs this feature has seen start. Older runs follow each other in order. */
  links: Record<string, RunLink>;
  /** The newest run of the branch on screen. */
  active: string | null;
  /** The pinned message: a run id and which side of it. */
  pinned: { runId: string; side: "user" | "bot" } | null;
  /** Reactions by message key (`<runId>:user` or `<runId>:bot`). */
  reactions: Record<string, string[]>;
  /** Forks made from a message, by message key. */
  forks: Record<string, { conversationId: string; title: string }[]>;
  /** The last run the user had seen when they left the chat (for the "New" divider). */
  lastSeen: string | null;
  /** Summaries that replaced older context, by the run that followed them. */
  summaries: Record<string, string>;
  /** What the next run starts with: a fresh session, or a summary of the older messages. */
  next: { fresh?: true; summary?: string; /** The transcript entry it continues from. */ base?: string | null } | null;
}

/** One place a search term occurs. */
export interface FindHit {
  runId: string;
  side: "user" | "bot";
  /** Text around the hit, with the hit at `[start, end)`. */
  snippet: string;
  start: number;
  end: number;
  /** The run is on another branch than the one on screen. */
  offBranch: boolean;
}

/** How much of the model's context the conversation uses, from the latest model call. */
export interface ContextUse { tokens: number; window: number | null; model: string | null }

/** Attachment storage: staged files (messages not sent yet, bounded by `max`) and copies delivered into conversations. */
export interface AttachmentUse { bytes: number; files: number; max: number; deliveredBytes: number; deliveredFiles: number }

export interface ChatApi {
  send(chat: CrewChat, prompt: string, options?: ChatSendOptions): Promise<SendResult>;
  queue(conversationId: string): Promise<ConversationQueue>;
  removeQueued(conversationId: string, id: string): Promise<ConversationQueue>;
  /** The whole result of a tool call (a step's event keeps only its last part); null when it is not kept. */
  toolResult(conversationId: string, toolCallId: string): Promise<string | null>;
  /** Puts a message removed with removeQueued back (Undo), whole: it is sent again as a newly queued message. */
  restoreQueued(conversationId: string, id: string): Promise<ConversationQueue>;
  /** Moves a queued message into the running turn. */
  steerQueued(conversationId: string, id: string): Promise<ConversationQueue>;
  /** Starts the next queued message now (after a Stop paused the queue). */
  resumeQueue(conversationId: string): Promise<ConversationQueue>;
  meta(conversationId: string): Promise<ConversationMeta>;
  /** Sends `text` in place of the message of `runId`: a new branch beside it. */
  edit(chat: CrewChat, runId: string, text: string): Promise<SendResult>;
  /** Answers the message of `runId` again: a new reply version. */
  regenerate(chat: CrewChat, runId: string): Promise<SendResult>;
  /** Shows the branch through `runId` (its newest reply). */
  switchBranch(conversationId: string, runId: string): Promise<ConversationMeta>;
  /** The next message starts a new model session; the transcript stays. */
  startFresh(conversationId: string): Promise<ConversationMeta>;
  /** Condenses the conversation so far into a summary the next message continues from. */
  compact(chat: CrewChat): Promise<ConversationMeta>;
  pin(conversationId: string, target: { runId: string; side: "user" | "bot" } | null): Promise<ConversationMeta>;
  react(conversationId: string, key: string, reaction: string): Promise<ConversationMeta>;
  seen(conversationId: string, runId: string | null): Promise<void>;
  /** A copy of the conversation up to the reply of `runId`, in its own folder. */
  fork(chat: CrewChat, runId: string, options?: { side?: boolean }): Promise<{ conversationId: string; title: string }>;
  /** Lists a side question's conversation under its message as a fork. */
  keepFork(chat: CrewChat, runId: string, conversationId: string, title: string): Promise<ConversationMeta>;
  /** Deletes a side question's conversation (a fork of this chat). */
  discardFork(chat: CrewChat, conversationId: string): Promise<void>;
  find(conversationId: string, query: string): Promise<FindHit[]>;
  /** The branch on screen as Markdown (one run: only that reply). */
  markdown(conversationId: string, runId?: string): Promise<string>;
  /** Saves Markdown to a file the user picks. False when they cancel. */
  saveMarkdown(conversationId: string, runId?: string): Promise<boolean>;
  context(conversationId: string): Promise<ContextUse>;
  /** A short next message the user might send after the latest reply, or null. One small model call per reply. */
  suggest(chat: CrewChat): Promise<string | null>;
  /** Opens a file picker and stages the chosen regular files; links and special files are refused by name. */
  pickFiles(): Promise<{ attached: AttachmentRef[]; refused: string[] }>;
  /** Stages bytes the user dropped or pasted. */
  stageBytes(name: string, bytes: Uint8Array): Promise<AttachmentRef>;
  /** Stages a long paste as a text file. */
  stagePaste(text: string): Promise<AttachmentRef>;
  /** The text of a staged paste, to put back in the message box. */
  readStaged(id: string): Promise<string>;
  discardStaged(id: string): Promise<void>;
  /** What files attached to unsent messages take. */
  attachmentStorage(): Promise<AttachmentUse>;
  /** Removes files attached to unsent messages more than ten minutes ago. */
  clearAttachments(): Promise<AttachmentUse & { removed: number; freed: number }>;
}
