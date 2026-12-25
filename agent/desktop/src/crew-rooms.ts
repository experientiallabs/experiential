/**
 * Group-chat rounds in Crew channels (the `rooms` feature): who answers, in what order, how bots
 * wake each other with @mentions, the queue of messages sent while a channel works, and "Finish
 * together" goal runs. Types shared by the host module and the renderer.
 */

export const ROOMS_FEATURE = "rooms";
/** A channel's round settings, kept in `channel.extensions.rooms`. */
export interface RoomSettings {
  /** How many turns each member who answers takes before waiting for the user (1 to 5). */
  turns: number;
  /** A member's turn that runs longer than this is stopped and skipped (5 to 240 minutes). */
  timeoutMinutes: number;
  /** Members the user paused: they answer nothing until resumed. */
  holds: string[];
  /** A bot-to-bot channel (made when one bot talks to another): answers follow mentions, else the last speaker; no goal runs. */
  dm?: boolean;
  /** One line about what the channel is for, under its name in the header (at most MAX_DESCRIPTION characters). */
  description?: string;
}
export const MAX_DESCRIPTION = 200;
export const DEFAULT_ROOM_SETTINGS: RoomSettings = { turns: 1, timeoutMinutes: 20, holds: [] };
export const MAX_TURNS_PER_MEMBER = 5;
/** Bot-to-bot mention chains stop after this many hops. */
export const MAX_HOPS = 6;
/** A goal run stops after this many turns (odd, so the coordinator decides last). */
export const MAX_GOAL_TURNS = 13;
/** Messages sent within this window of the previous queued one join it as one turn. */
export const COALESCE_MS = 120_000;
/** The router's answer counts only at or above this probability. */
export const ROUTING_THRESHOLD = 0.6;
export const ROUTING_BUDGET_MS = 1500;
/** The routing budget when the gateway connection is cold: the session's first routing call, or the first after a pause. */
export const ROUTING_COLD_BUDGET_MS = 4000;
/** A pause this long between routing calls makes the next one cold. */
export const ROUTING_COLD_AFTER_MS = 5 * 60_000;
/** Recent channel lines each member reads before its turn. */
export const ROOM_CONTEXT_LINES = 30;

/** Picking who answers in channels on "Pick automatically". Kept app-wide. */
export interface RoutingSettings { enabled: boolean; model: string }
export const DEFAULT_ROUTING: RoutingSettings = { enabled: true, model: "experiential-small" };

/** Why a run of a channel started. */
export interface RoomRunMeta {
  /** `user`: the user's message. `mention`: another bot named it. `round`: its next turn of several, or the next responder. `goal`: a step of a goal run. `post`: a bot posted here from elsewhere. */
  origin: "user" | "mention" | "round" | "goal" | "post";
  botId: string;
  /** Who woke it: a bot id, for mentions and posts. */
  fromId?: string;
  /** Hops from the user's message along a mention chain. */
  hop?: number;
  /** Turn number of this member in this exchange, and how many it has. */
  turn?: number;
  of?: number;
  /** What the router answered, when it picked this member. */
  routed?: { probability: number };
  /** Picked automatically ran out of time, so the lead answered: the reply's header says so quietly. */
  routingTimedOut?: true;
  goalId?: string;
  /** The members its reply @mentions, filled in when the reply ends. */
  addressees?: string[];
  /** The visible line the turn answers (for a mention: the waking bot's words). */
  brief?: string;
  /** The input tokens of the turn's last model call: how full the member's context is in this thread. */
  contextTokens?: number;
  /** A second try asking for a short result, after a turn that worked but ended without a reply. */
  reask?: boolean;
  /** How the run ended, once it did. */
  ended?: "complete" | "aborted" | "error" | "limit" | "interrupted";
  /** When the run started (ms); older logs have none. */
  startedAt?: number;
}

export type RoomRowKind =
  /** The user's message that woke nobody (a plain message on "Only who I @mention"): drawn as the user's bubble. */
  | "message"
  | "held" | "skipped" | "passed" | "outsider" | "ambiguous" | "nobody" | "timeout" | "stopped" | "posted"
  | "routing" | "resumed" | "limit" | "goal" | "refused"
  /** A member finished without a reply: asking for a short result, or it still gave none. */
  | "summary"
  /** A member is busy in another conversation: waiting for it, or skipped after the wait. */
  | "busy"
  /** A member's context in this thread is large. */
  | "context"
  | "closed" | "reopened"
  /** A line the person sent to steer a member that could not take it: it went as a new message instead. */
  | "steer"
  /** Work a bot handed over failed: the line tells the bot that handed it (its next turn reads it), not the Problems page. */
  | "handoff_failed";
/** A line of the channel that belongs to no run: a skip, a hold, a stop, a refused mention. */
export interface RoomRow { id: string; at: number; kind: RoomRowKind; text: string; botId?: string }
/** A message the user sent while the channel worked; drained as one turn when the round ends. */
export interface RoomQueued { id: string; text: string; at: number; count: number }

export type GoalStatus = "working" | "completed" | "needs-input" | "blocked" | "limit-reached" | "stopped" | "failed";
/** One "Finish together" run: a coordinator hands steps to members until the goal is done. */
export interface GoalRun {
  id: string;
  goal: string;
  coordinatorId: string;
  status: GoalStatus;
  turn: number;
  max: number;
  startedAt: number;
  endedAt?: number;
  detail?: string;
}

/** One thread of a channel: its own conversation. The channel's own conversation is its main thread. */
export interface RoomThread {
  conversationId: string;
  /** Set by the user or the title model; empty until the first message. */
  title: string;
  /** Who set the title: a person's title is never replaced by the model's. */
  titledBy?: "user" | "model" | "first-line";
  createdAt: number;
  /** The last line in it. */
  lastAt: number;
  pinned: boolean;
  archivedAt?: number;
  closedAt?: number;
  /** A bot id, or "user". */
  closedBy?: string;
  /** A bot asked to close it; it closes when that turn ends. */
  closing?: string;
  unread: boolean;
  /** Lines the thread started with (a fresh thread carrying a busy one's recent messages). */
  seed?: string[];
}
/** A thread as the feed shows it. */
export interface ThreadSummary extends RoomThread {
  main: boolean;
  firstLine: string;
  /** Who started it: "user" or a bot id. */
  startedBy: string;
  replies: number;
  /** The last two replies, newest last. */
  last: { botId?: string; text: string; at: number }[];
  /** A member answering in it now. */
  working?: string;
  /** A tool approval or a question waits for the user. */
  waiting: boolean;
}

/** What the renderer shows of one channel's rounds. */
export interface RoomState {
  channelId: string;
  /** The thread this state is of. */
  conversationId: string;
  settings: RoomSettings;
  /** A round is running or about to run. */
  working: boolean;
  /** The member answering now. */
  current?: string;
  /** Members still to answer in this round, in order. */
  waiting: string[];
  queue: RoomQueued[];
  rows: RoomRow[];
  runs: Record<string, RoomRunMeta>;
  goals: GoalRun[];
  /** On "Pick automatically": the member the user last named alone keeps answering. */
  sticky?: string;
  /** Why "Pick automatically" answers with the lead right now, when it does (routing off, model missing). */
  routingProblem?: string;
  /** Each member's context in this thread, in input tokens of its last turn. */
  context: Record<string, number>;
  /** Members waiting for a turn because they are busy elsewhere, with where. */
  busy: { botId: string; since: number }[];
  thread?: RoomThread;
}
/** Above this many input tokens a member's context in a thread is flagged. */
export const CONTEXT_WARNING_TOKENS = 120_000;
/** A member busy elsewhere is waited for up to this long, then skipped this round. */
export const BUSY_WAIT_MS = 30 * 60_000;

/** The rooms feature's renderer-facing actions (`crewFeature<RoomsApi>("rooms")`). */
/** The marks a bot may leave on a channel message (react): words drawn as small icons, never emoji. */
export const REACTION_MARKS = ["agree", "done", "seen", "thanks", "question", "important"] as const;
export type ReactionMark = typeof REACTION_MARKS[number];
export interface RoomsApi {
  /** Bots' marks (react) on a conversation's turns: turn id, then bot id, then the mark. */
  reactions(conversationId: string): Promise<Record<string, Record<string, ReactionMark>>>;
  /** One thread's state; the channel's main thread when `conversationId` is absent. */
  state(channelId: string, conversationId?: string): Promise<RoomState>;
  threads(channelId: string): Promise<ThreadSummary[]>;
  /** A new thread; with text, the channel's responders answer it at once. */
  newThread(channelId: string, text?: string): Promise<{ conversationId: string }>;
  updateThread(channelId: string, conversationId: string, change: { title?: string; pinned?: boolean; archived?: boolean; closed?: boolean }): Promise<void>;
  /** A copy of a thread up to and including one run (all of it when absent). */
  forkThread(channelId: string, conversationId: string, upToRunId?: string): Promise<{ conversationId: string }>;
  /** Deletes threads (never the main one); the renderer confirms first. */
  deleteThreads(channelId: string, conversationIds: string[]): Promise<number>;
  markRead(channelId: string, conversationId: string): Promise<void>;
  /** A fresh thread that starts from this one's recent lines, for a member whose context is large. */
  continueFresh(channelId: string, conversationId: string): Promise<{ conversationId: string }>;
  routing(): Promise<RoutingSettings>;
  setRouting(settings: Partial<RoutingSettings>): Promise<RoutingSettings>;
  configure(channelId: string, settings: Partial<Pick<RoomSettings, "turns" | "timeoutMinutes" | "description">>): Promise<RoomSettings>;
  hold(channelId: string, botId: string, held: boolean): Promise<RoomSettings>;
  /** Removes a queued message before it runs. */
  unqueue(channelId: string, queuedId: string, conversationId?: string): Promise<void>;
  /** Stops the round (and any goal run) and drops the queue. */
  stop(channelId: string, conversationId?: string): Promise<void>;
  /** Channel conversations whose message waits (a busy member, or a queue behind the round). */
  waiting(): Promise<string[]>;
}

/** The goal command a message starts with to run "Finish together". */
export const GOAL_COMMAND = /^\/goal(?:\s+|$)/i;
/** The block a coordinator ends each goal turn with. Hidden from the visible reply. */
export const GOAL_TAG = "crew-goal";
export const GOAL_BLOCK = new RegExp(`<${GOAL_TAG}>[\\s\\S]*?(?:</${GOAL_TAG}>|$)`, "g");
