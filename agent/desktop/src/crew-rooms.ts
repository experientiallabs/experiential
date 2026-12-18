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
}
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
  goalId?: string;
  /** The members its reply @mentions, filled in when the reply ends. */
  addressees?: string[];
  /** The visible line the turn answers (for a mention: the waking bot's words). */
  brief?: string;
}

export type RoomRowKind =
  /** The user's message that woke nobody (a plain message on "Only who I @mention"): drawn as the user's bubble. */
  | "message"
  | "held" | "skipped" | "passed" | "outsider" | "ambiguous" | "nobody" | "timeout" | "stopped" | "posted"
  | "routing" | "resumed" | "limit" | "goal" | "refused";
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

/** What the renderer shows of one channel's rounds. */
export interface RoomState {
  channelId: string;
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
}

/** The rooms feature's renderer-facing actions (`crewFeature<RoomsApi>("rooms")`). */
export interface RoomsApi {
  state(channelId: string): Promise<RoomState>;
  routing(): Promise<RoutingSettings>;
  setRouting(settings: Partial<RoutingSettings>): Promise<RoutingSettings>;
  configure(channelId: string, settings: Partial<Pick<RoomSettings, "turns" | "timeoutMinutes">>): Promise<RoomSettings>;
  hold(channelId: string, botId: string, held: boolean): Promise<RoomSettings>;
  /** Removes a queued message before it runs. */
  unqueue(channelId: string, queuedId: string): Promise<void>;
  /** Stops the round (and any goal run) and drops the queue. */
  stop(channelId: string): Promise<void>;
}

/** The goal command a message starts with to run "Finish together". */
export const GOAL_COMMAND = /^\/goal(?:\s+|$)/i;
/** The block a coordinator ends each goal turn with. Hidden from the visible reply. */
export const GOAL_TAG = "crew-goal";
export const GOAL_BLOCK = new RegExp(`<${GOAL_TAG}>[\\s\\S]*?(?:</${GOAL_TAG}>|$)`, "g");
