/**
 * Crew automations: what makes a bot or channel act without a new message from the user.
 * Pure types shared by the host module (main) and the Automations page (renderer).
 */
import type { CrewChat } from "../../../crew-types.js";
import type { Schedule } from "../../../../../src/schedule/schedule.js";

/** The feature id: IPC channels `desktop:crew-automations:<handler>`, data in `<app data>/crew/automations/`. */
export const AUTOMATIONS_FEATURE = "automations";

/** When a schedule fires: agent/src/schedule/schedule.ts, shared with the exp-code crons. */
export type { Schedule, ScheduleKind } from "../../../../../src/schedule/schedule.js";

/** One field a body must carry: the value at a dotted path equals the given text. */
export interface PayloadFilter { path: string; equals: string }
/** At most this many fields in a webhook's filter; a body must match every one. */
export const MAX_PAYLOAD_FILTERS = 10;

export interface WebhookSettings {
  /** Random path token: `http://127.0.0.1:<port>/hooks/<token>`. */
  token: string;
  /** Only these event types start a run (from `X-GitHub-Event`, `X-Event-Type` or the body's `type`); empty = any. */
  eventTypes: string[];
  /** Only a body matching every one of these starts a run. */
  payloadFilters?: PayloadFilter[];
  /** At most this many runs wait behind a busy bot; later calls are refused with 429. */
  maxPending: number;
  /** A short preview of the last accepted body. */
  lastBody?: string;
  lastReceivedAt?: number;
}

/** A connected connector polled for new items: an app event, where no connector can push events. */
export interface AppEventSettings {
  connectorId: string;
  connectorName: string;
  /** A read-only tool of the connector, called with `args`; new output means a new event. */
  tool: string;
  args: Record<string, unknown>;
  /** At least 15. */
  everyMinutes: number;
  /**
   * A-1082: the connector account to check when the bot holds several (its `connectionId`), with its
   * label at save time so the editor can name it after it is gone. Absent: the bot's first account.
   */
  connectionId?: string;
  accountLabel?: string;
  /** Hash of the last output, so the first poll only records a baseline. */
  lastDigest?: string;
  lastPolledAt?: number;
}

/** A local program that runs before (or instead of) the model, with the tools it declares. */
export interface ScriptSettings {
  /** JavaScript run in a sandboxed worker: an async function body that may call the declared tools. */
  source: string;
  /** What the script may use: `shell` runs a command in the bot's folder; `fetch` reads http(s) addresses. */
  tools: ("shell" | "fetch")[];
  /** A script a bot wrote runs only after the user approved this exact source (its SHA-256). */
  approvedHash?: string;
  /** Text arguments the script reads as `args`. */
  args: Record<string, string>;
}

/** A goal: keep working, turn after turn, until the bot says it is done or a budget runs out. */
export interface GoalBudget { maxTurns: number; maxCredits: number; maxMinutes: number }
export const DEFAULT_GOAL_BUDGET: GoalBudget = { maxTurns: 20, maxCredits: 200, maxMinutes: 120 };
export const GOAL_LIMITS: GoalBudget = { maxTurns: 100, maxCredits: 5000, maxMinutes: 240 };

/** A file the user attached to a routine; copied into the bot's folder (`automation-files/`) before each run. */
export interface AttachmentRef { name: string; bytes: number }

/** `arrival` (GP-58): the first time the person comes back to the app after some hours away, at most once a day. */
export type AutomationKind = "schedule" | "webhook" | "app" | "arrival" | "event";
/** GP-20: event routines answer a named event (from the automation_event tool or a loopback POST to /events/<name>). */
export const EVENT_LIMITS = { dedupeDays: 7, queue: 32 } as const;
/** When an arrival routine fires: after this many hours away (1..24); `lastDay` is the local day it last fired. */
export interface ArrivalSettings { idleHours: number; lastDay?: string }
/** What to do when a run is due while the previous one still works. */
export type OverlapPolicy = "skip" | "queue";
/** Why an automation cannot run until the user acts. */
/** Why an automation waits for the person. `timed-out`: a run hit its time limit; `app-refused`: its app keeps answering with an error. */
export type NeedsReason = "sign-in" | "credits" | "reconnect" | "approval" | "failing" | "timed-out" | "app-refused";

export interface Automation {
  id: string;
  /** GP-58: the model its runs use instead of the bot's own. */
  model?: string;
  arrival?: ArrivalSettings;
  /** GP-20: the event an `event` automation answers, like "deploy.done". */
  eventName?: string;
  /** GP-58: where a run's result also goes; `inbox` posts it to the person's Inbox beside the chat. */
  deliver?: "inbox";
  /** GP-58: the computer its runs use when they need one: the person's Mac or the bot's private sandbox. */
  computer?: "mac" | "sandbox";
  /** D-041: what its program kept between runs (at most 64 KB as JSON). */
  scriptState?: Record<string, unknown>;
  kind: AutomationKind;
  /** Short title, such as "Morning inbox summary". */
  name: string;
  /** What the bot is asked to do each time. */
  instructions: string;
  /** The bot or channel that runs it. */
  chat: CrewChat;
  schedule?: Schedule;
  /** IANA zone for the schedule's wall-clock times. */
  timeZone: string;
  webhook?: WebhookSettings;
  app?: AppEventSettings;
  enabled: boolean;
  overlap: OverlapPolicy;
  /** Each run reads a short note of what the previous run did. */
  continuity: boolean;
  /** Also run once when the app starts. */
  runOnStartup: boolean;
  /** Each run stops after this many minutes (1..240). */
  timeoutMinutes: number;
  /** How long a run is expected to take: the length of its calendar block (5..240). */
  durationMinutes: number;
  /** Runs as a goal: keeps working until done or this budget runs out. */
  goal?: GoalBudget;
  /** Runs this program first; it decides whether the model runs (and with what note). */
  script?: ScriptSettings;
  attachments?: AttachmentRef[];
  /** A retry after a failed run is due at this time. */
  retryAt?: number;
  createdAt: number;
  updatedAt: number;
  createdBy: "user" | "bot";
  /** Set while the automation cannot run until the user acts. */
  needs?: { reason: NeedsReason; detail: string; since: number };
  /** Consecutive failed runs; spaced retries back off and stop at 3. */
  failures: number;
  /** For schedules: the time the scheduler last accounted for, so missed occurrences are found after downtime. */
  checkedAt: number;
}

export type RunStatus = "queued" | "running" | "done" | "failed" | "stopped" | "limit" | "missed" | "skipped" | "refused";
/** `check-back` and `wait`: a follow-up turn a bot asked for; its `automationId` is the wait's id. `goal`: a goal the user started in chat; its `automationId` is the goal's id. */
export type RunCause = "schedule" | "late" | "webhook" | "app" | "manual" | "startup" | "retry" | "check-back" | "wait" | "goal" | "arrival" | "event";

/** One fire of an automation, kept in the history (newest 50 per automation, 1000 in all). */
export interface AutomationRun {
  id: string;
  automationId: string;
  /** Name at fire time, so history reads well after a rename or delete. */
  name: string;
  chat: CrewChat;
  cause: RunCause;
  /** When it was due (for a late or missed run, the original time). */
  dueAt: number;
  startedAt?: number;
  endedAt?: number;
  status: RunStatus;
  /** One line: why it was skipped, missed, refused or failed, or which limit it hit. */
  detail?: string;
  conversationId?: string;
  runId?: string;
  /** The bot's final reply, shortened: the next run's continuity note and the run card's preview. */
  summary?: string;
  /** Credits the run used (1 credit = 1 cent). */
  credits?: number;
  /** For a script routine: what the script printed or decided, shortened. */
  scriptOutput?: string;
  /** App events batched into this run. */
  events?: number;
  /** For a webhook or app-event run: who sent it (the app's name), for the task bubble in the chat. */
  source?: string;
  /**
   * C-080: the event that started a webhook or app-event run, shortened. Kept in the run file only:
   * the snapshot leaves it out and sets `hasPayload`; `AutomationsApi.payload` reads it.
   */
  payload?: string;
  hasPayload?: boolean;
  /** How the run before it was cut off, so this retry says it picked the work up again (C-086). */
  pickedUp?: "restart" | "lost";
  /** Why an earlier run of the same automation ended without finishing: the next retry reads it. */
  cutOff?: "restart" | "lost";
  /** A-1124: set on a run skipped because its bot was paused or over a usage cap. */
  hold?: RunHold;
  /** GP-20: a run that failed on a passing problem (a rate limit, a stall): the next try comes in 15 seconds. */
  quickRetry?: "rate-limit" | "stall";
  /** GP-20: the passing problem the run before it hit; the run row says "Retried after ...". */
  retriedAfter?: "rate-limit" | "stall";
  /** GP-20: the person read this finished run in its chat. */
  seen?: boolean;
  /** GP-20: busy skips in a row folded into this one row. */
  skippedCount?: number;
}

/** Why the app would not let a bot work when a run came due (the Crew shell's pause and spend caps). */
export interface RunHold {
  reason: "all-paused" | "paused" | "cap" | "app-cap" | "channel-cap";
  /** For a cap: its size in credits, its window, and when the window starts over (null: never). */
  credits?: number;
  period?: "day" | "month" | "total";
  resetsAt?: number | null;
}

/** One change an app-event poll found (newest 50 per automation). */
export interface AppEventRecord { id: string; automationId: string; at: number; preview: string; runId?: string; batched: boolean }

export type GoalStatus = "working" | "done" | "stopped" | "limit" | "failed";
/** A goal: a loop of turns in one chat until the bot calls `goal_done` or the budget runs out. */
export interface GoalRun {
  id: string;
  chat: CrewChat;
  conversationId: string;
  goal: string;
  status: GoalStatus;
  budget: GoalBudget;
  turns: number;
  credits: number;
  startedAt: number;
  endedAt?: number;
  /** The bot's last progress note, or its summary when done. */
  progress?: string;
  detail?: string;
  /** Set when an automation started it. */
  automationId?: string;
  runIds: string[];
  /** The person hid its card from the chat's Goals panel (C-147); Restore shows it again. */
  dismissed?: boolean;
}

export type ReclaimMode = "off" | "report" | "auto";
/** One folder idle reclaim found in a bot's own folder: rebuildable installs and caches. */
export interface ReclaimItem { chat: CrewChat; path: string; kind: string; bytes: number }
export interface ReclaimReport { at: number; mode: ReclaimMode; items: ReclaimItem[]; freedBytes: number }

/** What a health report says about one automation. */
export interface AutomationHealth { id: string; name: string; level: "ok" | "warning" | "problem"; lines: string[] }
export interface HealthReport { at: number; lines: string[]; automations: AutomationHealth[] }

/** A webhook call, accepted or not (newest 100 per webhook). */
export interface WebhookCall {
  id: string;
  automationId: string;
  at: number;
  /** `accepted`, or the reason it was refused. */
  outcome: "accepted" | "bad-secret" | "bad-signature" | "filtered" | "duplicate" | "paused" | "too-many" | "too-large" | "bad-request";
  status: number;
  eventType?: string;
  preview?: string;
  runId?: string;
}

/** What a waiting bot watches for. No model call happens until it holds or the wait ends. */
export type WaitCondition =
  | { kind: "time"; at: number }
  /** GP-20: `missing` waits for the address to stop answering (or stop showing `text`). */
  | { kind: "url"; url: string; text?: string; missing?: boolean }
  /** GP-20: `missing` waits for it to go; `changed` for its modified time to move from `baseline`. */
  | { kind: "file"; path: string; missing?: boolean; changed?: boolean; baseline?: number | null }
  /** GP-20: `running` waits for the process to start instead of to end. */
  | { kind: "process"; pid?: number; name?: string; running?: boolean }
  | { kind: "conversation"; botId: string }
  /** GP-20: any conversation (a thread) has nothing running. */
  | { kind: "thread"; conversationId: string }
  /**
   * D-040: the requests (runs) of up to ten conversations, such as threads this bot started: each target's
   * next run to end (or the named run). `succeeded` needs them to finish without an error; `settled` any end.
   * `all` waits for every target, `any` for the first. `ended` keeps the outcomes heard so far.
   */
  | { kind: "request"; targets: { conversationId: string; runId?: string }[]; until: "settled" | "succeeded"; mode: "all" | "any"; ended?: Record<string, "succeeded" | "failed"> };

/** A check-back (`time`) or a wait: one follow-up turn in the same chat when it holds or times out. */
export interface Wait {
  id: string;
  chat: CrewChat;
  /** The bot that asked for it. */
  botId: string;
  label: string;
  condition: WaitCondition;
  /** What the bot told itself to do when it comes back. */
  followUp: string;
  createdAt: number;
  /** The wait gives up and reports at this time (1..168 hours after creation). */
  endsAt: number;
  /** Times the condition was checked. */
  checks: number;
  /** The last check's problem, if any (for example a URL that did not answer). */
  problem?: string;
}

/** Limits on runs nobody watches live in ./unattended.ts (the one implementation). */
export { UNATTENDED_LIMITS } from "./unattended.js";
export const WAIT_LIMITS = { perBot: 10, total: 50, minHours: 1 / 60, maxHours: 168 } as const;
/** GP-20: a check-back may be up to 90 days away, at most ten open per chat. */
export const CHECK_BACK_LIMITS = { maxDays: 90, perChat: 10 } as const;
/** Missed occurrences newer than this run late on catch-up; older ones are only logged. */
export const CATCH_UP_WINDOW_MS = 12 * 60 * 60 * 1000;

export interface AutomationSettings {
  /** Keep the computer from sleeping while an automation is due within the hour or running. */
  keepAwake: boolean;
  /** Webhook listener port on 127.0.0.1; 0 picks a free one on first start and keeps it. */
  webhookPort: number;
  /** Show a system notification when an unattended run finishes, fails or needs the user. */
  notify: boolean;
  /** Idle reclaim of rebuildable folders (node_modules, virtual environments, caches) in bots' own folders. */
  reclaim: ReclaimMode;
  /** A bot's folder counts as idle after this many days without a run (1..90). */
  reclaimIdleDays: number;
}

/** The Automations page's snapshot. */
export interface AutomationsSnapshot {
  automations: (Automation & { nextAt: number | null; lastRun?: AutomationRun; pending: number })[];
  runs: AutomationRun[];
  waits: Wait[];
  settings: AutomationSettings;
  /** `http://127.0.0.1:<port>`, or null while the listener is not running. */
  webhookBase: string | null;
  webhookProblem: string | null;
  /** GP-19: the computer runs on battery, so a due run does not hold it awake (a working one still does). */
  onBattery?: boolean;
  goals: GoalRun[];
  appEvents: AppEventRecord[];
  reclaim: ReclaimReport | null;
  /** Missed occurrences found on the last catch-up (shown once on the page). */
  missed: number;
  /** Set when the store could not be read: the page is read-only until this clears. */
  problem: string | null;
  now: number;
  timeZone: string;
}

/** A draft from the editors. Leave a field out to keep its value. */
export interface AutomationDraft {
  kind?: AutomationKind;
  name?: string;
  instructions?: string;
  chat?: CrewChat;
  schedule?: Schedule;
  timeZone?: string;
  webhook?: { eventTypes?: string[]; payloadFilters?: PayloadFilter[] | null; maxPending?: number };
  /** `connectionId`: the account to check; null or absent picks the bot's first account. */
  app?: { connectorId: string; tool: string; args?: Record<string, unknown>; everyMinutes?: number; connectionId?: string | null; accountLabel?: string };
  enabled?: boolean;
  overlap?: OverlapPolicy;
  continuity?: boolean;
  runOnStartup?: boolean;
  timeoutMinutes?: number;
  durationMinutes?: number;
  /** Null removes it. */
  goal?: GoalBudget | null;
  /** GP-58: a model for this routine's runs; null goes back to the bot's own. */
  model?: string | null;
  arrival?: { idleHours: number };
  eventName?: string;
  deliver?: "chat" | "inbox";
  computer?: "mac" | "sandbox" | null;
  /** Null removes it. A changed source needs approval again unless the user saved it. */
  script?: { source: string; tools: ScriptSettings["tools"]; args?: Record<string, string> } | null;
}

/** A connector the bot may poll, with its read-only tools. */
export interface AppEventSource {
  connectorId: string; connectorName: string; tools: { name: string; description: string }[];
  /** The accounts of this connector the bot holds, in order; the first is the automatic choice. */
  accounts: { connectionId: string; label: string }[];
}

/** Renderer-callable actions (`crewFeature<AutomationsApi>("automations")`). */
export interface AutomationsApi {
  snapshot(): Promise<AutomationsSnapshot>;
  save(id: string | null, draft: AutomationDraft): Promise<Automation>;
  setEnabled(id: string, enabled: boolean): Promise<void>;
  /** Pauses or resumes every automation in `ids`. */
  setAllEnabled(ids: string[], enabled: boolean): Promise<void>;
  runNow(id: string): Promise<AutomationRun>;
  /** GP-20: the secret a loopback POST to /events/<name> carries. */
  eventsSecret(): Promise<string>;
  /** GP-20: the person read these finished runs. */
  markSeen(runIds: string[]): Promise<void>;
  /** GP-58: checks an app-event routine's app now; says whether it found something new. */
  syncNow(id: string): Promise<"baseline" | "event" | "same">;
  /** Deletes it and returns an undo token (valid for ten minutes). */
  remove(id: string): Promise<string>;
  undo(token: string): Promise<void>;
  /** A new secret for a webhook; the old one stops working. Returns the new secret, shown once. */
  rotateSecret(id: string): Promise<string>;
  /** The secret of a webhook, for the Copy action. */
  secret(id: string): Promise<string>;
  /** Sends a sample call to the webhook through the listener, as a test. */
  testWebhook(id: string): Promise<WebhookCall>;
  calls(id: string): Promise<WebhookCall[]>;
  /** Stops a waiting automation run or a wait. */
  stopRun(runId: string): Promise<void>;
  cancelWait(id: string): Promise<void>;
  setSettings(settings: Partial<AutomationSettings>): Promise<AutomationSettings>;
  /** Connectors of this bot that can be polled for app events. */
  appSources(chat: CrewChat): Promise<AppEventSource[]>;
  /** Clears the once-shown missed-runs count. */
  dismissMissed(): Promise<void>;
  /** Starts a goal in a bot or channel: it works until done or the budget runs out. */
  startGoal(chat: CrewChat, goal: string, budget?: Partial<GoalBudget>): Promise<GoalRun>;
  stopGoal(id: string): Promise<void>;
  /** Hides a goal's card in the chat's Goals panel, or shows it again. */
  dismissGoal(id: string, dismissed: boolean): Promise<void>;
  /** The event that started a webhook or app-event run, or null when none was kept. */
  payload(runId: string): Promise<string | null>;
  /** Approves a script routine's current source so it may run. */
  approveScript(id: string): Promise<void>;
  /** Runs the script now without the model, and returns what it printed and decided. */
  testScript(id: string): Promise<{ output: string; run: boolean; note?: string }>;
  /** Opens a file chooser and attaches the chosen files (up to 10, 10 MB each). */
  addAttachments(id: string): Promise<Automation>;
  removeAttachment(id: string, name: string): Promise<Automation>;
  health(): Promise<HealthReport>;
  /** Looks for idle folders now; deletes them only in `auto` mode or when `remove` is true. */
  reclaimNow(remove?: boolean): Promise<ReclaimReport>;
}

/**
 * Tool results carry these lines so chat cards can find the live record:
 * `automation_id: <id>`, `wait_id: <id>`, `undo_token: <token>`.
 */
export const RESULT_KEYS = { automation: "automation_id", wait: "wait_id", undo: "undo_token", goal: "goal_id", name: "automation_name" } as const;
/** Tool names, for chat cards. */
export const AUTOMATION_TOOLS = { info: "trigger_info", trigger: "trigger", remove: "delete_trigger", waitUntil: "wait_until", listWaits: "list_waits", cancelWait: "cancel_wait", checkBack: "check_back", goalDone: "goal_done", goalProgress: "goal_progress", event: "automation_event" } as const;

/** Events the host emits (`useCrewFeatureEvent("automations", name, ...)`). */
export const AUTOMATION_EVENTS = { changed: "changed", open: "open" } as const;
