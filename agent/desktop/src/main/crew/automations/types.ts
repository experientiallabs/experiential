/**
 * Crew automations: what makes a bot or channel act without a new message from the user.
 * Pure types shared by the host module (main) and the Automations page (renderer).
 */
import type { CrewChat } from "../../../crew-types.js";

/** The feature id: IPC channels `desktop:crew-automations:<handler>`, data in `<app data>/crew/automations/`. */
export const AUTOMATIONS_FEATURE = "automations";

/** When a schedule fires. Times are wall-clock "HH:MM" in the automation's time zone. */
export type Schedule =
  | { kind: "once"; at: number }
  | { kind: "interval"; everyMinutes: number; startAt: number }
  | { kind: "daily"; time: string }
  | { kind: "weekdays"; time: string }
  /** `days`: 0 = Sunday ... 6 = Saturday. */
  | { kind: "weekly"; time: string; days: number[] }
  /** Day of the month, 1..31; a shorter month fires on its last day. */
  | { kind: "monthly"; time: string; day: number }
  | { kind: "yearly"; time: string; month: number; day: number }
  /** Five fields: minute hour day-of-month month day-of-week. */
  | { kind: "cron"; expression: string };
export type ScheduleKind = Schedule["kind"];

/** Only a body that passes this test starts a run: the value at a dotted path equals the given text. */
export interface PayloadFilter { path: string; equals: string }

export interface WebhookSettings {
  /** Random path token: `http://127.0.0.1:<port>/hooks/<token>`. */
  token: string;
  /** Only these event types start a run (from `X-GitHub-Event`, `X-Event-Type` or the body's `type`); empty = any. */
  eventTypes: string[];
  payloadFilter?: PayloadFilter;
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
  /** Hash of the last output, so the first poll only records a baseline. */
  lastDigest?: string;
  lastPolledAt?: number;
}

export type AutomationKind = "schedule" | "webhook" | "app";
/** What to do when a run is due while the previous one still works. */
export type OverlapPolicy = "skip" | "queue";
/** Why an automation cannot run until the user acts. */
export type NeedsReason = "sign-in" | "credits" | "reconnect" | "approval" | "failing";

export interface Automation {
  id: string;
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
/** `check-back` and `wait`: a follow-up turn a bot asked for; its `automationId` is the wait's id. */
export type RunCause = "schedule" | "late" | "webhook" | "app" | "manual" | "startup" | "retry" | "check-back" | "wait";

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
}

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
  | { kind: "url"; url: string; text?: string }
  | { kind: "file"; path: string }
  | { kind: "process"; pid?: number; name?: string }
  | { kind: "conversation"; botId: string };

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

/** Limits on runs nobody watches: an automation's, a wait's or a check-back's. */
export const UNATTENDED_LIMITS = { maxMinutes: 240, maxRequests: 400, maxDenials: 5 } as const;
export const WAIT_LIMITS = { perBot: 10, total: 50, minHours: 1 / 60, maxHours: 168 } as const;
/** Missed occurrences newer than this run late on catch-up; older ones are only logged. */
export const CATCH_UP_WINDOW_MS = 12 * 60 * 60 * 1000;

export interface AutomationSettings {
  /** Keep the computer from sleeping while an automation is due within the hour or running. */
  keepAwake: boolean;
  /** Webhook listener port on 127.0.0.1; 0 picks a free one on first start and keeps it. */
  webhookPort: number;
  /** Show a system notification when an unattended run finishes, fails or needs the user. */
  notify: boolean;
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
  webhook?: { eventTypes?: string[]; payloadFilter?: PayloadFilter | null; maxPending?: number };
  app?: { connectorId: string; tool: string; args?: Record<string, unknown>; everyMinutes?: number };
  enabled?: boolean;
  overlap?: OverlapPolicy;
  continuity?: boolean;
  runOnStartup?: boolean;
  timeoutMinutes?: number;
}

/** A connector the bot may poll, with its read-only tools. */
export interface AppEventSource { connectorId: string; connectorName: string; tools: { name: string; description: string }[] }

/** Renderer-callable actions (`crewFeature<AutomationsApi>("automations")`). */
export interface AutomationsApi {
  snapshot(): Promise<AutomationsSnapshot>;
  save(id: string | null, draft: AutomationDraft): Promise<Automation>;
  setEnabled(id: string, enabled: boolean): Promise<void>;
  /** Pauses or resumes every automation in `ids`. */
  setAllEnabled(ids: string[], enabled: boolean): Promise<void>;
  runNow(id: string): Promise<AutomationRun>;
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
}

/**
 * Tool results carry these lines so chat cards can find the live record:
 * `automation_id: <id>`, `wait_id: <id>`, `undo_token: <token>`.
 */
export const RESULT_KEYS = { automation: "automation_id", wait: "wait_id", undo: "undo_token" } as const;
/** Tool names, for chat cards. */
export const AUTOMATION_TOOLS = { info: "trigger_info", trigger: "trigger", remove: "delete_trigger", waitUntil: "wait_until", listWaits: "list_waits", cancelWait: "cancel_wait", checkBack: "check_back" } as const;

/** Events the host emits (`useCrewFeatureEvent("automations", name, ...)`). */
export const AUTOMATION_EVENTS = { changed: "changed", open: "open" } as const;
