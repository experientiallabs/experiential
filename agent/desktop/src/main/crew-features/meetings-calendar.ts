import type { CrewChat, CrewRoster } from "../../shared.js";
import { untrustedText } from "../../../../src/runner/untrusted.js";
import { withoutOutbound } from "../connector-session.js";
import type { CrewConnectorSession } from "./types.js";

/**
 * The meetings calendar feed: an opt-in watch on a connected calendar. A read-only list-events
 * tool of one of a bot's (or channel's) connectors is called every few minutes, the way the
 * automations package polls app events; when a meeting with a video link starts, the person is
 * asked "Start notes for ...?". Nothing is recorded on its own: the notice only opens Meetings.
 */

/** Saved in the meetings feature's `calendar.json`. */
export interface CalendarFeed {
  enabled: boolean;
  /** Whose connectors are opened for the call. */
  chat: CrewChat | null;
  connectorId: string;
  connectorName: string;
  tool: string;
  everyMinutes: number;
  lastPolledAt: number;
  /** The last poll's problem, shown under the setting; null after a good poll. */
  problem: string | null;
  /** Meetings already offered (title and start), newest last, so one start asks once. */
  offered: string[];
}
export const EMPTY_FEED: CalendarFeed = { enabled: false, chat: null, connectorId: "", connectorName: "", tool: "", everyMinutes: 5, lastPolledAt: 0, problem: null, offered: [] };
export const FEED_LIMITS = { minMinutes: 5, maxMinutes: 60, offeredKept: 200, startWindowMs: 10 * 60_000, lookBehindMs: 10 * 60_000, lookAheadMs: 15 * 60_000 } as const;

/** A calendar tool a connector offers: read-only, and named for events or calendars. */
export interface CalendarSource { connectorId: string; connectorName: string; tools: string[] }
const CALENDAR_TOOL = /event|calendar|meeting/i;

export function calendarSources(sessions: readonly CrewConnectorSession[]): CalendarSource[] {
  return sessions.map((entry) => ({ connectorId: entry.id, connectorName: entry.name,
    tools: entry.session.tools.filter((tool) => tool.readOnly && CALENDAR_TOOL.test(tool.name)).map((tool) => tool.name) }))
    .filter((source) => source.tools.length);
}

export function readFeed(value: unknown): CalendarFeed {
  const stored = (value && typeof value === "object" ? value : {}) as Partial<CalendarFeed>;
  const chat = stored.chat && (stored.chat.kind === "bot" || stored.chat.kind === "channel") && typeof stored.chat.id === "string" ? { kind: stored.chat.kind, id: stored.chat.id } : null;
  const every = typeof stored.everyMinutes === "number" && Number.isFinite(stored.everyMinutes) ? Math.round(stored.everyMinutes) : EMPTY_FEED.everyMinutes;
  return {
    enabled: stored.enabled === true && !!chat, chat,
    connectorId: typeof stored.connectorId === "string" ? stored.connectorId : "",
    connectorName: typeof stored.connectorName === "string" ? stored.connectorName : "",
    tool: typeof stored.tool === "string" ? stored.tool : "",
    everyMinutes: Math.min(FEED_LIMITS.maxMinutes, Math.max(FEED_LIMITS.minMinutes, every)),
    lastPolledAt: typeof stored.lastPolledAt === "number" ? stored.lastPolledAt : 0,
    problem: typeof stored.problem === "string" ? stored.problem : null,
    offered: Array.isArray(stored.offered) ? stored.offered.filter((key): key is string => typeof key === "string").slice(-FEED_LIMITS.offeredKept) : [],
  };
}

/** Time bounds a list-events tool may take, passed only when its schema names them. */
export function pollArgs(schema: unknown, now: number): Record<string, unknown> {
  const properties = (schema as { properties?: Record<string, unknown> } | null)?.properties ?? {};
  const from = new Date(now - FEED_LIMITS.lookBehindMs).toISOString(), to = new Date(now + FEED_LIMITS.lookAheadMs).toISOString();
  const pairs: [string, unknown][] = [["timeMin", from], ["timeMax", to], ["time_min", from], ["time_max", to], ["start", from], ["end", to],
    ["startTime", from], ["endTime", to], ["start_time", from], ["end_time", to], ["after", from], ["before", to], ["maxResults", 25], ["max_results", 25]];
  return Object.fromEntries(pairs.filter(([key]) => key in properties));
}

const VIDEO_LINK = /https:\/\/(?:meet\.google\.com|[\w.-]*teams\.microsoft\.com|teams\.live\.com|[\w.-]*zoom\.us)\/[^\s"'<>)]+/i;

/** A meeting the calendar listed: what to call it, when it starts, and its video link. */
export interface CalendarMeeting { key: string; title: string; startsAt: number; link: string }

function startOf(value: unknown): number | null {
  const raw = typeof value === "object" && value ? (value as { dateTime?: unknown; date_time?: unknown }).dateTime ?? (value as { date_time?: unknown }).date_time : value;
  if (typeof raw !== "string" && typeof raw !== "number") return null;
  const at = typeof raw === "number" ? raw : Date.parse(raw);
  return Number.isFinite(at) ? at : null;
}

/** Every event object of a connector's JSON answer (nested lists and `items`/`events`/`value` wrappers). */
function eventsIn(value: unknown, depth = 0): Record<string, unknown>[] {
  if (depth > 4 || !value || typeof value !== "object") return [];
  if (Array.isArray(value)) return value.flatMap((item) => eventsIn(item, depth + 1));
  const record = value as Record<string, unknown>;
  const start = record.start ?? record.startTime ?? record.start_time ?? record.startsAt;
  if (start !== undefined) return [record];
  return Object.values(record).flatMap((item) => eventsIn(item, depth + 1));
}

/** The meetings with a video link in a list-events answer. Unparsable answers list none. Pure. */
export function meetingsIn(output: string): CalendarMeeting[] {
  let parsed: unknown;
  try { parsed = JSON.parse(output); } catch { return []; }
  return eventsIn(parsed).flatMap((event) => {
    const startsAt = startOf(event.start ?? event.startTime ?? event.start_time ?? event.startsAt);
    const link = VIDEO_LINK.exec(JSON.stringify(event))?.[0];
    if (startsAt === null || !link) return [];
    const title = [event.summary, event.title, event.subject, event.name].find((value): value is string => typeof value === "string" && !!value.trim())?.trim().slice(0, 120) ?? "";
    return [{ key: `${title}@${startsAt}`, title, startsAt, link }];
  });
}

/** Meetings that started within the start window and were not offered yet. Pure. */
export function startingNow(meetings: readonly CalendarMeeting[], offered: readonly string[], now: number): CalendarMeeting[] {
  const seen = new Set(offered);
  return meetings.filter((meeting) => meeting.startsAt <= now && now - meeting.startsAt < FEED_LIMITS.startWindowMs && !seen.has(meeting.key));
}

export interface FeedHost {
  now(): number;
  roster(): CrewRoster;
  read(): Promise<CalendarFeed>;
  write(feed: CalendarFeed): Promise<void>;
  sessions(chat: CrewChat, signal: AbortSignal): Promise<CrewConnectorSession[]>;
  /** Asks the person whether to start notes for a meeting that is starting. */
  offer(meeting: CalendarMeeting): void;
  changed(): void;
}

/** Polls the chosen calendar tool when it is due; one poll at a time. */
export class CalendarPoller {
  private timer?: ReturnType<typeof setInterval>;
  private polling = false;
  private readonly abort = new AbortController();
  constructor(private readonly host: FeedHost) {}

  start(): void {
    this.timer ??= setInterval(() => void this.tick(), 60_000);
    this.timer.unref?.();
  }
  close(): void { clearInterval(this.timer); this.timer = undefined; this.abort.abort(); }

  /** Polls when the feed is on and its interval passed. Returns the meetings offered. */
  async tick(force = false): Promise<CalendarMeeting[]> {
    if (this.polling) return [];
    const feed = await this.host.read();
    const now = this.host.now();
    if (!feed.enabled || !feed.chat || (!force && feed.lastPolledAt + feed.everyMinutes * 60_000 > now)) return [];
    this.polling = true;
    try {
      let output: string;
      try { output = await this.call(feed, now); } catch (error) {
        await this.host.write({ ...feed, lastPolledAt: now, problem: (error as Error).message.slice(0, 300) });
        this.host.changed();
        return [];
      }
      const starting = startingNow(meetingsIn(output), feed.offered, now);
      await this.host.write({ ...feed, lastPolledAt: now, problem: null, offered: [...feed.offered, ...starting.map((meeting) => meeting.key)].slice(-FEED_LIMITS.offeredKept) });
      for (const meeting of starting) this.host.offer(meeting);
      this.host.changed();
      return starting;
    } finally { this.polling = false; }
  }

  private async call(feed: CalendarFeed, now: number): Promise<string> {
    const chat = feed.chat!;
    const exists = chat.kind === "bot" ? this.host.roster().bots.some((bot) => bot.id === chat.id) : this.host.roster().channels.some((channel) => channel.id === chat.id);
    if (!exists) throw new Error("The bot whose calendar is watched no longer exists.");
    const signal = AbortSignal.any([this.abort.signal, AbortSignal.timeout(60_000)]);
    const sessions = await this.host.sessions(chat, signal);
    try {
      const entry = sessions.find((session) => session.id === feed.connectorId);
      if (!entry) throw new Error(`${feed.connectorName || "The calendar"} is not connected any more.`);
      const tool = entry.session.tools.find((candidate) => candidate.name === feed.tool);
      if (!tool?.readOnly) throw new Error(`${feed.connectorName} no longer offers ${feed.tool} as a read-only tool.`);
      // Polling only reads, and the person chose this tool when turning the feed on.
      const answer = await entry.session.call(feed.tool, pollArgs(tool.schema, now), signal, withoutOutbound);
      // Connector answers arrive fenced as untrusted data for the model; the poll parses the source's own text.
      return untrustedText(typeof answer === "string" ? answer : answer.text);
    } finally { await Promise.allSettled(sessions.map((entry) => entry.session.close())); }
  }
}
