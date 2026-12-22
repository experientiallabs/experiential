/**
 * Calendar arithmetic: day ranges in a zone, automations projected onto them (bounded), past runs
 * and waits as markers, and side-by-side lanes for blocks that overlap. Pure.
 */
import type { CrewChat } from "../../../shared.js";
import type { AutomationsSnapshot, RunStatus, Schedule } from "../../../main/crew/automations/types.js";
import { describeSchedule, occurrences, wallClock, zonedEpoch } from "../../../main/crew/automations/schedule.js";
import type { Entry } from "./logic.js";

const MINUTE = 60_000;
const HOUR = 60 * MINUTE;
/** Pixels per hour of the grid. */
export const HOUR_PX = 48;
/** A block's length when nothing says how long it takes (past runs, waits). */
export const BLOCK_MINUTES = 30;
/** The shortest block drawn, so a five-minute run stays readable. */
export const MIN_BLOCK_PX = 22;
/** Most occurrences projected per automation per range. */
export const PROJECTION_LIMIT = 200;

/** Midnight of the day containing `epoch`, in a zone. */
export function startOfDay(epoch: number, timeZone: string): number {
  const wall = wallClock(epoch, timeZone);
  return zonedEpoch(wall.year, wall.month, wall.day, 0, 0, timeZone);
}
/** Midnight `count` days after the day of `dayStart` (calendar days, so a clock change stays exact). */
export function addDays(dayStart: number, count: number, timeZone: string): number {
  const wall = wallClock(dayStart, timeZone);
  const date = new Date(Date.UTC(wall.year, wall.month - 1, wall.day + count));
  return zonedEpoch(date.getUTCFullYear(), date.getUTCMonth() + 1, date.getUTCDate(), 0, 0, timeZone);
}
/** The day starts shown: one day, or the Monday-first week around `anchor`. */
export function rangeDays(anchor: number, mode: "day" | "week", timeZone: string): number[] {
  const day = startOfDay(anchor, timeZone);
  if (mode === "day") return [day];
  const monday = addDays(day, -((wallClock(day, timeZone).weekday + 6) % 7), timeZone);
  return Array.from({ length: 7 }, (_, index) => addDays(monday, index, timeZone));
}
/**
 * "Dec 14 - 20, 2026", "Dec 28, 2026 - Jan 3, 2027" or "Thursday, Dec 17, 2026" in English; another
 * language gets its own range format, with a plain hyphen.
 */
export function rangeTitle(days: number[], timeZone: string, locale = "en"): string {
  // The grid counts Gregorian days, so the title does too (fa would otherwise name the solar month).
  const tag = locale === "en" ? "en-US" : `${locale}-u-ca-gregory`;
  const format = (epoch: number, options: Intl.DateTimeFormatOptions) => new Intl.DateTimeFormat(tag, { timeZone, ...options }).format(epoch);
  const first = days[0]!, last = days.at(-1)!;
  if (days.length === 1) return format(first, { weekday: "long", month: "short", day: "numeric", year: "numeric" });
  if (tag !== "en-US") return new Intl.DateTimeFormat(tag, { timeZone, month: "short", day: "numeric", year: "numeric" }).formatRange(first, last).replace(/\s*[\u2013\u2014]\s*/g, " - ");
  const [a, b] = [wallClock(first, timeZone), wallClock(last, timeZone)];
  if (a.year !== b.year) return `${format(first, { month: "short", day: "numeric", year: "numeric" })} - ${format(last, { month: "short", day: "numeric", year: "numeric" })}`;
  if (a.month !== b.month) return `${format(first, { month: "short", day: "numeric" })} - ${format(last, { month: "short", day: "numeric" })}, ${b.year}`;
  return `${format(first, { month: "short", day: "numeric" })} - ${b.day}, ${b.year}`;
}
/** "GMT-5". */
export function zoneLabel(timeZone: string, at: number, locale = "en"): string {
  const part = new Intl.DateTimeFormat(locale === "en" ? "en-US" : locale, { timeZone, timeZoneName: "shortOffset" }).formatToParts(at).find((entry) => entry.type === "timeZoneName");
  return part?.value ?? timeZone;
}

/** 42 cells of a Monday-first month view. */
export function monthGrid(year: number, month: number): { year: number; month: number; day: number; inMonth: boolean }[] {
  const first = new Date(Date.UTC(year, month - 1, 1));
  const lead = (first.getUTCDay() + 6) % 7;
  return Array.from({ length: 42 }, (_, index) => {
    const date = new Date(Date.UTC(year, month - 1, 1 - lead + index));
    return { year: date.getUTCFullYear(), month: date.getUTCMonth() + 1, day: date.getUTCDate(), inMonth: date.getUTCMonth() === month - 1 };
  });
}

export type ItemKind = "next" | "run" | "wait";
export interface CalendarItem {
  key: string;
  kind: ItemKind;
  at: number;
  title: string;
  chat: CrewChat;
  automationId?: string;
  status?: RunStatus;
  paused?: boolean;
  needs?: boolean;
  /** Can be dragged to another time. */
  movable?: boolean;
  /** How long it takes, for the block's height. */
  minutes?: number;
}
/** A schedule too dense to draw as blocks: one strip per day. */
export interface CalendarBand { key: string; day: number; automationId: string; title: string; chat: CrewChat; paused: boolean }

/** A schedule that fires more than about once an hour on average is drawn as a band. */
export function isDense(schedule: Schedule, timeZone: string, from: number): boolean {
  // An interval kept to a few active hours (GP-58) is judged by how often it really runs, as a cron is.
  if (schedule.kind === "interval" && !schedule.from && !schedule.to && !schedule.days) return schedule.everyMinutes < 60;
  if (schedule.kind !== "cron" && schedule.kind !== "interval") return false;
  return occurrences(schedule, timeZone, from, from + 24 * HOUR, 25).length > 24;
}

/** What the grid shows for `days`: future occurrences, past runs, waits (of chats `allowChat` keeps) and dense bands. */
export function project(snapshot: Pick<AutomationsSnapshot, "automations" | "runs" | "waits" | "timeZone">, entries: readonly Entry[], days: number[], now: number,
  allowChat: (chat: CrewChat) => boolean = () => true): { items: CalendarItem[]; bands: CalendarBand[] } {
  const from = days[0]!, until = addDays(days.at(-1)!, 1, snapshot.timeZone);
  const items: CalendarItem[] = [];
  const bands: CalendarBand[] = [];
  const ids = new Set(entries.map((entry) => entry.id));
  for (const entry of entries) {
    if (!entry.schedule) continue;
    const title = entry.name;
    if (isDense(entry.schedule, entry.timeZone, Math.max(from, now))) {
      for (const day of days) {
        const next = addDays(day, 1, snapshot.timeZone);
        if (next <= now) continue;
        if (occurrences(entry.schedule, entry.timeZone, Math.max(day, now) - 1, next - 1, 1).length)
          bands.push({ key: `${entry.id}:${day}`, day, automationId: entry.id, title: `${describeSchedule(entry.schedule, entry.timeZone)}: ${title}`, chat: entry.chat, paused: !entry.enabled });
      }
      continue;
    }
    const movable = entry.schedule.kind !== "interval" && entry.schedule.kind !== "cron";
    for (const at of occurrences(entry.schedule, entry.timeZone, Math.max(from, now) - 1, until - 1, PROJECTION_LIMIT))
      items.push({ key: `${entry.id}:${at}`, kind: "next", at, title, chat: entry.chat, automationId: entry.id, paused: !entry.enabled, needs: !!entry.needs, movable, minutes: entry.durationMinutes });
  }
  for (const run of snapshot.runs) {
    const at = run.startedAt ?? run.dueAt;
    const followUp = run.cause === "check-back" || run.cause === "wait";
    if (at < from || at >= until || !(ids.has(run.automationId) || (followUp && allowChat(run.chat)))) continue;
    const minutes = run.endedAt && run.startedAt ? Math.max(5, Math.round((run.endedAt - run.startedAt) / MINUTE)) : undefined;
    items.push({ key: `run:${run.id}`, kind: "run", at, title: run.name, chat: run.chat, automationId: followUp ? undefined : run.automationId, status: run.status, minutes });
  }
  for (const wait of snapshot.waits) {
    const at = wait.condition.kind === "time" ? wait.condition.at : wait.endsAt;
    if (at < from || at >= until || !allowChat(wait.chat)) continue;
    items.push({ key: `wait:${wait.id}`, kind: "wait", at, title: wait.label, chat: wait.chat });
  }
  return { items: items.sort((a, b) => a.at - b.at), bands };
}

export interface Placed<T> { item: T; top: number; height: number; lane: number; lanes: number }
/**
 * Positions one day's items: top from the time, height from how long it takes (or a nominal
 * half hour, never under MIN_BLOCK_PX, never past midnight), and side-by-side lanes for
 * items whose blocks overlap (every item of an overlapping cluster shares the cluster's lane count).
 */
export function layoutDay<T extends { at: number; minutes?: number }>(items: readonly T[], dayStart: number): Placed<T>[] {
  const sorted = [...items].sort((a, b) => a.at - b.at);
  const placed: Placed<T>[] = [];
  let cluster: Placed<T>[] = [];
  let laneEnds: number[] = [];
  let clusterEnd = 0;
  const close = () => { for (const entry of cluster) entry.lanes = laneEnds.length; cluster = []; laneEnds = []; };
  for (const item of sorted) {
    const top = ((item.at - dayStart) / HOUR) * HOUR_PX;
    const height = Math.min(24 * HOUR_PX - top, Math.max(MIN_BLOCK_PX, ((item.minutes ?? BLOCK_MINUTES) / 60) * HOUR_PX));
    if (cluster.length && top >= clusterEnd) close();
    let lane = laneEnds.findIndex((end) => end <= top);
    if (lane === -1) { lane = laneEnds.length; laneEnds.push(0); }
    laneEnds[lane] = top + height;
    clusterEnd = cluster.length ? Math.max(clusterEnd, top + height) : top + height;
    const entry = { item, top, height, lane, lanes: 1 };
    cluster.push(entry);
    placed.push(entry);
  }
  close();
  return placed;
}

/** The time at a grid offset, snapped to 15 minutes. */
export function timeAt(dayStart: number, offsetY: number, timeZone: string): number {
  const minutes = Math.max(0, Math.min(24 * 60 - 15, Math.round(((offsetY / HOUR_PX) * 60) / 15) * 15));
  const wall = wallClock(dayStart, timeZone);
  return zonedEpoch(wall.year, wall.month, wall.day, Math.floor(minutes / 60), minutes % 60, timeZone);
}

/** A duration from a resize drag: the new block bottom, snapped to 15 minutes, within 5..240. */
export function resizedMinutes(top: number, bottom: number): number {
  const minutes = Math.round((((bottom - top) / HOUR_PX) * 60) / 15) * 15;
  return Math.max(5, Math.min(240, minutes));
}

/**
 * A schedule moved to `at`: a one-off takes the new instant; a repeating wall-clock schedule takes
 * the new time of day (in its own zone). Intervals and cron schedules do not move.
 */
export function retime(schedule: Schedule, at: number, timeZone: string): Schedule | null {
  const wall = wallClock(at, timeZone);
  const time = `${String(wall.hour).padStart(2, "0")}:${String(wall.minute).padStart(2, "0")}`;
  switch (schedule.kind) {
    case "once": return { kind: "once", at };
    case "daily": case "weekdays": case "weekly": case "monthly": case "yearly": return { ...schedule, time };
    case "interval": case "cron": return null;
  }
}
