/**
 * Schedule arithmetic shared by exp-code's crons (cli) and the desktop app's Crew automations
 * (main process and renderer): when a schedule fires, in its own time zone, and how to say it in
 * one line. No Node imports, so the renderer bundle can use it too.
 *
 * Clock changes: a wall-clock time a change skips (02:30 on a spring-forward day) runs once, moved
 * forward by the gap; a time a change repeats (01:30 on a fall-back day) runs once, at its first
 * instance.
 */

/** When a schedule fires. Times are wall-clock "HH:MM" in the automation's time zone. */
export type Schedule =
  | { kind: "once"; at: number }
  /**
   * Every few minutes from `startAt`. GP-58: optionally only between `from` and `to` ("HH:MM", local,
   * `to` not included) and on `days` (0 = Sunday ... 6 = Saturday).
   */
  | { kind: "interval"; everyMinutes: number; startAt: number; from?: string; to?: string; days?: number[] }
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

const MINUTE = 60_000;
const DAY = 24 * 60 * MINUTE;
export const WEEKDAY_NAMES = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"] as const;
export const MONTH_NAMES = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"] as const;

export interface WallClock { year: number; month: number; day: number; hour: number; minute: number; weekday: number }

const formatters = new Map<string, Intl.DateTimeFormat>();
function formatter(timeZone: string): Intl.DateTimeFormat {
  let entry = formatters.get(timeZone);
  if (!entry) {
    entry = new Intl.DateTimeFormat("en-US", { timeZone, hourCycle: "h23", year: "numeric", month: "numeric", day: "numeric", hour: "numeric", minute: "numeric", weekday: "short" });
    formatters.set(timeZone, entry);
  }
  return entry;
}
const SHORT_DAYS = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];

/** Whether the runtime knows this IANA zone. */
export function isTimeZone(value: unknown): value is string {
  if (typeof value !== "string" || !value || value.length > 64) return false;
  try { formatter(value); return true; } catch { return false; }
}

/** The wall clock in a zone at an instant. */
export function wallClock(epoch: number, timeZone: string): WallClock {
  const parts: Record<string, string> = {};
  for (const part of formatter(timeZone).formatToParts(new Date(epoch))) parts[part.type] = part.value;
  return { year: Number(parts.year), month: Number(parts.month), day: Number(parts.day), hour: Number(parts.hour) % 24, minute: Number(parts.minute), weekday: SHORT_DAYS.indexOf(parts.weekday!) };
}

/**
 * The instant a wall-clock time happens in a zone. A time skipped by a clock change moves forward
 * by the gap; a repeated time takes its first instance.
 */
export function zonedEpoch(year: number, month: number, day: number, hour: number, minute: number, timeZone: string): number {
  const target = Date.UTC(year, month - 1, day, hour, minute);
  let guess = target;
  for (let step = 0; step < 3; step += 1) {
    const wall = wallClock(guess, timeZone);
    const seen = Date.UTC(wall.year, wall.month - 1, wall.day, wall.hour, wall.minute);
    if (seen === target) break;
    guess += target - seen;
  }
  // Prefer the earlier instance of a repeated hour.
  const earlier = guess - 60 * MINUTE;
  const wall = wallClock(earlier, timeZone);
  if (Date.UTC(wall.year, wall.month - 1, wall.day, wall.hour, wall.minute) === target) return earlier;
  return guess;
}

const TIME = /^([01]?\d|2[0-3]):([0-5]\d)$/;
export function parseTime(value: string): { hour: number; minute: number } {
  const match = TIME.exec(value);
  if (!match) throw new Error(`"${value}" is not a time like 09:30.`);
  return { hour: Number(match[1]), minute: Number(match[2]) };
}

interface CronFields { minutes: number[]; hours: number[]; days: Set<number>; months: Set<number>; weekdays: Set<number>; anyDay: boolean; anyWeekday: boolean }
const CRON_NAMES: Record<string, number> = { jan: 1, feb: 2, mar: 3, apr: 4, may: 5, jun: 6, jul: 7, aug: 8, sep: 9, oct: 10, nov: 11, dec: 12, sun: 0, mon: 1, tue: 2, wed: 3, thu: 4, fri: 5, sat: 6 };

function cronField(text: string, min: number, max: number, label: string): number[] {
  const values = new Set<number>();
  const number = (token: string) => {
    const value = /^\d+$/.test(token) ? Number(token) : CRON_NAMES[token.toLowerCase()];
    if (value === undefined || value < min || value > max + (label === "day of week" ? 1 : 0)) throw new Error(`The ${label} field has "${token}", outside ${min}-${max}.`);
    return label === "day of week" && value === 7 ? 0 : value;
  };
  for (const part of text.split(",")) {
    const [range, stepText] = part.split("/");
    const step = stepText === undefined ? 1 : Number(stepText);
    if (!Number.isInteger(step) || step < 1) throw new Error(`The ${label} field has a bad step "${part}".`);
    let start: number, end: number;
    if (range === "*") { start = min; end = max; }
    else if (range!.includes("-")) { const [a, b] = range!.split("-"); start = number(a!); end = number(b!); }
    else { start = number(range!); end = stepText === undefined ? start : max; }
    if (end < start) throw new Error(`The ${label} field has a backwards range "${part}".`);
    for (let value = start; value <= end; value += step) values.add(value);
  }
  return [...values].sort((a, b) => a - b);
}

/** Parses five cron fields, or throws a readable error. */
export function parseCron(expression: string): CronFields {
  const fields = expression.trim().split(/\s+/);
  if (fields.length !== 5) throw new Error("A cron schedule has five fields: minute hour day month weekday.");
  const [minute, hour, day, month, weekday] = fields as [string, string, string, string, string];
  return {
    minutes: cronField(minute, 0, 59, "minute"), hours: cronField(hour, 0, 23, "hour"),
    days: new Set(cronField(day, 1, 31, "day of month")), months: new Set(cronField(month, 1, 12, "month")),
    weekdays: new Set(cronField(weekday, 0, 6, "day of week")), anyDay: day === "*", anyWeekday: weekday === "*",
  };
}

const daysInMonth = (year: number, month: number) => new Date(Date.UTC(year, month, 0)).getUTCDate();

/** The times of day a schedule fires on a local date, or none. */
function timesOn(schedule: Schedule, cron: CronFields | null, year: number, month: number, day: number): { hour: number; minute: number }[] {
  const weekday = new Date(Date.UTC(year, month - 1, day)).getUTCDay();
  switch (schedule.kind) {
    case "daily": return [parseTime(schedule.time)];
    case "weekdays": return weekday >= 1 && weekday <= 5 ? [parseTime(schedule.time)] : [];
    case "weekly": return schedule.days.includes(weekday) ? [parseTime(schedule.time)] : [];
    case "monthly": return Math.min(schedule.day, daysInMonth(year, month)) === day ? [parseTime(schedule.time)] : [];
    case "yearly": return schedule.month === month && Math.min(schedule.day, daysInMonth(year, month)) === day ? [parseTime(schedule.time)] : [];
    case "cron": {
      if (!cron!.months.has(month)) return [];
      // Standard cron: when both day fields are restricted, either one matching is enough.
      const dayMatch = cron!.days.has(day), weekdayMatch = cron!.weekdays.has(weekday);
      const matches = cron!.anyDay && cron!.anyWeekday ? true : cron!.anyDay ? weekdayMatch : cron!.anyWeekday ? dayMatch : dayMatch || weekdayMatch;
      return matches ? cron!.hours.flatMap((hour) => cron!.minutes.map((minute) => ({ hour, minute }))) : [];
    }
    default: return [];
  }
}

/** Whether an interval may fire at an instant: inside its hours and on its days, when it has them. */
function activeWindow(schedule: Extract<Schedule, { kind: "interval" }>, timeZone: string): (at: number) => boolean {
  if (!schedule.from && !schedule.to && !schedule.days) return () => true;
  const minutesOf = (time: string) => { if (time === "24:00") return 24 * 60; const { hour, minute } = parseTime(time); return hour * 60 + minute; };
  const from = schedule.from ? minutesOf(schedule.from) : 0, to = schedule.to ? minutesOf(schedule.to) : 24 * 60;
  return (at) => {
    const wall = wallClock(at, timeZone);
    const minute = wall.hour * 60 + wall.minute;
    const weekday = new Date(Date.UTC(wall.year, wall.month - 1, wall.day)).getUTCDay();
    return minute >= from && minute < to && (!schedule.days || schedule.days.includes(weekday));
  };
}

/**
 * Every time a schedule fires in `(after, until]`, oldest first, at most `limit` of them.
 * A dense schedule (a cron every minute) is bounded by `limit`.
 */
export function occurrences(schedule: Schedule, timeZone: string, after: number, until: number, limit = 500): number[] {
  if (until <= after || limit <= 0) return [];
  if (schedule.kind === "once") return schedule.at > after && schedule.at <= until ? [schedule.at] : [];
  if (schedule.kind === "interval") {
    const every = schedule.everyMinutes * MINUTE;
    const result: number[] = [];
    let next = schedule.startAt > after ? schedule.startAt : schedule.startAt + (Math.floor((after - schedule.startAt) / every) + 1) * every;
    const inWindow = activeWindow(schedule, timeZone);
    // A window skips most steps; the walk stays bounded (about two years of five-minute steps).
    for (let steps = 0; next <= until && result.length < limit && steps < 250_000; next += every, steps++) if (inWindow(next)) result.push(next);
    return result;
  }
  const cron = schedule.kind === "cron" ? parseCron(schedule.expression) : null;
  const result: number[] = [];
  const start = wallClock(after, timeZone);
  // Walk local dates; a day is at most 25 hours, so stepping by calendar date stays exact.
  let cursor = Date.UTC(start.year, start.month - 1, start.day);
  const lastDay = Date.UTC(wallClock(until, timeZone).year, wallClock(until, timeZone).month - 1, wallClock(until, timeZone).day);
  for (; cursor <= lastDay && result.length < limit; cursor += DAY) {
    const date = new Date(cursor);
    const [year, month, day] = [date.getUTCFullYear(), date.getUTCMonth() + 1, date.getUTCDate()];
    for (const time of timesOn(schedule, cron, year, month, day)) {
      const at = zonedEpoch(year, month, day, time.hour, time.minute, timeZone);
      if (at > after && at <= until) result.push(at);
      if (result.length >= limit) break;
    }
  }
  // Two skipped times can land on one instant (02:30 and 03:30 both run at 03:30): run once.
  return [...new Set(result)].sort((a, b) => a - b);
}

/** The next time a schedule fires after `after`, within about two years, or null. */
export function nextOccurrence(schedule: Schedule, timeZone: string, after: number): number | null {
  if (schedule.kind === "once") return schedule.at > after ? schedule.at : null;
  // Look ahead in growing windows so a daily schedule costs one short walk.
  for (const span of [2 * DAY, 40 * DAY, 800 * DAY]) {
    const [first] = occurrences(schedule, timeZone, after, after + span, 1);
    if (first !== undefined) return first;
  }
  return null;
}

function clock(time: string): string {
  const { hour, minute } = parseTime(time);
  const suffix = hour < 12 ? "AM" : "PM";
  const twelve = hour % 12 === 0 ? 12 : hour % 12;
  return minute === 0 ? `${twelve} ${suffix}` : `${twelve}:${String(minute).padStart(2, "0")} ${suffix}`;
}
const ordinal = (day: number) => `${day}${day % 10 === 1 && day !== 11 ? "st" : day % 10 === 2 && day !== 12 ? "nd" : day % 10 === 3 && day !== 13 ? "rd" : "th"}`;
const list = (items: string[]) => items.length > 1 ? `${items.slice(0, -1).join(", ")} and ${items.at(-1)}` : items[0] ?? "";

/** A schedule in a short sentence fragment: "Every weekday at 9 AM". */
export function describeSchedule(schedule: Schedule, timeZone: string): string {
  switch (schedule.kind) {
    case "once": return `Once on ${new Intl.DateTimeFormat("en-US", { timeZone, month: "short", day: "numeric" }).format(schedule.at)} at ${new Intl.DateTimeFormat("en-US", { timeZone, hour: "numeric", minute: "2-digit" }).format(schedule.at)}`;
    case "interval": {
      const minutes = schedule.everyMinutes;
      const every = minutes % 1440 === 0 ? `Every ${minutes / 1440 === 1 ? "day" : `${minutes / 1440} days`}`
        : minutes % 60 === 0 ? `Every ${minutes / 60 === 1 ? "hour" : `${minutes / 60} hours`}` : `Every ${minutes} minutes`;
      const hours = schedule.from || schedule.to ? `, ${clock(schedule.from ?? "00:00")} to ${!schedule.to || schedule.to === "24:00" ? "midnight" : clock(schedule.to)}` : "";
      const days = !schedule.days ? "" : schedule.days.length === 5 && [1, 2, 3, 4, 5].every((day) => schedule.days!.includes(day)) ? " on weekdays"
        : ` on ${list([...schedule.days].sort((a, b) => ((a + 6) % 7) - ((b + 6) % 7)).map((day) => WEEKDAY_NAMES[day]!))}`;
      return `${every}${hours}${days}`;
    }
    case "daily": return `Every day at ${clock(schedule.time)}`;
    case "weekdays": return `Every weekday at ${clock(schedule.time)}`;
    case "weekly": {
      const days = [...schedule.days].sort((a, b) => ((a + 6) % 7) - ((b + 6) % 7));
      if (days.length === 7) return `Every day at ${clock(schedule.time)}`;
      return `Every ${list(days.map((day) => WEEKDAY_NAMES[day]!))} at ${clock(schedule.time)}`;
    }
    // The 31st runs on every month's last day (a shorter month fires on its last), so it reads that way.
    case "monthly": return `Monthly on the ${schedule.day === 31 ? "last day" : ordinal(schedule.day)} at ${clock(schedule.time)}`;
    case "yearly": return `Every year on ${MONTH_NAMES[schedule.month - 1]} ${schedule.day} at ${clock(schedule.time)}`;
    case "cron": return describeCron(schedule.expression);
  }
}

/** Common cron shapes in words; anything else stays as its expression. */
export function describeCron(expression: string): string {
  const [minute, hour, day, month, weekday] = expression.trim().split(/\s+/);
  try { parseCron(expression); } catch { return `Cron ${expression}`; }
  const at = /^\d+$/.test(minute!) && /^\d+$/.test(hour!) ? clock(`${hour}:${minute!.padStart(2, "0")}`) : null;
  if (minute === "*" && hour === "*" && day === "*" && month === "*" && weekday === "*") return "Every minute";
  const step = /^\*\/(\d+)$/.exec(minute!);
  if (step && hour === "*" && day === "*" && month === "*" && weekday === "*") return `Every ${step[1]} minutes`;
  if (/^\d+$/.test(minute!) && hour === "*" && day === "*" && month === "*" && weekday === "*") return `Every hour at :${minute!.padStart(2, "0")}`;
  if (at && day === "*" && month === "*") {
    if (weekday === "*") return `Every day at ${at}`;
    if (weekday === "1-5") return `Every weekday at ${at}`;
    const days = parseCron(expression).weekdays;
    return `Every ${list([...days].map((value) => WEEKDAY_NAMES[value]!))} at ${at}`;
  }
  if (at && /^\d+$/.test(day!) && month === "*" && weekday === "*") return `Monthly on the ${ordinal(Number(day))} at ${at}`;
  return `Cron ${expression}`;
}

/** "today 9:00 AM", "tomorrow 9:00 AM", "Mon 9:00 AM" or "Oct 12, 9:00 AM", in a zone. */
export function formatInstant(epoch: number, timeZone: string, now = Date.now()): string {
  const time = new Intl.DateTimeFormat("en-US", { timeZone, hour: "numeric", minute: "2-digit" }).format(epoch);
  const day = (value: number) => { const wall = wallClock(value, timeZone); return Date.UTC(wall.year, wall.month - 1, wall.day); };
  const offset = Math.round((day(epoch) - day(now)) / DAY);
  if (offset === 0) return `today ${time}`;
  if (offset === 1) return `tomorrow ${time}`;
  if (offset === -1) return `yesterday ${time}`;
  if (offset > 1 && offset < 7) return `${new Intl.DateTimeFormat("en-US", { timeZone, weekday: "short" }).format(epoch)} ${time}`;
  // Another calendar year says its year, so yearly dates never read as the same day.
  const year = wallClock(epoch, timeZone).year !== wallClock(now, timeZone).year;
  return `${new Intl.DateTimeFormat("en-US", { timeZone, month: "short", day: "numeric", ...(year ? { year: "numeric" } : {}) }).format(epoch)}, ${time}`;
}

/** Checks a schedule from a tool or an editor, or throws a readable error. */
export function checkedSchedule(value: unknown, now: number): Schedule {
  if (!value || typeof value !== "object") throw new Error("Choose when it runs.");
  const input = value as Record<string, unknown>;
  const time = () => {
    if (typeof input.time !== "string") throw new Error("Choose a time like 09:00.");
    const { hour, minute } = parseTime(input.time);
    return `${String(hour).padStart(2, "0")}:${String(minute).padStart(2, "0")}`;
  };
  const integer = (key: string, min: number, max: number) => {
    const number = input[key];
    if (typeof number !== "number" || !Number.isInteger(number) || number < min || number > max) throw new Error(`${key} must be a whole number from ${min} to ${max}.`);
    return number;
  };
  switch (input.kind) {
    case "once": {
      const at = typeof input.at === "number" ? input.at : typeof input.at === "string" ? Date.parse(input.at) : Number.NaN;
      if (!Number.isFinite(at)) throw new Error("Choose the date and time it runs.");
      if (at < now - MINUTE) throw new Error("That time has passed. Choose a time in the future.");
      if (at > now + 3 * 366 * DAY) throw new Error("Choose a time within three years.");
      return { kind: "once", at: Math.round(at) };
    }
    case "interval": {
      const everyMinutes = integer("everyMinutes", 5, 7 * 1440);
      const startAt = typeof input.startAt === "number" && Number.isFinite(input.startAt) ? Math.round(input.startAt) : now + everyMinutes * MINUTE;
      const hour = (key: "from" | "to") => {
        const value = input[key];
        if (value === undefined || value === null || value === "") return undefined;
        if (typeof value !== "string" || !/^\d{1,2}:\d{2}$/.test(value)) throw new Error("Choose active hours like 09:00 and 17:00.");
        if (key === "to" && value === "24:00") return "24:00";
        const { hour, minute } = parseTime(value);
        return `${String(hour).padStart(2, "0")}:${String(minute).padStart(2, "0")}`;
      };
      const from = hour("from"), to = hour("to");
      if (from && to && from >= to) throw new Error("Active hours end after they start.");
      let days: number[] | undefined;
      if (input.days !== undefined && input.days !== null) {
        if (!Array.isArray(input.days) || !input.days.length || !input.days.every((day) => Number.isInteger(day) && day >= 0 && day <= 6)) throw new Error("Choose at least one day of the week.");
        days = [...new Set(input.days as number[])].sort();
      }
      return { kind: "interval", everyMinutes, startAt, ...(from ? { from } : {}), ...(to ? { to } : {}), ...(days && days.length < 7 ? { days } : {}) };
    }
    case "daily": return { kind: "daily", time: time() };
    case "weekdays": return { kind: "weekdays", time: time() };
    case "weekly": {
      if (!Array.isArray(input.days) || !input.days.length || !input.days.every((day) => Number.isInteger(day) && day >= 0 && day <= 6)) throw new Error("Choose at least one day of the week.");
      return { kind: "weekly", time: time(), days: [...new Set(input.days as number[])].sort() };
    }
    case "monthly": return { kind: "monthly", time: time(), day: integer("day", 1, 31) };
    case "yearly": return { kind: "yearly", time: time(), month: integer("month", 1, 12), day: integer("day", 1, 31) };
    case "cron": {
      if (typeof input.expression !== "string" || input.expression.length > 120) throw new Error("Write a cron schedule with five fields.");
      const fields = parseCron(input.expression);
      if (fields.minutes.length > 12 && fields.hours.length > 1) throw new Error("This cron schedule runs more often than every five minutes. Choose a slower one.");
      return { kind: "cron", expression: input.expression.trim().replace(/\s+/g, " ") };
    }
    default: throw new Error("Choose how often it runs: once, every few minutes, daily, weekdays, weekly, monthly, yearly or cron.");
  }
}
