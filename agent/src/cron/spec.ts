/**
 * What a cron's schedule can be written as, turned into one five-field cron expression.
 *
 * - Five fields: `minute hour day-of-month month day-of-week`, with `*`, lists, ranges, steps and
 *   month and day names (`0 9 * * mon-fri`). When both day fields are restricted, either matching
 *   is enough (standard cron).
 * - Shortcuts: `@hourly`, `@daily` (`@midnight`), `@weekly`, `@monthly`, `@yearly` (`@annually`).
 * - A few plain phrases, only where they mean one thing: `every weekday at 9`, `every day at 9:30am`,
 *   `every monday at 17:00`, `every weekend at 10`, `every hour`, `every 15 minutes`,
 *   `every 2 hours`. Anything else is refused with the five-field form to use instead.
 *
 * Times are wall-clock times in the cron's time zone (the user's local zone unless `--tz` names
 * another), and the arithmetic is the shared schedule module's (src/schedule/schedule.ts).
 */

import { checkedSchedule, describeCron, isTimeZone, nextOccurrence, parseCron } from "../schedule/schedule.js";

const SHORTCUTS: Record<string, string> = {
  "@hourly": "0 * * * *",
  "@daily": "0 0 * * *",
  "@midnight": "0 0 * * *",
  "@weekly": "0 0 * * 0",
  "@monthly": "0 0 1 * *",
  "@yearly": "0 0 1 1 *",
  "@annually": "0 0 1 1 *"
};

const DAYS: Record<string, number> = { sunday: 0, monday: 1, tuesday: 2, wednesday: 3, thursday: 4, friday: 5, saturday: 6 };
const SHORT_DAYS: Record<string, number> = { sun: 0, mon: 1, tue: 2, tues: 2, wed: 3, thu: 4, thur: 4, thurs: 4, fri: 5, sat: 6 };

/** The user's local time zone, as the operating system reports it. */
export function localTimeZone(): string {
  return Intl.DateTimeFormat().resolvedOptions().timeZone || "UTC";
}

/** A time of day in words or digits: `9`, `9am`, `9:30`, `9:30 pm`, `17:05`, `noon`, `midnight`. */
export function parseClock(text: string): { hour: number; minute: number } | undefined {
  const value = text.trim().toLowerCase();
  if (value === "noon") return { hour: 12, minute: 0 };
  if (value === "midnight") return { hour: 0, minute: 0 };
  const match = /^(\d{1,2})(?::(\d{2}))?\s*(am|pm|a\.m\.|p\.m\.)?$/.exec(value);
  if (match === null) return undefined;
  let hour = Number(match[1]);
  const minute = match[2] === undefined ? 0 : Number(match[2]);
  const meridiem = match[3]?.replaceAll(".", "");
  if (minute > 59) return undefined;
  if (meridiem !== undefined) {
    if (hour < 1 || hour > 12) return undefined;
    hour = (hour % 12) + (meridiem === "pm" ? 12 : 0);
  } else if (hour > 23) return undefined;
  return { hour, minute };
}

/** The weekday(s) a phrase names: `weekday`, `weekend`, `monday`, `mondays`, `mon`. */
function parseDays(text: string): string | undefined {
  const value = text.trim().toLowerCase().replace(/s$/, "");
  if (value === "day") return "*";
  if (value === "weekday") return "1-5";
  if (value === "weekend" || value === "weekend day") return "0,6";
  const day = DAYS[value] ?? SHORT_DAYS[value];
  return day === undefined ? undefined : String(day);
}

/** A plain phrase as a cron expression, or undefined when it is not one this understands. */
function phraseToCron(text: string): string | undefined {
  const value = text.trim().toLowerCase().replace(/\s+/g, " ");
  if (value === "every hour" || value === "hourly") return "0 * * * *";
  if (value === "every day" || value === "daily") return "0 0 * * *";
  const minutes = /^every (\d+) ?(?:minutes|mins|min|m)$/.exec(value);
  if (minutes !== null) {
    const step = Number(minutes[1]);
    // Only steps that divide the hour repeat evenly; `*/7` would run at :56 and then :00.
    if (step < 1 || step > 30 || 60 % step !== 0) return undefined;
    return `*/${step} * * * *`;
  }
  const hours = /^every (\d+) ?(?:hours|hrs|hr|h)$/.exec(value);
  if (hours !== null) {
    const step = Number(hours[1]);
    if (step < 1 || step > 12 || 24 % step !== 0) return undefined;
    return step === 1 ? "0 * * * *" : `0 */${step} * * *`;
  }
  // `every weekday at 9`, `every day at 9:30am`, `daily at noon`, `weekdays at 9`, `every monday at 17:00`.
  const dayAt = /^(?:every |each |on )?(day|weekday|weekend|weekend day|[a-z]+?)s? (?:at|@) (.+)$/.exec(value) ?? /^(daily) (?:at|@) (.+)$/.exec(value);
  if (dayAt !== null) {
    const days = dayAt[1] === "daily" ? "*" : parseDays(dayAt[1]!);
    const clock = parseClock(dayAt[2]!);
    if (days === undefined || clock === undefined) return undefined;
    return `${clock.minute} ${clock.hour} * * ${days}`;
  }
  return undefined;
}

/** The result of reading a schedule the user wrote. */
export interface CronSpec {
  /** The five-field expression it runs on. */
  expression: string;
  /** The schedule in words: "Every weekday at 9 AM". */
  description: string;
}

/**
 * Turn what the user wrote into a cron expression, or throw an error saying what to write instead.
 * Schedules that run more than every five minutes for over an hour are refused, as the shared
 * schedule check refuses them for Crew automations: each run spends credits.
 */
export function parseCronSpec(text: string): CronSpec {
  const value = text.trim();
  if (value === "") throw new Error("Give a schedule: five cron fields (\"0 9 * * 1-5\"), a shortcut (@daily) or a phrase (\"every weekday at 9\").");
  if (value.toLowerCase() === "@reboot") throw new Error("@reboot is not supported: crons run on a clock. Use @hourly, @daily, @weekly, @monthly or @yearly, or five fields.");
  let expression = SHORTCUTS[value.toLowerCase()];
  if (expression === undefined && value.startsWith("@")) throw new Error(`Unknown shortcut ${value}. Use @hourly, @daily, @weekly, @monthly or @yearly.`);
  if (expression === undefined) {
    const fields = value.split(/\s+/);
    if (fields.length === 5 && /^[\d*]/.test(fields[0]!) && /^[\d*]/.test(fields[1]!)) expression = fields.join(" ");
    else expression = phraseToCron(value);
  }
  if (expression === undefined) {
    throw new Error(`Could not read "${value}" as a schedule. Write five cron fields (minute hour day month weekday), such as "0 9 * * 1-5" for every weekday at 9:00, or a shortcut such as @daily.`);
  }
  parseCron(expression);
  checkedSchedule({ kind: "cron", expression }, Date.now());
  // A valid expression that can never fire (`0 0 31 2 *`) is refused rather than kept forever.
  if (nextOccurrence({ kind: "cron", expression }, "UTC", Date.now()) === null) throw new Error(`"${expression}" never runs (no such date). Check the day and month fields.`);
  return { expression, description: describeCron(expression) };
}

/** Check a time zone name, or throw. */
export function checkedTimeZone(value: string): string {
  if (!isTimeZone(value)) throw new Error(`Unknown time zone "${value}". Use an IANA name such as America/New_York or Europe/Berlin.`);
  return value;
}
