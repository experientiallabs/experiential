/**
 * The schedule arithmetic of the fake cloud agents API (fake-cloud-agents.ts): a five-field cron
 * evaluated in an IANA zone's wall clock, and the interval and cron `nextAt` the contract shows
 * (docs/cloud-agents-api.md "Schedules"). A local time the zone skips is not a slot; a repeated
 * local time fires once (the earlier instant).
 */

export interface CronSpec {
  minutes: Set<number>;
  hours: Set<number>;
  days: Set<number>;
  months: Set<number>;
  weekdays: Set<number>;
  /** Whether day of month / day of week were restricted (not `*`): both restricted means either matches. */
  daysRestricted: boolean;
  weekdaysRestricted: boolean;
}

const FIELDS: [number, number][] = [[0, 59], [0, 23], [1, 31], [1, 12], [0, 7]];

function parseField(text: string, [min, max]: [number, number]): Set<number> | null {
  const out = new Set<number>();
  for (const item of text.split(",")) {
    const match = /^(\*|(\d+)(?:-(\d+))?)(?:\/(\d+))?$/.exec(item);
    if (!match) return null;
    let low = min;
    let high = max;
    if (match[1] !== "*") {
      low = Number(match[2]);
      high = match[3] === undefined ? (match[4] === undefined ? low : max) : Number(match[3]);
    }
    const step = match[4] === undefined ? 1 : Number(match[4]);
    if (low < min || high > max || low > high || step < 1) return null;
    for (let value = low; value <= high; value += step) out.add(value);
  }
  return out;
}

/** The parsed expression, or null when it is not a valid five-field cron. */
export function parseCron(expression: string): CronSpec | null {
  const parts = expression.trim().split(/\s+/);
  if (parts.length !== 5) return null;
  const sets = parts.map((part, index) => parseField(part, FIELDS[index] as [number, number]));
  if (sets.some((set) => set === null)) return null;
  const [minutes, hours, days, months, weekdays] = sets as Set<number>[];
  if (weekdays!.has(7)) weekdays!.add(0);
  return {
    minutes: minutes!, hours: hours!, days: days!, months: months!, weekdays: weekdays!,
    daysRestricted: !parts[2]!.startsWith("*"), weekdaysRestricted: !parts[4]!.startsWith("*"),
  };
}

const formatters = new Map<string, Intl.DateTimeFormat>();

/** Whether `timezone` is an IANA zone this runtime knows. */
export function validTimezone(timezone: string): boolean {
  try { zoneFormatter(timezone); return true; } catch { return false; }
}

function zoneFormatter(timezone: string): Intl.DateTimeFormat {
  let formatter = formatters.get(timezone);
  if (!formatter) {
    formatter = new Intl.DateTimeFormat("en-US", {
      timeZone: timezone, hourCycle: "h23", year: "numeric", month: "numeric", day: "numeric", hour: "numeric", minute: "numeric",
    });
    formatters.set(timezone, formatter);
  }
  return formatter;
}

/** The zone's wall clock at `utcMs`, as a UTC-epoch number of the same calendar fields (minute precision). */
function wallClock(utcMs: number, timezone: string): number {
  const parts = Object.fromEntries(zoneFormatter(timezone).formatToParts(new Date(utcMs)).map((part) => [part.type, part.value]));
  return Date.UTC(Number(parts.year), Number(parts.month) - 1, Number(parts.day), Number(parts.hour) % 24, Number(parts.minute));
}

const DAY_MS = 86_400_000;
const HOUR_MS = 3_600_000;

/** The instant(s) a local wall time names in the zone: none in a skipped hour, the earlier of a repeated one. */
function instantOf(wallMs: number, timezone: string): number | null {
  const candidates = [wallMs - 12 * HOUR_MS, wallMs + 12 * HOUR_MS]
    .map((probe) => wallMs - (wallClock(probe, timezone) - Math.floor(probe / 60_000) * 60_000))
    .filter((instant) => wallClock(instant, timezone) === wallMs);
  return candidates.length === 0 ? null : Math.min(...candidates);
}

function dayMatches(spec: CronSpec, dayMs: number): boolean {
  const date = new Date(dayMs);
  if (!spec.months.has(date.getUTCMonth() + 1)) return false;
  const dom = spec.days.has(date.getUTCDate());
  const dow = spec.weekdays.has(date.getUTCDay());
  if (spec.daysRestricted && spec.weekdaysRestricted) return dom || dow;
  return dom && dow;
}

/** The first slot strictly after `afterMs` within 366 days, or null. */
export function nextCronSlot(expression: string, timezone: string, afterMs: number): number | null {
  const spec = parseCron(expression);
  if (spec === null) return null;
  const hours = [...spec.hours].sort((a, b) => a - b);
  const minutes = [...spec.minutes].sort((a, b) => a - b);
  const today = wallClock(afterMs, timezone);
  const firstDay = today - (today % DAY_MS);
  for (let day = firstDay - DAY_MS; day <= firstDay + 366 * DAY_MS; day += DAY_MS) {
    if (!dayMatches(spec, day)) continue;
    for (const hour of hours) {
      for (const minute of minutes) {
        const instant = instantOf(day + hour * HOUR_MS + minute * 60_000, timezone);
        if (instant !== null && instant > afterMs) return instant;
      }
    }
  }
  return null;
}

/** An interval's next slot: the first `anchor + n * interval` (n >= 1) after `nowMs`. */
export function nextIntervalSlot(anchorMs: number, intervalSeconds: number, nowMs: number): number {
  const step = intervalSeconds * 1000;
  const elapsed = Math.max(0, nowMs - anchorMs);
  return anchorMs + (Math.floor(elapsed / step) + 1) * step;
}
