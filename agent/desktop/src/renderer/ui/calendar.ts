// Pure date and time arithmetic for the shared date and time fields (ui/DateTime.tsx).
// Days are "YYYY-MM-DD" strings and times "HH:MM" (24 hours), the values of the native inputs they replace;
// the arithmetic runs in UTC so a daylight-saving change never skips or repeats a day.

const pad = (value: number) => String(value).padStart(2, "0");
const DAY = 86_400_000;

function utc(day: string): Date { const [year, month, date] = day.split("-").map(Number); return new Date(Date.UTC(year!, month! - 1, date!)); }
function iso(date: Date): string { return `${date.getUTCFullYear()}-${pad(date.getUTCMonth() + 1)}-${pad(date.getUTCDate())}`; }

/** `value` when it is a real calendar day ("2026-02-30" is not), else null. */
export function validDay(value: string): string | null {
  if (!/^\d{4}-\d{2}-\d{2}$/.test(value)) return null;
  return iso(utc(value)) === value ? value : null;
}

/** Today on this computer's calendar. */
export function today(now = new Date()): string { return `${now.getFullYear()}-${pad(now.getMonth() + 1)}-${pad(now.getDate())}`; }

export function addDays(day: string, days: number): string { return iso(new Date(utc(day).getTime() + days * DAY)); }

/** The same day `months` later, or the month's last day when it is shorter (31 January + 1 month is 28 or 29 February). */
export function addMonths(day: string, months: number): string {
  const date = utc(day);
  const first = new Date(Date.UTC(date.getUTCFullYear(), date.getUTCMonth() + months, 1));
  const last = new Date(Date.UTC(first.getUTCFullYear(), first.getUTCMonth() + 1, 0)).getUTCDate();
  return iso(new Date(Date.UTC(first.getUTCFullYear(), first.getUTCMonth(), Math.min(date.getUTCDate(), last))));
}

/** 0 for Sunday ... 6 for Saturday. */
export function weekday(day: string): number { return utc(day).getUTCDay(); }
export function sameMonth(a: string, b: string): boolean { return a.slice(0, 7) === b.slice(0, 7); }

/** The first day of `day`'s week, when weeks start on `firstDay` (0 Sunday, 1 Monday, ...). */
export function startOfWeek(day: string, firstDay: number): string { return addDays(day, -((weekday(day) - firstDay + 7) % 7)); }

/** The 42 days (six weeks) a month view shows for the month of `day`, so the grid never changes height. */
export function monthGrid(day: string, firstDay: number): string[] {
  const start = startOfWeek(`${day.slice(0, 7)}-01`, firstDay);
  return Array.from({ length: 42 }, (_, index) => addDays(start, index));
}

/** The weekday a week starts on in `lang` (0 Sunday, 1 Monday), from Intl where the runtime knows it. */
export function firstDayOfWeek(lang: string | undefined): number {
  try {
    const locale = new Intl.Locale(lang ?? Intl.DateTimeFormat().resolvedOptions().locale) as Intl.Locale & { getWeekInfo?(): { firstDay: number }; weekInfo?: { firstDay: number } };
    const first = (locale.getWeekInfo?.() ?? locale.weekInfo)?.firstDay;
    if (first) return first % 7;
    return /^en(-US)?$|-(US|CA|JP|BR|IL|PH|MX|KR|TW|IN)$/i.test(locale.toString()) ? 0 : 1;
  } catch { return 1; }
}

/**
 * A typed time as "HH:MM", or null: "9", "930", "9:30", "09.30", "21h30", "9:30 pm", "9pm". Hours past 23 or
 * minutes past 59 are not a time.
 */
export function parseTime(text: string): string | null {
  const match = /^(\d{1,2})(?:[:.h]?(\d{2}))?\s*([ap])?\.?\s*m?\.?$/i.exec(text.trim());
  if (!match) return null;
  let hours = Number(match[1]);
  const minutes = Number(match[2] ?? 0);
  const half = match[3]?.toLowerCase();
  if (half) { if (hours < 1 || hours > 12) return null; hours = (hours % 12) + (half === "p" ? 12 : 0); }
  if (hours > 23 || minutes > 59) return null;
  return `${pad(hours)}:${pad(minutes)}`;
}

/** Every `step` minutes of a day, "00:00" first. */
export function timeSteps(step: number): string[] {
  return Array.from({ length: Math.ceil(1440 / step) }, (_, index) => `${pad(Math.floor((index * step) / 60))}:${pad((index * step) % 60)}`);
}

/** A day (and optionally a time) as a local Date, for Intl formatting. */
export function localDate(day: string, time = "00:00"): Date {
  const [year, month, date] = day.split("-").map(Number);
  const [hours, minutes] = time.split(":").map(Number);
  return new Date(year!, month! - 1, date!, hours!, minutes!);
}
