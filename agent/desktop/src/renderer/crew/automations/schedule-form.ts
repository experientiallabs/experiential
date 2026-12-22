/** The Schedule editor's form, to and from a `Schedule`. Pure. */
import type { Schedule } from "../../../main/crew/automations/types.js";
import { t } from "../locales/use-locale.js";
import { checkedSchedule, nextOccurrence, wallClock, zonedEpoch } from "../../../main/crew/automations/schedule.js";

export type Repeat = "once" | "interval" | "daily" | "weekdays" | "weekly" | "monthly" | "yearly" | "cron";
/** The Repeat choices in menu order; `repeatLabel` names one in the window's language. */
export const REPEATS: readonly Repeat[] = ["once", "interval", "daily", "weekdays", "weekly", "monthly", "yearly", "cron"];
export const repeatLabel = (repeat: Repeat): string => t(`automations.repeat.${repeat}`);

export interface ScheduleForm {
  repeat: Repeat;
  /** "HH:MM", in the form's zone. */
  time: string;
  /** "YYYY-MM-DD": the date of a one-off run, the first of an interval, and the day a yearly run takes. */
  date: string;
  everyMinutes: number;
  /** 0 = Sunday. */
  days: number[];
  /** 1..31; a shorter month runs on its last day. */
  monthDay: number;
  cron: string;
  /** GP-58: an interval runs only until this time each day ("HH:MM", from `time`); "" all day. */
  until: string;
  /** GP-58: the days an interval runs on (0 = Sunday); all seven, every day. */
  intervalDays: number[];
}
const EVERY_DAY = [0, 1, 2, 3, 4, 5, 6];

const pad = (value: number) => String(value).padStart(2, "0");
export function dateText(epoch: number, timeZone: string): string { const wall = wallClock(epoch, timeZone); return `${wall.year}-${pad(wall.month)}-${pad(wall.day)}`; }
export function timeText(epoch: number, timeZone: string): string { const wall = wallClock(epoch, timeZone); return `${pad(wall.hour)}:${pad(wall.minute)}`; }

/** The form for a schedule; with none, a run at `at` (default: the next whole hour). */
export function formFor(schedule: Schedule | undefined, timeZone: string, now: number, at?: number): ScheduleForm {
  const when = at ?? Math.ceil((now + 1) / 3_600_000) * 3_600_000;
  const base: ScheduleForm = { repeat: "once", time: timeText(when, timeZone), date: dateText(when, timeZone), everyMinutes: 60, days: [wallClock(when, timeZone).weekday], monthDay: wallClock(when, timeZone).day, cron: "0 9 * * 1-5", until: "", intervalDays: [...EVERY_DAY] };
  if (!schedule) return base;
  switch (schedule.kind) {
    case "once": return { ...base, date: dateText(schedule.at, timeZone), time: timeText(schedule.at, timeZone) };
    case "interval": return { ...base, repeat: "interval", everyMinutes: schedule.everyMinutes, date: dateText(schedule.startAt, timeZone), time: schedule.from ?? timeText(schedule.startAt, timeZone),
      until: schedule.to ?? "", intervalDays: schedule.days ? [...schedule.days] : [...EVERY_DAY] };
    case "daily": case "weekdays": return { ...base, repeat: schedule.kind, time: schedule.time };
    case "weekly": return { ...base, repeat: "weekly", time: schedule.time, days: [...schedule.days] };
    case "monthly": return { ...base, repeat: "monthly", time: schedule.time, monthDay: schedule.day };
    case "yearly": return { ...base, repeat: "yearly", time: schedule.time, date: `${base.date.slice(0, 4)}-${pad(schedule.month)}-${pad(schedule.day)}` };
    case "cron": return { ...base, repeat: "cron", cron: schedule.expression };
  }
}

function dateParts(date: string): [number, number, number] {
  const match = /^(\d{4})-(\d{2})-(\d{2})$/.exec(date);
  if (!match) throw new Error(t("automations.repeat.chooseDate"));
  return [Number(match[1]), Number(match[2]), Number(match[3])];
}
function clock(time: string): [number, number] {
  const match = /^(\d{1,2}):(\d{2})$/.exec(time);
  if (!match) throw new Error(t("automations.repeat.chooseTime"));
  return [Number(match[1]), Number(match[2])];
}

/** The schedule a form describes, checked as the host checks it; throws a readable message. */
export function scheduleOf(form: ScheduleForm, timeZone: string, now: number): Schedule {
  const at = () => { const [year, month, day] = dateParts(form.date); const [hour, minute] = clock(form.time); return zonedEpoch(year, month, day, hour, minute, timeZone); };
  switch (form.repeat) {
    case "once": return checkedSchedule({ kind: "once", at: at() }, now);
    case "interval": return checkedSchedule({ kind: "interval", everyMinutes: form.everyMinutes, startAt: at(),
      ...(form.until ? { from: form.time, to: form.until } : {}), ...(form.intervalDays.length < 7 ? { days: form.intervalDays } : {}) }, now);
    case "daily": case "weekdays": return checkedSchedule({ kind: form.repeat, time: form.time }, now);
    case "weekly": return checkedSchedule({ kind: "weekly", time: form.time, days: form.days }, now);
    case "monthly": return checkedSchedule({ kind: "monthly", time: form.time, day: form.monthDay }, now);
    case "yearly": { const [, month, day] = dateParts(form.date); return checkedSchedule({ kind: "yearly", time: form.time, month, day }, now); }
    case "cron": return checkedSchedule({ kind: "cron", expression: form.cron }, now);
  }
}

/** The next `count` times it runs. */
export function preview(schedule: Schedule, timeZone: string, now: number, count = 3): number[] {
  const result: number[] = [];
  let after = now;
  while (result.length < count) {
    const next = nextOccurrence(schedule, timeZone, after);
    if (next === null) break;
    result.push(next);
    after = next;
  }
  return result;
}

/** Every IANA zone the runtime knows, with `current` first if it is missing. */
export function timeZones(current: string): string[] {
  let zones: string[] = [];
  try { zones = Intl.supportedValuesOf("timeZone"); } catch { zones = []; }
  return zones.includes(current) ? zones : [current, ...zones];
}
