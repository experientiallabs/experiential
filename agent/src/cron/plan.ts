/**
 * When a cron should run: the newest scheduled time since it last ran, once, and the times it
 * missed in between (the computer was asleep, or no exp-code was open), which are logged and not
 * run. Pure: the schedule arithmetic is src/schedule/schedule.ts.
 */

import { nextOccurrence, occurrences, type Schedule } from "../schedule/schedule.js";
import type { CronJob, CronState } from "./store.js";

const HOUR = 3_600_000;
const DAY = 24 * HOUR;
/** Missed times listed in a log line; more are counted. */
export const MISSED_LISTED = 50;

/** What a tick should do about one cron. */
export interface CronPlan {
  /** The scheduled time to run now (the newest one due), if any. */
  due?: number;
  /** Earlier scheduled times since the last handled one, oldest first (at most {@link MISSED_LISTED}). */
  missed: number[];
  /** How many times were missed in all. */
  missedCount: number;
  /** The next scheduled time after now, for display. */
  next?: number;
}

export function cronSchedule(job: Pick<CronJob, "schedule">): Schedule {
  return { kind: "cron", expression: job.schedule };
}

/** The newest occurrence in `(after, until]`, or undefined. Looks back in growing windows. */
export function latestOccurrence(schedule: Schedule, timeZone: string, after: number, until: number): number | undefined {
  if (until <= after) return undefined;
  for (const span of [2 * HOUR, 2 * DAY, 40 * DAY, 800 * DAY]) {
    const from = Math.max(after, until - span);
    const found = occurrences(schedule, timeZone, from, until, 5000);
    if (found.length > 0) return found[found.length - 1];
    if (from === after) return undefined;
  }
  return undefined;
}

/** How many occurrences fall in `(after, until)`, and the first {@link MISSED_LISTED} of them. */
export function missedBetween(schedule: Schedule, timeZone: string, after: number, until: number): { slots: number[]; count: number } {
  // Counting stops at 10,000: a cron every five minutes missed for a month says "10000 or more".
  const found = occurrences(schedule, timeZone, after, until - 1, 10_000);
  return { slots: found.slice(0, MISSED_LISTED), count: found.length };
}

/** What to do about a cron at `now`. A paused cron does nothing and catches nothing up. */
export function planCron(job: CronJob, state: CronState, now: number): CronPlan {
  const schedule = cronSchedule(job);
  const next = nextOccurrence(schedule, job.timeZone, now) ?? undefined;
  if (job.paused) return { missed: [], missedCount: 0, ...(next === undefined ? {} : { next }) };
  const after = state.lastSlot ?? job.createdAt;
  const due = latestOccurrence(schedule, job.timeZone, after, now);
  if (due === undefined) return { missed: [], missedCount: 0, ...(next === undefined ? {} : { next }) };
  const missed = missedBetween(schedule, job.timeZone, after, due);
  return { due, missed: missed.slots, missedCount: missed.count, ...(next === undefined ? {} : { next }) };
}
