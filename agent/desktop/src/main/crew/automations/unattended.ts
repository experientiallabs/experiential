import type { RunEvent } from "../../../shared.js";

/**
 * The one implementation of the limits on runs nobody watches: an automation's, a wait's, a
 * check-back's, a goal turn's and a run the team board starts on its own. Callers keep a tally
 * (the engine counts events as they stream; the board re-reads a run's events) and ask
 * `unattendedStop` why the run should stop now. Pure, so it is tested without runs.
 */
export const UNATTENDED_LIMITS = { maxMinutes: 240, maxRequests: 400, maxDenials: 5, lostMinutes: 15 } as const;
/** A watched run with no new event for this long is treated as lost and stopped. */
export const LOST_TURN_MS = UNATTENDED_LIMITS.lostMinutes * 60_000;

/** What a watched run has done so far. */
export interface UnattendedTally { requests: number; denials: number; credits: number; lastEventAt: number }

/** Why the run stops: a limit, or `lost` when it stopped making progress. */
export interface UnattendedStop { detail: string; lost: boolean }

export const emptyTally = (startedAt: number): UnattendedTally => ({ requests: 0, denials: 0, credits: 0, lastEventAt: startedAt });

/** Whether a tool result is the person (or the engine's own gate) declining the request. */
export const isDenial = (event: RunEvent): boolean => event.type === "tool_end" && event.isError && /declined/i.test(event.output);

/** Adds one event to the tally. */
export function countEvent(tally: UnattendedTally, event: RunEvent): void {
  tally.lastEventAt = Math.max(tally.lastEventAt, event.ts);
  if (event.type === "turn") { tally.requests += 1; tally.credits += (event.costUsd ?? 0) * 100; }
  if (isDenial(event)) tally.denials += 1;
}

/** The count limits (declined tools, an optional credit budget, model requests), checked as events arrive. */
export function countStop(tally: UnattendedTally, maxCredits?: number): UnattendedStop | null {
  if (tally.denials >= UNATTENDED_LIMITS.maxDenials) return { detail: `Stopped after ${tally.denials} tool requests were declined.`, lost: false };
  if (maxCredits !== undefined && tally.credits >= maxCredits) return { detail: `Stopped at its budget of ${Math.round(maxCredits)} credits.`, lost: false };
  if (tally.requests >= UNATTENDED_LIMITS.maxRequests) return { detail: `Stopped after ${tally.requests} model requests, the limit for a run nobody watches.`, lost: false };
  return null;
}

/** The time limits: the run's minutes (at most 4 hours) and progress within the lost window. */
export function timeStop(tally: UnattendedTally, startedAt: number, now: number, maxMinutes: number = UNATTENDED_LIMITS.maxMinutes): UnattendedStop | null {
  const minutes = Math.min(maxMinutes, UNATTENDED_LIMITS.maxMinutes);
  if (now - startedAt >= minutes * 60_000) return { detail: outOfTime(minutes), lost: false };
  return lostStop(tally, now);
}

/** The run's time is up after `minutes` (its own limit, never past 4 hours). */
export function outOfTime(minutes: number): string {
  const span = minutes % 60 === 0 ? `${minutes / 60} hour${minutes === 60 ? "" : "s"}` : `${minutes} minutes`;
  return `Stopped after ${span}, the limit for a run nobody watches.`;
}

/** The run made no progress (no new event) within the lost window. */
export function lostStop(tally: UnattendedTally, now: number): UnattendedStop | null {
  return now - tally.lastEventAt >= LOST_TURN_MS ? { detail: `No progress for ${UNATTENDED_LIMITS.lostMinutes} minutes; stopped.`, lost: true } : null;
}

/** Every limit at once over a run's whole event list (for callers that re-read events, like the board). */
export function unattendedStop(events: readonly RunEvent[], startedAt: number, now: number, maxMinutes?: number): UnattendedStop | null {
  const tally = emptyTally(startedAt);
  for (const event of events) countEvent(tally, event);
  return countStop(tally) ?? timeStop(tally, startedAt, now, maxMinutes);
}
