import type { RunRecord } from "../../../../main/crew-features/shell/index.js";

/** The Usage page's periods, in the order the picker lists them. */
export const spendPeriods = ["today", "7d", "month", "lastMonth", "30d", "90d"] as const;
export type SpendPeriod = typeof spendPeriods[number];

export interface PeriodRange { since: number; until: number; previous: { since: number; until: number } }

const DAY = 86_400_000;
const midnight = (at: number, days = 0) => { const date = new Date(at); return new Date(date.getFullYear(), date.getMonth(), date.getDate() + days).getTime(); };
const monthStart = (at: number, months = 0) => { const date = new Date(at); return new Date(date.getFullYear(), date.getMonth() + months, 1).getTime(); };

/**
 * A period's window in local time, `[since, until)`, and the window just before it of the same
 * length (a calendar month's previous window is the calendar month before it).
 */
export function periodRange(period: SpendPeriod, now: number): PeriodRange {
  const tomorrow = midnight(now, 1);
  switch (period) {
    case "today": return { since: midnight(now), until: tomorrow, previous: { since: midnight(now, -1), until: midnight(now) } };
    case "month": return { since: monthStart(now), until: monthStart(now, 1), previous: { since: monthStart(now, -1), until: monthStart(now) } };
    case "lastMonth": return { since: monthStart(now, -1), until: monthStart(now), previous: { since: monthStart(now, -2), until: monthStart(now, -1) } };
    case "7d": case "30d": case "90d": {
      const days = period === "7d" ? 7 : period === "30d" ? 30 : 90;
      const since = midnight(now, 1 - days);
      return { since, until: tomorrow, previous: { since: since - days * DAY, until: since } };
    }
  }
}

export interface PeriodTotals { credits: number; runs: number; turns: number }
export const totalsOf = (runs: readonly RunRecord[]): PeriodTotals => {
  const totals = runs.reduce((sum, run) => ({ credits: sum.credits + run.credits, runs: sum.runs + 1, turns: sum.turns + run.turns }), { credits: 0, runs: 0, turns: 0 });
  return { ...totals, credits: Math.round(totals.credits * 1e4) / 1e4 };
};

export interface ShareRow { id: string; credits: number }
/** Credits by bot (each bot's own share of every run) or by model, largest first; empty keys are dropped. */
export function sharesOf(runs: readonly RunRecord[], by: "bot" | "model"): ShareRow[] {
  const totals = new Map<string, number>();
  for (const run of runs) {
    const parts = by === "bot" ? run.byBot ?? { [run.botId]: run.credits } : run.byModel ?? (run.models[0] ? { [run.models[0]]: run.credits } : {});
    for (const [id, credits] of Object.entries(parts)) if (credits > 0) totals.set(id, (totals.get(id) ?? 0) + credits);
  }
  return [...totals].map(([id, credits]) => ({ id, credits: Math.round(credits * 1e4) / 1e4 })).sort((a, b) => b.credits - a.credits);
}

/** How this period compares with the one before it, in whole percent; null when the previous one spent nothing. */
export function changeFromPrevious(current: number, previous: number): number | null {
  if (previous <= 0) return null;
  return Math.round(((current - previous) / previous) * 100);
}
