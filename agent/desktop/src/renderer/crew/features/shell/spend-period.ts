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

/** How the Usage page's run list groups its rows. */
export const runGroupings = ["none", "bot", "model", "day"] as const;
export type RunGrouping = typeof runGroupings[number];
export interface RunGroup { key: string; runs: RunRecord[]; credits: number }
/** Runs in groups by bot, first model or local day, each group's runs newest first, the biggest group first (days newest first). */
export function groupRuns(runs: readonly RunRecord[], by: RunGrouping): RunGroup[] {
  if (by === "none") return [{ key: "", runs: [...runs], credits: totalsOf(runs).credits }];
  const keyOf = (run: RunRecord) => by === "bot" ? run.botId : by === "model" ? run.models[0] ?? "" : new Date(new Date(run.startedAt).setHours(0, 0, 0, 0)).toISOString();
  const groups = new Map<string, RunRecord[]>();
  for (const run of runs) groups.set(keyOf(run), [...groups.get(keyOf(run)) ?? [], run]);
  const list = [...groups].map(([key, members]) => ({ key, runs: members, credits: totalsOf(members).credits }));
  return by === "day" ? list.sort((a, b) => b.key.localeCompare(a.key)) : list.sort((a, b) => b.credits - a.credits);
}

/** Credits by local weekday (0 Monday) and hour: the Usage page's heatmap. */
export function heatOf(runs: readonly RunRecord[]): { cells: number[][]; max: number; busiest: { day: number; hour: number; credits: number } | null } {
  const cells = Array.from({ length: 7 }, () => Array.from({ length: 24 }, () => 0));
  for (const run of runs) {
    const at = new Date(run.startedAt);
    cells[(at.getDay() + 6) % 7]![at.getHours()]! += run.credits;
  }
  let busiest: { day: number; hour: number; credits: number } | null = null;
  cells.forEach((row, day) => row.forEach((credits, hour) => { if (credits > 0 && (!busiest || credits > busiest.credits)) busiest = { day, hour, credits: Math.round(credits * 100) / 100 }; }));
  return { cells, max: Math.max(0, ...cells.flat()), busiest };
}
