import { describe, expect, it } from "vitest";
import type { RunRecord } from "../../../../main/crew-features/shell/index.js";
import { changeFromPrevious, groupRuns, heatOf, periodRange, sharesOf, totalsOf } from "./spend-period.js";

const run = (id: string, startedAt: number, credits: number, extra: Partial<RunRecord> = {}): RunRecord =>
  ({ runId: id, conversationId: "c", chat: { kind: "bot", id: "nova" }, botId: "nova", startedAt, credits, turns: 1, models: ["experiential-large"], ...extra });

describe("Usage periods", () => {
  const now = new Date(2026, 5, 15, 12).getTime();
  it("windows each period in local time with the window before it", () => {
    expect(periodRange("today", now)).toEqual({ since: new Date(2026, 5, 15).getTime(), until: new Date(2026, 5, 16).getTime(),
      previous: { since: new Date(2026, 5, 14).getTime(), until: new Date(2026, 5, 15).getTime() } });
    expect(periodRange("7d", now).since).toBe(new Date(2026, 5, 9).getTime());
    expect(periodRange("7d", now).previous).toEqual({ since: new Date(2026, 5, 2).getTime(), until: new Date(2026, 5, 9).getTime() });
    expect(periodRange("lastMonth", now)).toMatchObject({ since: new Date(2026, 4, 1).getTime(), until: new Date(2026, 5, 1).getTime() });
    expect(periodRange("month", now).previous.since).toBe(new Date(2026, 4, 1).getTime());
    expect(periodRange("90d", now).until).toBe(new Date(2026, 5, 16).getTime());
  });
  it("totals runs and splits credits by bot and by model", () => {
    const runs = [run("a", now, 3, { byBot: { nova: 2, orin: 1 }, byModel: { "experiential-large": 2, "experiential-small": 1 } }), run("b", now, 4)];
    expect(totalsOf(runs)).toEqual({ credits: 7, runs: 2, turns: 2 });
    expect(sharesOf(runs, "bot")).toEqual([{ id: "nova", credits: 6 }, { id: "orin", credits: 1 }]);
    expect(sharesOf(runs, "model")).toEqual([{ id: "experiential-large", credits: 6 }, { id: "experiential-small", credits: 1 }]);
    expect(changeFromPrevious(12, 10)).toBe(20);
    expect(changeFromPrevious(5, 0)).toBeNull();
  });
  it("groups runs by bot, model or day and finds the busiest hour", () => {
    const monday = new Date(2026, 5, 15, 9).getTime();
    const runs = [run("a", monday, 2), run("b", monday + 3_600_000, 5, { botId: "orin", models: ["experiential-small"] }), run("c", monday + 86_400_000, 1)];
    expect(groupRuns(runs, "bot").map((group) => [group.key, group.credits])).toEqual([["orin", 5], ["nova", 3]]);
    expect(groupRuns(runs, "model")[0]).toMatchObject({ key: "experiential-small", credits: 5 });
    expect(groupRuns(runs, "day").map((group) => group.runs.length)).toEqual([1, 2]);
    expect(groupRuns(runs, "none")[0]!.runs).toHaveLength(3);
    const heat = heatOf(runs);
    expect(heat.busiest).toEqual({ day: 0, hour: 10, credits: 5 });
    expect(heat.cells[1]![9]).toBe(1);
  });
});
