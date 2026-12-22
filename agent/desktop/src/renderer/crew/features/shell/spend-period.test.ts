import { describe, expect, it } from "vitest";
import type { RunRecord } from "../../../../main/crew-features/shell/index.js";
import { changeFromPrevious, periodRange, sharesOf, totalsOf } from "./spend-period.js";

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
});
