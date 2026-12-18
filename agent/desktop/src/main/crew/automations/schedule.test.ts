import { describe, expect, it } from "vitest";
import { checkedSchedule, describeCron, describeSchedule, nextOccurrence, occurrences, parseCron, wallClock, zonedEpoch } from "./schedule.js";

const NY = "America/New_York";
const at = (iso: string) => Date.parse(iso);

describe("schedule", () => {
  it("converts wall clock times in a zone, across a clock change", () => {
    expect(zonedEpoch(2026, 12, 17, 9, 0, NY)).toBe(at("2026-12-17T14:00:00Z"));
    expect(zonedEpoch(2026, 7, 1, 9, 0, NY)).toBe(at("2026-07-01T13:00:00Z"));
    // 02:30 does not exist on 2026-03-08 in New York: it moves forward by the gap.
    expect(wallClock(zonedEpoch(2026, 3, 8, 2, 30, NY), NY).hour).toBe(3);
  });

  it("lists daily, weekday, weekly, monthly and yearly occurrences", () => {
    const from = at("2026-12-14T00:00:00Z"); // Monday
    const week = from + 7 * 86_400_000;
    expect(occurrences({ kind: "daily", time: "09:00" }, "UTC", from, week)).toHaveLength(7);
    expect(occurrences({ kind: "weekdays", time: "09:00" }, "UTC", from, week)).toHaveLength(5);
    expect(occurrences({ kind: "weekly", time: "09:00", days: [1, 3] }, "UTC", from, week).map((value) => new Date(value).getUTCDay())).toEqual([1, 3]);
    expect(nextOccurrence({ kind: "monthly", time: "08:00", day: 31 }, "UTC", at("2027-02-01T00:00:00Z"))).toBe(at("2027-02-28T08:00:00Z"));
    expect(nextOccurrence({ kind: "yearly", time: "08:00", month: 1, day: 1 }, "UTC", from)).toBe(at("2027-01-01T08:00:00Z"));
  });

  it("runs once and at intervals", () => {
    const now = at("2026-12-17T10:00:00Z");
    expect(nextOccurrence({ kind: "once", at: now + 120_000 }, "UTC", now)).toBe(now + 120_000);
    expect(nextOccurrence({ kind: "once", at: now - 1 }, "UTC", now)).toBeNull();
    expect(occurrences({ kind: "interval", everyMinutes: 30, startAt: now }, "UTC", now, now + 3_600_000)).toEqual([now + 1_800_000, now + 3_600_000]);
  });

  it("parses and describes cron", () => {
    expect(parseCron("*/15 9-17 * * 1-5").minutes).toEqual([0, 15, 30, 45]);
    expect(() => parseCron("61 * * * *")).toThrow(/minute/);
    expect(() => parseCron("* * *")).toThrow(/five fields/);
    expect(describeCron("0 9 * * 1-5")).toBe("Every weekday at 9 AM");
    expect(describeCron("30 18 * * 0,6")).toBe("Every Sunday and Saturday at 6:30 PM");
    expect(nextOccurrence({ kind: "cron", expression: "0 9 * * 1-5" }, "UTC", at("2026-12-19T10:00:00Z"))).toBe(at("2026-12-21T09:00:00Z"));
  });

  it("describes schedules and checks drafts", () => {
    expect(describeSchedule({ kind: "weekly", time: "09:00", days: [0, 1] }, "UTC")).toBe("Every Monday and Sunday at 9 AM");
    expect(describeSchedule({ kind: "interval", everyMinutes: 120, startAt: 0 }, "UTC")).toBe("Every 2 hours");
    const now = Date.now();
    expect(checkedSchedule({ kind: "daily", time: "9:05" }, now)).toEqual({ kind: "daily", time: "09:05" });
    expect(() => checkedSchedule({ kind: "once", at: now - 3_600_000 }, now)).toThrow(/passed/);
    expect(() => checkedSchedule({ kind: "cron", expression: "* * * * *" }, now)).toThrow(/five minutes/);
  });
});
