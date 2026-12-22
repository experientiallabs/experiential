/**
 * The shared schedule arithmetic as crons use it: five-field cron expressions in a time zone,
 * across daylight saving changes. (The desktop's automations keep their own tests of the other
 * schedule kinds, desktop/src/main/crew/automations/schedule.test.ts.)
 */

import { describe, expect, it } from "vitest";
import { formatInstant, nextOccurrence, occurrences, wallClock } from "./schedule.js";

const NY = "America/New_York";
const BERLIN = "Europe/Berlin";
const at = (iso: string) => Date.parse(iso);
const cron = (expression: string) => ({ kind: "cron" as const, expression });
const local = (epoch: number, zone: string) => {
  const wall = wallClock(epoch, zone);
  return `${wall.year}-${String(wall.month).padStart(2, "0")}-${String(wall.day).padStart(2, "0")} ${String(wall.hour).padStart(2, "0")}:${String(wall.minute).padStart(2, "0")}`;
};

describe("cron occurrences across clock changes", () => {
  it("runs a time the spring-forward change skips once, moved forward by the gap", () => {
    // New York skips 02:00-02:59 on 2026-03-08.
    const runs = occurrences(cron("30 2 * * *"), NY, at("2026-03-07T00:00:00Z"), at("2026-03-10T00:00:00Z"));
    expect(runs.map((run) => local(run, NY))).toEqual(["2026-03-07 02:30", "2026-03-08 03:30", "2026-03-09 02:30"]);
  });

  it("runs a time the fall-back change repeats once, at its first instance", () => {
    // New York repeats 01:00-01:59 on 2026-11-01 (first in EDT, UTC-4).
    const runs = occurrences(cron("30 1 * * *"), NY, at("2026-10-31T12:00:00Z"), at("2026-11-02T12:00:00Z"));
    expect(runs).toEqual([at("2026-11-01T05:30:00Z"), at("2026-11-02T06:30:00Z")]);
  });

  it("never runs twice at one instant when two skipped times land on it", () => {
    const runs = occurrences(cron("*/30 * * * *"), NY, at("2026-03-08T05:00:00Z"), at("2026-03-08T09:00:00Z"));
    expect(new Set(runs).size).toBe(runs.length);
    expect(runs.map((run) => local(run, NY))).toEqual(["2026-03-08 00:30", "2026-03-08 01:00", "2026-03-08 01:30", "2026-03-08 03:00", "2026-03-08 03:30", "2026-03-08 04:00", "2026-03-08 04:30", "2026-03-08 05:00"]);
  });

  it("keeps a weekday 9:00 at 9:00 local through a change, in each zone", () => {
    const ny = occurrences(cron("0 9 * * 1-5"), NY, at("2026-03-06T00:00:00Z"), at("2026-03-11T00:00:00Z"));
    expect(ny.map((run) => local(run, NY))).toEqual(["2026-03-06 09:00", "2026-03-09 09:00", "2026-03-10 09:00"]);
    // Berlin changes on 2026-03-29.
    const berlin = occurrences(cron("0 9 * * *"), BERLIN, at("2026-03-28T00:00:00Z"), at("2026-03-31T00:00:00Z"));
    expect(berlin).toEqual([at("2026-03-28T08:00:00Z"), at("2026-03-29T07:00:00Z"), at("2026-03-30T07:00:00Z")]);
  });

  it("follows standard cron when both day fields are set: either matches", () => {
    // The 13th, or any Friday.
    const runs = occurrences(cron("0 12 13 * 5"), "UTC", at("2026-02-01T00:00:00Z"), at("2026-02-28T23:59:00Z"));
    expect(runs.map((run) => new Date(run).getUTCDate())).toEqual([6, 13, 20, 27]);
  });

  it("finds the next run of a rare schedule", () => {
    expect(nextOccurrence(cron("0 0 29 2 *"), "UTC", at("2026-03-01T00:00:00Z"))).toBe(at("2028-02-29T00:00:00Z"));
  });

  it("says the year of a date in another calendar year (yearly previews)", () => {
    const now = at("2026-12-22T10:00:00Z");
    expect(formatInstant(at("2027-01-15T11:00:00Z"), "UTC", now)).toBe("Jan 15, 2027, 11:00 AM");
    expect(formatInstant(at("2026-12-30T11:00:00Z"), "UTC", now)).toBe("Dec 30, 11:00 AM");
  });

  it("keeps an interval to its active hours and days (GP-58)", async () => {
    const { checkedSchedule, describeSchedule } = await import("./schedule.js");
    const monday = at("2026-12-21T00:00:00Z");
    const schedule = checkedSchedule({ kind: "interval", everyMinutes: 30, startAt: at("2026-12-21T09:00:00Z"), from: "09:00", to: "12:00", days: [1, 2, 3, 4, 5] }, monday);
    const week = occurrences(schedule, "UTC", monday, monday + 7 * 86_400_000, 1000);
    expect(week).toHaveLength(30);
    expect(week.slice(0, 6).map((time) => new Date(time).toISOString().slice(11, 16))).toEqual(["09:00", "09:30", "10:00", "10:30", "11:00", "11:30"]);
    expect(week.every((time) => ![0, 6].includes(new Date(time).getUTCDay()))).toBe(true);
    expect(describeSchedule(schedule, "UTC")).toBe("Every 30 minutes, 9 AM to 12 PM on weekdays");
  });

  it("names the 31st of a month as its last day (GP-58)", async () => {
    const { describeSchedule } = await import("./schedule.js");
    expect(describeSchedule({ kind: "monthly", time: "09:00", day: 31 }, "UTC")).toBe("Monthly on the last day at 9 AM");
    expect(nextOccurrence({ kind: "monthly", time: "09:00", day: 31 }, "UTC", at("2027-02-01T00:00:00Z"))).toBe(at("2027-02-28T09:00:00Z"));
  });
});
