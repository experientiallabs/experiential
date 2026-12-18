import { expect, it } from "vitest";
import type { AutomationsSnapshot } from "../../../main/crew/automations/types.js";
import { zonedEpoch } from "../../../main/crew/automations/schedule.js";
import { HOUR_PX, MIN_BLOCK_PX, PROJECTION_LIMIT, addDays, layoutDay, resizedMinutes, monthGrid, project, rangeDays, rangeTitle, retime, timeAt } from "./calendar.js";
import type { Entry } from "./logic.js";

const zone = "America/New_York";
const now = zonedEpoch(2026, 12, 17, 9, 0, zone); // Thursday
const entry = (id: string, change: Partial<Entry>): Entry => ({ id, kind: "schedule", name: id, instructions: "", chat: { kind: "bot", id: "a" }, timeZone: zone, enabled: true,
  overlap: "skip", continuity: false, runOnStartup: false, timeoutMinutes: 30, durationMinutes: 30, createdAt: 0, updatedAt: 0, createdBy: "user", failures: 0, checkedAt: 0, nextAt: null, pending: 0, ...change });
const base = { automations: [], runs: [], waits: [], timeZone: zone } as unknown as AutomationsSnapshot;

it("finds the Monday-first week and titles it", () => {
  const days = rangeDays(now, "week", zone);
  expect(days).toHaveLength(7);
  expect(days[0]).toBe(zonedEpoch(2026, 12, 14, 0, 0, zone));
  expect(rangeTitle(days, zone)).toBe("Dec 14 - 20, 2026");
  expect(rangeTitle(rangeDays(zonedEpoch(2026, 12, 31, 9, 0, zone), "week", zone), zone)).toBe("Dec 28, 2026 - Jan 3, 2027");
  expect(rangeDays(now, "day", zone)).toEqual([zonedEpoch(2026, 12, 17, 0, 0, zone)]);
  // A day across the spring clock change is 23 hours long, and the next midnight is still exact.
  expect(addDays(zonedEpoch(2027, 3, 14, 0, 0, zone), 1, zone)).toBe(zonedEpoch(2027, 3, 15, 0, 0, zone));
  const grid = monthGrid(2026, 12);
  expect(grid).toHaveLength(42);
  expect(grid[0]).toEqual({ year: 2026, month: 11, day: 30, inMonth: false });
});

it("projects future occurrences from now, past runs as runs, waits, and dense schedules as one band per day", () => {
  const days = rangeDays(now, "week", zone);
  const daily = entry("daily", { schedule: { kind: "daily", time: "10:00" } });
  const dense = entry("dense", { schedule: { kind: "interval", everyMinutes: 15, startAt: now } });
  const snapshot = { ...base, runs: [{ id: "r", automationId: "daily", name: "daily", chat: { kind: "bot", id: "a" }, cause: "schedule", dueAt: now - 86_400_000, status: "done" }],
    waits: [{ id: "w", chat: { kind: "bot", id: "z" }, botId: "z", label: "deploy", condition: { kind: "time", at: now + 3_600_000 }, followUp: "", createdAt: 0, endsAt: now + 7_200_000, checks: 0 }] } as unknown as AutomationsSnapshot;
  const { items, bands } = project(snapshot, [daily, dense], days, now);
  expect(items.filter((item) => item.kind === "next").map((item) => item.at)).toEqual([17, 18, 19, 20].map((day) => zonedEpoch(2026, 12, day, 10, 0, zone)));
  expect(items.filter((item) => item.kind === "run")).toHaveLength(1);
  expect(items.filter((item) => item.kind === "wait")).toHaveLength(1);
  expect(bands.map((band) => band.day)).toEqual(days.slice(3));
  // A chat filter keeps other chats' waits out.
  expect(project(snapshot, [daily], days, now, (chat) => chat.id === "a").items.some((item) => item.kind === "wait")).toBe(false);
  // Even a dense schedule that slipped past the band rule is bounded.
  const hourly = entry("hourly", { schedule: { kind: "cron", expression: "0 * * * *" } });
  expect(project(base, [hourly], rangeDays(now, "week", zone), now).items.length).toBeLessThanOrEqual(PROJECTION_LIMIT);
});

it("lays overlapping blocks side by side and keeps others full width", () => {
  const day = zonedEpoch(2026, 12, 17, 0, 0, zone);
  const at = (hour: number, minute = 0) => ({ at: zonedEpoch(2026, 12, 17, hour, minute, zone) });
  const placed = layoutDay([at(9), at(9, 10), at(9, 20), at(12)], day);
  expect(placed.map((entry) => [entry.lane, entry.lanes])).toEqual([[0, 3], [1, 3], [2, 3], [0, 1]]);
  expect(placed[0]!.top).toBe(9 * HOUR_PX);
  const freed = layoutDay([at(9), at(9, 10), at(9, 30)], day);
  expect(freed.map((entry) => entry.lane)).toEqual([0, 1, 0]);
});

it("snaps a grid offset to a quarter hour and moves schedules by time of day", () => {
  const day = zonedEpoch(2026, 12, 17, 0, 0, zone);
  expect(timeAt(day, 10.4 * HOUR_PX, zone)).toBe(zonedEpoch(2026, 12, 17, 10, 30, zone));
  const at = zonedEpoch(2026, 12, 18, 14, 45, zone);
  expect(retime({ kind: "once", at: 0 }, at, zone)).toEqual({ kind: "once", at });
  expect(retime({ kind: "weekly", time: "09:00", days: [1] }, at, zone)).toEqual({ kind: "weekly", time: "14:45", days: [1] });
  expect(retime({ kind: "weekly", time: "09:00", days: [1] }, at, "Asia/Tokyo")).toEqual({ kind: "weekly", time: "04:45", days: [1] });
  expect(retime({ kind: "cron", expression: "* * * * *" }, at, zone)).toBeNull();
});

it("sizes blocks by how long they take and snaps a resize to a quarter hour", () => {
  const day = zonedEpoch(2026, 12, 17, 0, 0, zone);
  const at = (hour: number, minutes?: number) => ({ at: zonedEpoch(2026, 12, 17, hour, 0, zone), minutes });
  const [long, short, late] = layoutDay([at(9, 90), at(13, 5), at(23, 120)], day);
  expect(long!.height).toBe(1.5 * HOUR_PX);
  expect(short!.height).toBe(MIN_BLOCK_PX);
  expect(late!.height).toBe(HOUR_PX);
  // A 90-minute block overlaps one starting an hour later.
  expect(layoutDay([at(9, 90), at(10)], day).map((entry) => entry.lanes)).toEqual([2, 2]);
  expect(resizedMinutes(0, 1.1 * HOUR_PX)).toBe(60);
  expect(resizedMinutes(0, 2)).toBe(5);
  expect(resizedMinutes(0, 9 * HOUR_PX)).toBe(240);
});
