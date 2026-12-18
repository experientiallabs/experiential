import { expect, it } from "vitest";
import type { Schedule } from "../../../main/crew/automations/types.js";
import { zonedEpoch } from "../../../main/crew/automations/schedule.js";
import { formFor, preview, scheduleOf } from "./schedule-form.js";

const zone = "Europe/Berlin";
const now = zonedEpoch(2026, 12, 17, 9, 20, zone);

it("round-trips every repeat kind through the form", () => {
  for (const schedule of [
    { kind: "daily", time: "09:30" }, { kind: "weekdays", time: "18:00" }, { kind: "weekly", time: "07:05", days: [1, 3] },
    { kind: "monthly", time: "08:00", day: 31 }, { kind: "yearly", time: "08:00", month: 2, day: 29 }, { kind: "cron", expression: "0 9 * * 1-5" },
    { kind: "interval", everyMinutes: 90, startAt: zonedEpoch(2026, 12, 17, 10, 0, zone) }, { kind: "once", at: zonedEpoch(2026, 12, 24, 18, 0, zone) },
  ] as Schedule[]) expect(scheduleOf(formFor(schedule, zone, now), zone, now)).toEqual(schedule);
});

it("defaults a new form to the next whole hour, or to a time picked on the calendar", () => {
  const form = formFor(undefined, zone, now);
  expect(form).toMatchObject({ repeat: "once", date: "2026-12-17", time: "10:00" });
  expect(formFor(undefined, zone, now, zonedEpoch(2026, 12, 20, 15, 15, zone))).toMatchObject({ date: "2026-12-20", time: "15:15", days: [0] });
});

it("refuses what the host refuses, with its message", () => {
  const form = formFor(undefined, zone, now);
  expect(() => scheduleOf({ ...form, date: "2026-12-01" }, zone, now)).toThrow(/passed/);
  expect(() => scheduleOf({ ...form, repeat: "weekly", days: [] }, zone, now)).toThrow(/at least one day/);
  expect(() => scheduleOf({ ...form, repeat: "cron", cron: "61 * * * *" }, zone, now)).toThrow(/minute/);
  expect(() => scheduleOf({ ...form, repeat: "cron", cron: "* * * * *" }, zone, now)).toThrow(/more often/);
});

it("previews the next three times", () => {
  expect(preview({ kind: "weekdays", time: "09:00" }, zone, now)).toEqual([18, 21, 22].map((day) => zonedEpoch(2026, 12, day, 9, 0, zone)));
  expect(preview({ kind: "once", at: now + 60_000 }, zone, now)).toEqual([now + 60_000]);
});
