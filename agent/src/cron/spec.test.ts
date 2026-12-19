import { describe, expect, it } from "vitest";
import { checkedTimeZone, parseClock, parseCronSpec } from "./spec.js";

describe("parseCronSpec", () => {
  it("takes five cron fields as written", () => {
    expect(parseCronSpec("0 9 * * 1-5")).toEqual({ expression: "0 9 * * 1-5", description: "Every weekday at 9 AM" });
    expect(parseCronSpec("  15   */2 *  * mon,wed ").expression).toBe("15 */2 * * mon,wed");
  });

  it("expands the shortcuts", () => {
    expect(parseCronSpec("@hourly").expression).toBe("0 * * * *");
    expect(parseCronSpec("@daily").expression).toBe("0 0 * * *");
    expect(parseCronSpec("@midnight").expression).toBe("0 0 * * *");
    expect(parseCronSpec("@weekly").expression).toBe("0 0 * * 0");
    expect(parseCronSpec("@monthly").expression).toBe("0 0 1 * *");
    expect(parseCronSpec("@yearly").expression).toBe("0 0 1 1 *");
    expect(parseCronSpec("@ANNUALLY").expression).toBe("0 0 1 1 *");
  });

  it("reads the plain phrases that mean one thing", () => {
    expect(parseCronSpec("every weekday at 9").expression).toBe("0 9 * * 1-5");
    expect(parseCronSpec("weekdays at 9:30am").expression).toBe("30 9 * * 1-5");
    expect(parseCronSpec("every day at 18:45").expression).toBe("45 18 * * *");
    expect(parseCronSpec("daily at noon").expression).toBe("0 12 * * *");
    expect(parseCronSpec("every monday at 5pm").expression).toBe("0 17 * * 1");
    expect(parseCronSpec("every weekend at 10").expression).toBe("0 10 * * 0,6");
    expect(parseCronSpec("every hour").expression).toBe("0 * * * *");
    expect(parseCronSpec("every 15 minutes").expression).toBe("*/15 * * * *");
    expect(parseCronSpec("every 6 hours").expression).toBe("0 */6 * * *");
  });

  it("refuses what is ambiguous, invalid, impossible or too frequent", () => {
    expect(() => parseCronSpec("every 7 minutes")).toThrow(/Could not read/);
    expect(() => parseCronSpec("tomorrow morning")).toThrow(/five cron fields/);
    expect(() => parseCronSpec("every blursday at 9")).toThrow(/Could not read/);
    expect(() => parseCronSpec("@reboot")).toThrow(/not supported/);
    expect(() => parseCronSpec("@often")).toThrow(/Unknown shortcut/);
    expect(() => parseCronSpec("61 * * * *")).toThrow(/minute/);
    expect(() => parseCronSpec("0 0 31 2 *")).toThrow(/never runs/);
    expect(() => parseCronSpec("* * * * *")).toThrow(/more often than every five minutes/);
    expect(() => parseCronSpec("")).toThrow(/Give a schedule/);
  });
});

describe("parseClock", () => {
  it("reads 12- and 24-hour times", () => {
    expect(parseClock("9")).toEqual({ hour: 9, minute: 0 });
    expect(parseClock("12am")).toEqual({ hour: 0, minute: 0 });
    expect(parseClock("12:15 pm")).toEqual({ hour: 12, minute: 15 });
    expect(parseClock("11 p.m.")).toEqual({ hour: 23, minute: 0 });
    expect(parseClock("midnight")).toEqual({ hour: 0, minute: 0 });
    expect(parseClock("13pm")).toBeUndefined();
    expect(parseClock("24")).toBeUndefined();
    expect(parseClock("9:60")).toBeUndefined();
  });
});

describe("checkedTimeZone", () => {
  it("accepts IANA zones and refuses others", () => {
    expect(checkedTimeZone("Europe/Berlin")).toBe("Europe/Berlin");
    expect(() => checkedTimeZone("Mars/Olympus")).toThrow(/Unknown time zone/);
  });
});
