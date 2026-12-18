import { describe, expect, it } from "vitest";
import type { CrewThreadFolder, CrewThreadMeta } from "../../../shared.js";
import { folderIconName, folderMarks, groupThreads, isSnoozed, nextWake, snoozeFor } from "./folders.js";

const folders: CrewThreadFolder[] = [{ id: "f1", name: "Work", icon: "briefcase" }, { id: "f2", name: "Home", icon: "home" }];
const bot = (threadMeta: Record<string, CrewThreadMeta>) => ({ folders, threadMeta });
const entry = (id: string, main = false) => ({ id, main });
const idle = { working: false, waiting: 0, queued: false, awaitingApproval: false, unread: false };

describe("folders", () => {
  it("keeps the main thread and unfiled or unknown-folder threads loose, the rest in folder order", () => {
    const grouped = groupThreads(bot({ main: { folder: "f1" }, a: { folder: "f2" }, b: { folder: "gone" }, c: { folder: "f1" } }), [entry("main", true), entry("a"), entry("b"), entry("c"), entry("d")]);
    expect(grouped.loose.map((item) => item.id)).toEqual(["main", "b", "d"]);
    expect(grouped.folders.map((group) => [group.folder.id, group.threads.map((item) => item.id)])).toEqual([["f1", ["c"]], ["f2", ["a"]]]);
  });
  it("shows what a collapsed folder holds", () => {
    expect(folderMarks([idle, { ...idle, waiting: 1 }, { ...idle, working: true }])).toEqual({ waiting: true, working: true, unread: false });
    expect(folderMarks([{ ...idle, unread: true }])).toEqual({ waiting: false, working: false, unread: true });
  });
  it("draws a known icon by name and anything else as the plain folder", () => {
    expect(folderIconName("rocket")).toBe("rocket");
    expect(folderIconName("💼")).toBe("folder");
    expect(folderIconName(undefined)).toBe("folder");
  });
});

describe("snooze", () => {
  const now = new Date(2026, 11, 18, 14, 30).getTime();
  it("hides until its time, or until the thread changes after it started", () => {
    expect(isSnoozed(undefined, 0, now)).toBe(false);
    expect(isSnoozed({ until: now + 1 }, 0, now)).toBe(true);
    expect(isSnoozed({ until: now }, 0, now)).toBe(false);
    expect(isSnoozed({ untilActivity: true, since: now - 10 }, now - 20, now)).toBe(true);
    expect(isSnoozed({ untilActivity: true, since: now - 10 }, now - 5, now)).toBe(false);
  });
  it("wakes at the soonest timed snooze still ahead", () => {
    expect(nextWake([{ snooze: { until: now + 500 } }, { snooze: { until: now + 100 } }, { snooze: { until: now - 1 } }, { snooze: { untilActivity: true, since: 0 } }, undefined], now)).toBe(now + 100);
    expect(nextWake([{}], now)).toBeNull();
  });
  it("picks 6 PM today (tomorrow once past) and 9 AM tomorrow", () => {
    expect(snoozeFor("evening", now)).toEqual({ until: new Date(2026, 11, 18, 18).getTime() });
    expect(snoozeFor("evening", new Date(2026, 11, 18, 19).getTime())).toEqual({ until: new Date(2026, 11, 19, 18).getTime() });
    expect(snoozeFor("morning", now)).toEqual({ until: new Date(2026, 11, 19, 9).getTime() });
    expect(snoozeFor("activity", now)).toEqual({ untilActivity: true, since: now });
  });
});

describe("folder drag (N-152)", () => {
  it("moves a dropped folder before or after its target", async () => {
    const { folderMoveBy } = await import("./thread-drag.js");
    const order = ["a", "b", "c", "d"];
    expect(folderMoveBy(order, "a", "c", "before")).toBe(1);
    expect(folderMoveBy(order, "a", "c", "after")).toBe(2);
    expect(folderMoveBy(order, "d", "b", "before")).toBe(-2);
    expect(folderMoveBy(order, "d", "b", "after")).toBe(-1);
    expect(folderMoveBy(order, "b", "a", "after")).toBe(0);
    expect(folderMoveBy(order, "b", "b", "before")).toBe(0);
  });
});
