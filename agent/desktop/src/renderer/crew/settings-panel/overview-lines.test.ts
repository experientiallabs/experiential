import { describe, expect, it } from "vitest";
import type { CrewBot } from "../../../shared.js";
import { byteLength, firstLines, overSoulLimit, reachLines, relativeTime, setupSteps, tokenEstimate, wontLines } from "./overview-lines.js";

function bot(change: Partial<CrewBot> = {}, settings: Partial<CrewBot["settings"]> = {}): CrewBot {
  return { id: "b", name: "Ada", role: "", personality: "", model: "m", color: "green", avatar: { kind: "initial" }, pinned: false, hidden: false,
    unread: false, paused: false, archivedAt: null, conversationId: "c", threads: [], folders: [], threadMeta: {}, createdAt: 0, extensions: {}, ...change,
    settings: { reasoningEffort: null, fallbackModels: [], threadLimit: null, replyStyle: "default", approval: { level: "ask", allowlist: [] }, folder: { kind: "private" },
      checkWork: { enabled: false, checker: "model", model: null }, keepWarm: "default", ...settings } };
}

describe("overview lines", () => {
  it("counts UTF-8 bytes against the limit", () => {
    expect(byteLength("é")).toBe(2);
    expect(overSoulLimit("x".repeat(24_000))).toBe(false);
    expect(overSoulLimit("é".repeat(12_001))).toBe(true);
    expect(tokenEstimate(400)).toBe(100);
  });

  it("lists only undone setup steps", () => {
    expect(setupSteps(bot(), 0).map((step) => step.target)).toEqual(["identity", "instructions", "folder", "library"]);
    expect(setupSteps(bot({ role: "Writer", personality: "Kind." }, { folder: { kind: "project", path: "/p" } }), 2)).toEqual([]);
  });

  it("describes what it can reach and won't do", () => {
    expect(reachLines(bot({}, { folder: { kind: "project", path: "/p" } }), ["GitHub", "Slack"], true))
      .toEqual(["Works in /p", "Can use 2 connected apps: GitHub, Slack", "Can use your browser"]);
    expect(reachLines(bot(), [], false)).toEqual(["Works in its private folder"]);
    expect(wontLines(bot({ paused: true }), 0)).toContain("Has no connected apps.");
    expect(wontLines(bot({}, { approval: { level: "full", allowlist: [] } }), 1)).toEqual(["Can't start work on its own."]);
  });

  it("formats relative times", () => {
    const now = 10 * 24 * 3_600_000;
    expect(relativeTime(now - 10_000, now)).toBe("just now");
    expect(relativeTime(now - 5 * 60_000, now)).toBe("5 min ago");
    expect(relativeTime(now - 3 * 3_600_000, now)).toBe("3 h ago");
    expect(relativeTime(now - 30 * 3_600_000, now)).toBe("yesterday");
  });

  it("keeps the first lines", () => {
    expect(firstLines("a\nb\nc\nd")).toEqual({ text: "a\nb\nc", more: true });
    expect(firstLines(" a ")).toEqual({ text: "a", more: false });
  });
});
