import { describe, expect, it } from "vitest";
import { enterIntent, queuesFollowUp, type KeyLike } from "./steering.js";

const key = (name: string, extra: Partial<KeyLike> = {}): KeyLike => ({ key: name, metaKey: false, ctrlKey: false, altKey: false, shiftKey: false, ...extra });

describe("steering keys", () => {
  it("Enter steers a running turn, queues while one starts, and sends otherwise", () => {
    expect(enterIntent(true, true)).toBe("steer");
    expect(enterIntent(true, false)).toBe("queue");
    expect(enterIntent(false, false)).toBe("send");
  });
  it("Tab, Alt+Enter and Cmd/Ctrl+Enter queue a follow-up while the conversation works", () => {
    for (const event of [key("Tab"), key("Enter", { altKey: true }), key("Enter", { metaKey: true }), key("Enter", { ctrlKey: true })]) {
      expect(queuesFollowUp(event, true)).toBe(true);
      expect(queuesFollowUp(event, false)).toBe(false);
    }
  });
  it("plain Enter, Shift+Enter and Shift+Tab never queue", () => {
    expect(queuesFollowUp(key("Enter"), true)).toBe(false);
    expect(queuesFollowUp(key("Enter", { shiftKey: true }), true)).toBe(false);
    expect(queuesFollowUp(key("Tab", { shiftKey: true }), true)).toBe(false);
    expect(queuesFollowUp(key("a"), true)).toBe(false);
  });
  it("when Cmd/Ctrl+Enter is the send key it steers, and Tab or Alt+Enter queue", () => {
    expect(queuesFollowUp(key("Enter", { metaKey: true }), true, true)).toBe(false);
    expect(queuesFollowUp(key("Enter", { altKey: true }), true, true)).toBe(true);
    expect(queuesFollowUp(key("Tab"), true, true)).toBe(true);
  });
});
