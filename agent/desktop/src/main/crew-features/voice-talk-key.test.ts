import { describe, expect, it, vi } from "vitest";
import type { HelperState, Modifier } from "../crew/native/index.js";
import { TALK_KEYS, TalkKeyListener } from "./voice-talk-key.js";

vi.mock("electron", () => ({}));

function fakeHelper(status: HelperState["status"]) {
  const listeners = new Set<(flags: Modifier[]) => void>();
  return {
    status: { status, restarts: 0, problem: null },
    onFlags: (listener: (flags: Modifier[]) => void) => { listeners.add(listener); return () => listeners.delete(listener); },
    start: vi.fn(async () => {}),
    press: (flags: Modifier[]) => { for (const listener of listeners) listener(flags); },
    get listeners() { return listeners.size; },
  };
}

describe("the talk key from any app", () => {
  it("reports down after a held Control+Shift and up on release, and stops listening when switched off", () => {
    vi.useFakeTimers();
    const helper = fakeHelper("stopped");
    const changes: string[] = [];
    const talk = new TalkKeyListener((state) => changes.push(state), () => helper);
    expect(talk.available()).toBe(true);
    talk.apply(true);
    expect(helper.start).toHaveBeenCalled();
    helper.press([...TALK_KEYS]);
    vi.advanceTimersByTime(299);
    expect(changes).toEqual([]);
    vi.advanceTimersByTime(1);
    helper.press([]);
    expect(changes).toEqual(["down", "up"]);
    // Point and ask's Control+Option never talks.
    helper.press(["control", "option"]);
    vi.advanceTimersByTime(1000);
    expect(changes).toEqual(["down", "up"]);
    talk.apply(false);
    expect(helper.listeners).toBe(0);
    vi.useRealTimers();
  });

  it("never listens where the native helper is missing", () => {
    const helper = fakeHelper("unavailable");
    const talk = new TalkKeyListener(() => {}, () => helper);
    expect(talk.available()).toBe(false);
    talk.apply(true);
    expect(talk.listening).toBe(false);
    expect(helper.listeners).toBe(0);
  });
});
