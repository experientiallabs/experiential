import { describe, expect, it, vi } from "vitest";
import type { RunEvent } from "../../shared.js";
import { CrewKeepWarm, SUMMARY_GIVE_UP_MS, SUMMARY_IDLE_MS, SUMMARY_MIN_TOKENS, WARM_MIN_TOKENS } from "./keep-warm.js";

const turn = (inputTokens: number) => ({ seq: 1, ts: 0, type: "turn", model: "m", inputTokens, cachedInputTokens: 0, outputTokens: 1, costUsd: 0, durationMs: 1, stopReason: "stop" }) as unknown as RunEvent;

describe("Crew keep warm", () => {
  it("refreshes an idle big conversation every fifty minutes until it has been idle four hours", async () => {
    let now = 0;
    const host = { keepsWarm: vi.fn(() => true), isWorking: vi.fn(() => false), warm: vi.fn(async () => {}), now: () => now };
    const warm = new CrewKeepWarm(host);
    warm.events("big", [turn(WARM_MIN_TOKENS + 1)]);
    warm.events("small", [turn(100)]);
    now = 49 * 60_000; await warm.check();
    expect(host.warm).not.toHaveBeenCalled();
    now = 51 * 60_000; await warm.check();
    expect(host.warm).toHaveBeenCalledTimes(1);
    expect(host.warm).toHaveBeenCalledWith("big");
    now = 101 * 60_000; await warm.check();
    expect(host.warm).toHaveBeenCalledTimes(2);
    now = 5 * 60 * 60_000; await warm.check();
    expect(host.warm).toHaveBeenCalledTimes(2);
  });

  it("skips a conversation that is working or whose bot does not keep warm", async () => {
    let now = 0;
    const host = { keepsWarm: vi.fn(() => false), isWorking: vi.fn(() => false), warm: vi.fn(async () => {}), now: () => now };
    const warm = new CrewKeepWarm(host);
    warm.events("a", [turn(WARM_MIN_TOKENS * 2)]);
    now = 60 * 60_000; await warm.check();
    host.keepsWarm.mockReturnValue(true); host.isWorking.mockReturnValue(true);
    await warm.check();
    expect(host.warm).not.toHaveBeenCalled();
  });
});

describe("warm summary (RJ-014)", () => {
  it("compacts a long chat once after three idle minutes, through the chat's compaction, and stops keeping it warm", async () => {
    let now = 0;
    const host = { keepsWarm: vi.fn(() => true), isWorking: vi.fn(() => false), warm: vi.fn(async (_id: string) => {}), summarize: vi.fn(async (_id: string) => {}),
      contextWindow: (id: string) => (id === "known" ? 100_000 : undefined), now: () => now };
    const warm = new CrewKeepWarm(host);
    warm.events("long", [turn(SUMMARY_MIN_TOKENS)]);
    warm.events("short", [turn(SUMMARY_MIN_TOKENS - 1)]);
    warm.events("known", [turn(60_000)]);
    now = SUMMARY_IDLE_MS - 1; await warm.summarize();
    expect(host.summarize).not.toHaveBeenCalled();
    now = SUMMARY_IDLE_MS; await warm.summarize();
    expect(host.summarize.mock.calls.map(([id]) => id).sort()).toEqual(["known", "long"]);
    await warm.summarize();
    expect(host.summarize).toHaveBeenCalledTimes(2);
    // Summarized chats are no longer warmed; the short one still is.
    now = 51 * 60_000; await warm.check();
    expect(host.warm.mock.calls.map(([id]) => id)).toEqual(["short"]);
  });

  it("gives up once the cache has gone cold, and skips a chat whose bot does not keep warm or is working", async () => {
    let now = 0;
    const host = { keepsWarm: vi.fn(() => false), isWorking: vi.fn(() => false), warm: vi.fn(async () => {}), summarize: vi.fn(async () => {}), now: () => now };
    const warm = new CrewKeepWarm(host);
    warm.events("a", [turn(SUMMARY_MIN_TOKENS)]);
    now = SUMMARY_IDLE_MS; await warm.summarize();
    host.keepsWarm.mockReturnValue(true); host.isWorking.mockReturnValue(true);
    await warm.summarize();
    host.isWorking.mockReturnValue(false);
    now = SUMMARY_GIVE_UP_MS + 1; await warm.summarize();
    expect(host.summarize).not.toHaveBeenCalled();
  });
});
