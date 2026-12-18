import { describe, expect, it, vi } from "vitest";
import type { RunEvent } from "../../shared.js";
import { CrewKeepWarm, WARM_MIN_TOKENS } from "./keep-warm.js";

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
