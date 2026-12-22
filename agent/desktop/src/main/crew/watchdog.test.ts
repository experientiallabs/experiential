import { describe, expect, it, vi } from "vitest";
import type { RunEvent } from "../../shared.js";
import { CrewWatchdog, TOOL_SILENT_MINUTES } from "./watchdog.js";

const event = (body: Record<string, unknown>) => ({ seq: 1, ts: 0, ...body }) as RunEvent;

function setup(limit = 5) {
  let now = 0;
  const waiting = new Set<string>();
  const host = { limitMinutes: () => limit, waitingForUser: (id: string) => waiting.has(id), stop: vi.fn(async () => {}), stopped: vi.fn(), now: () => now };
  return { watchdog: new CrewWatchdog(host), host, waiting, advance: (minutes: number) => { now += minutes * 60_000; } };
}

describe("Crew watchdog", () => {
  it("stops a turn that makes no progress for its limit, once", async () => {
    const { watchdog, host, advance } = setup();
    watchdog.started("a");
    advance(4);
    watchdog.events("a", [event({ type: "text", delta: "hi" })]);
    advance(4.9);
    await watchdog.check();
    expect(host.stop).not.toHaveBeenCalled();
    advance(0.2);
    await watchdog.check();
    await watchdog.check();
    expect(host.stop).toHaveBeenCalledTimes(1);
    expect(host.stopped).toHaveBeenCalledWith("a", 5);
  });

  it("lets a running tool stay silent longer, and pauses while the user is asked", async () => {
    const { watchdog, host, waiting, advance } = setup();
    watchdog.started("a");
    watchdog.events("a", [event({ type: "tool_start", id: "t", name: "bash", args: {} })]);
    advance(TOOL_SILENT_MINUTES - 1);
    await watchdog.check();
    expect(host.stop).not.toHaveBeenCalled();
    watchdog.events("a", [event({ type: "tool_end", id: "t", name: "bash", isError: false, output: "", durationMs: 1 })]);
    waiting.add("a");
    advance(60);
    await watchdog.check();
    waiting.delete("a");
    advance(4);
    await watchdog.check();
    expect(host.stop).not.toHaveBeenCalled();
    advance(2);
    await watchdog.check();
    expect(host.stop).toHaveBeenCalledWith("a", 5);
  });

  it("forgets a turn that ended", async () => {
    const { watchdog, host, advance } = setup();
    watchdog.started("a");
    watchdog.ended("a");
    advance(60);
    await watchdog.check();
    expect(host.stop).not.toHaveBeenCalled();
  });
});
