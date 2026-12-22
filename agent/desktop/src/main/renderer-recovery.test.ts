import { describe, expect, it } from "vitest";
import { rendererRecovery } from "./renderer-recovery.js";

describe("renderer recovery", () => {
  it("reloads after a crash, and gives up after three in a minute", () => {
    let time = 0;
    const done: string[] = [];
    const recover = rendererRecovery({ reload: () => done.push("reload"), log: () => done.push("log"), giveUp: () => done.push("give up"), now: () => time });
    recover("crashed");
    // A minute later the count starts again: three reloads, then the fourth death in that minute gives up.
    time = 70_000; recover("crashed"); recover("crashed"); recover("crashed");
    expect(done.filter((entry) => entry === "reload")).toHaveLength(4);
    recover("killed");
    expect(done.at(-1)).toBe("give up");
    recover("crashed");
    expect(done.filter((entry) => entry === "log")).toHaveLength(5);
  });
});
