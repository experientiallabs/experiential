import { describe, expect, it, vi } from "vitest";
import type { CrewBot, Turn } from "../../shared.js";
import { CrewCheckWork, finalAnswer, verdict } from "./check-work.js";

const turn = (id: string, prompt: string, answer: string): Turn => ({ id, index: 0, events: [
  { seq: 1, ts: 0, type: "run_start", runId: id, model: "m", prompt, attachments: [], restored: false },
  { seq: 2, ts: 0, type: "tool_start", id: "t", name: "bash", args: {} },
  { seq: 3, ts: 0, type: "tool_end", id: "t", name: "bash", isError: false, output: "", durationMs: 1 },
  { seq: 4, ts: 0, type: "text", delta: answer },
] as Turn["events"] });

const bot = { id: "b", name: "Nova", model: "own", personality: "", settings: { checkWork: { enabled: true, checker: "model", model: null }, fallbackModels: ["backup"] } } as unknown as CrewBot;

function setup(verdicts: string[]) {
  const turns: Turn[] = [];
  const host = {
    bot: () => bot, chatFor: () => ({ kind: "bot" as const, id: "b" }), history: async () => turns,
    check: vi.fn(async () => verdicts.shift() ?? "PASS"), fix: vi.fn(async () => {}), failed: vi.fn(),
  };
  return { check: new CrewCheckWork(host), host, turns };
}

describe("check before done", () => {
  it("reads the final answer and the verdict", () => {
    expect(finalAnswer(turn("r", "p", "Done."))).toBe("Done.");
    expect(verdict("PASS")).toEqual({ pass: true, issues: "" });
    expect(verdict("FIX\n- missing tests")).toEqual({ pass: false, issues: "- missing tests" });
  });

  it("checks an answer on the backup model and stops when it passes", async () => {
    const { check, host, turns } = setup(["PASS"]);
    turns.push(turn("r1", "Write the plan", "Here is the plan."));
    await check.ended("c", "r1", "complete");
    expect(host.check).toHaveBeenCalledWith(bot, "backup", expect.stringContaining("PASS"), expect.stringContaining("Write the plan"));
    expect(host.fix).not.toHaveBeenCalled();
  });

  it("sends fixes up to twice, checks three times, then tells the user", async () => {
    const { check, host, turns } = setup(["FIX\n- a", "FIX\n- b", "FIX\n- c"]);
    turns.push(turn("r1", "Write the plan", "v1"));
    await check.ended("c", "r1", "complete");
    const fix1 = (host.fix.mock.calls[0] as unknown as [unknown, string])[1];
    expect(fix1).toContain("- a");
    turns.push(turn("r2", fix1, "v2"));
    await check.ended("c", "r2", "complete");
    const fix2 = (host.fix.mock.calls[1] as unknown as [unknown, string])[1];
    turns.push(turn("r3", fix2, "v3"));
    await check.ended("c", "r3", "complete");
    expect(host.check).toHaveBeenCalledTimes(3);
    expect(host.fix).toHaveBeenCalledTimes(2);
    expect(host.failed).toHaveBeenCalledWith({ kind: "bot", id: "b" }, "c", bot, "- c");
    // The third check still quotes the user's request, not the fix request.
    expect((host.check.mock.calls[2] as unknown as string[])[3]).toContain("Write the plan");
  });
});
