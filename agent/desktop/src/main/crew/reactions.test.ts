import { describe, expect, it, vi } from "vitest";
import type { CrewFeatureContext, CrewRunPlan } from "../crew-features/types.js";
import { reactionsOf, reactTool } from "./reactions.js";

function setup() {
  const files = new Map<string, unknown>();
  const emit = vi.fn();
  const ctx = { readJson: async (file: string, fallback: unknown) => files.get(file) ?? fallback, writeJson: async (file: string, value: unknown) => { files.set(file, structuredClone(value)); },
    emit, history: async () => [{ id: "run-1" }, { id: "run-2" }] } as unknown as CrewFeatureContext;
  const plan = { conversationId: "conv", speaker: { id: "nova" } } as CrewRunPlan;
  const tool = reactTool(plan, ctx);
  const run = (args: Record<string, unknown>) => Promise.resolve(tool.run(args, { plan, signal: new AbortController().signal }));
  return { ctx, run, emit, files };
}

describe("react", () => {
  it("marks the message being answered, takes the mark away, and keeps only known marks", async () => {
    const { ctx, run, emit, files } = setup();
    await run({ mark: "agree" });
    expect(await reactionsOf(ctx, "conv")).toEqual({ "run-2": { nova: "agree" } });
    expect(emit).toHaveBeenCalledWith("reactions", { conversationId: "conv" });
    await run({ mark: "agree", on: false });
    expect(await reactionsOf(ctx, "conv")).toEqual({});
    await expect(run({ mark: "heart" })).rejects.toThrow(/Choose one of/);
    files.set("reactions.json", { conv: { "run-2": { nova: "party" } } });
    expect(await reactionsOf(ctx, "conv")).toEqual({ "run-2": {} });
  });
});
