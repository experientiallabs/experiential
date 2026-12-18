import { describe, expect, it } from "vitest";
import type { RunEventBody } from "../../../../../../src/runner/protocol.js";
import type { RunEvent } from "../../../../shared.js";
import { buildTrace, teammateUsage, traceOrder } from "./trace.js";

let seq = 0;
const at = (ts: number, body: RunEventBody): RunEvent => ({ seq: ++seq, ts, ...body } as RunEvent);
const turn = (ts: number, model: string, durationMs: number, costUsd: number | null, input = 100, output = 20): RunEvent =>
  at(ts, { type: "turn", model, inputTokens: input, cachedInputTokens: 0, outputTokens: output, costUsd, durationMs, stopReason: "stop" });
const subagentOutput = [
  "## Subagent 1: orin (experiential-small, done)", "Usage: 2 model calls, 1,200 in / 300 out tokens, $0.0300; tools: web_search, read_file", "", "Found it.",
  "", "## Subagent 2: wren (experiential-large, failed)", "Usage: 1 model call, 50 in / 0 out tokens, $0.00", "Problem: timed out", "", "",
  "", "Total subagent cost: $0.0300",
].join("\n");

describe("the trace lane builder", () => {
  it("puts model responses and tools on the lead's lane with durations, tokens and credits", () => {
    const trace = buildTrace([
      at(1000, { type: "run_start", runId: "r", model: "experiential-large", prompt: "hi", attachments: [], restored: false }),
      turn(3000, "experiential-large", 1500, 0.02),
      at(3100, { type: "tool_start", id: "t1", name: "bash", args: {} }),
      at(4100, { type: "tool_end", id: "t1", name: "bash", isError: true, output: "no", durationMs: 1000 }),
      turn(6000, "experiential-large", 1800, null),
      at(6100, { type: "run_end", status: "complete", turns: 2, costUsd: 0.02, durationMs: 5100 }),
    ]);
    expect(trace.start).toBe(1000);
    expect(trace.end).toBe(6100);
    expect(trace.lanes).toHaveLength(1);
    const [first, tool, second] = traceOrder(trace);
    expect(first).toMatchObject({ kind: "model", start: 1500, end: 3000, inputTokens: 100, outputTokens: 20, credits: 2 });
    expect(tool).toMatchObject({ kind: "tool", label: "bash", start: 3100, end: 4100, error: true });
    expect(second).toMatchObject({ kind: "model", start: 4200, end: 6000 });
    expect(second!.credits).toBeUndefined();
    expect(trace.credits).toBe(2);
    expect(trace.inputTokens + trace.outputTokens).toBe(240);
  });

  it("gives each teammate a lane with its usage, and the lead a hand-off", () => {
    const trace = buildTrace([
      at(0, { type: "run_start", runId: "r", model: "m", prompt: "", attachments: [], restored: false }),
      at(100, { type: "tool_start", id: "s1", name: "subagent", args: { tasks: [{ task: "Research", agent: "orin" }, { task: "Write", agent: "wren" }] } }),
      at(900, { type: "tool_end", id: "s1", name: "subagent", isError: false, output: subagentOutput, durationMs: 800 }),
      at(1000, { type: "run_end", status: "complete", turns: 0, costUsd: 0.03, durationMs: 1000 }),
    ]);
    expect(trace.lanes.map((lane) => lane.agent)).toEqual([null, "orin", "wren"]);
    expect(trace.lanes[0]!.steps[0]).toMatchObject({ kind: "handoff", detail: "orin, wren", start: 100, end: 900 });
    expect(trace.lanes[1]!.steps[0]).toMatchObject({ kind: "teammate", label: "experiential-small", detail: "Research", inputTokens: 1200, outputTokens: 300, credits: 3, tools: ["web_search", "read_file"] });
    expect(trace.lanes[2]!.steps[0]).toMatchObject({ kind: "teammate", error: true, inputTokens: 50 });
    expect(trace.credits).toBe(3);
  });

  it("stacks overlapping steps on separate rows and closes open steps at now", () => {
    const trace = buildTrace([
      at(0, { type: "run_start", runId: "r", model: "m", prompt: "", attachments: [], restored: false }),
      at(10, { type: "tool_start", id: "a", name: "read", args: {} }),
      at(20, { type: "tool_start", id: "b", name: "grep", args: {} }),
      at(30, { type: "tool_end", id: "a", name: "read", isError: false, output: "", durationMs: 20 }),
    ], 500);
    const lead = trace.lanes[0]!;
    expect(lead.rows).toBe(2);
    expect(lead.steps.find((step) => step.label === "grep")).toMatchObject({ row: 1, end: 500, open: true });
  });

  it("reads the usage line of each subagent section", () => {
    expect(teammateUsage(subagentOutput)).toEqual([
      { calls: 2, inputTokens: 1200, outputTokens: 300, costUsd: 0.03, tools: ["web_search", "read_file"] },
      { calls: 1, inputTokens: 50, outputTokens: 0, costUsd: 0, tools: [] },
    ]);
    expect(teammateUsage("no sections")).toEqual([]);
  });
});
