import { describe, expect, it } from "vitest";
import type { RunEvent } from "../../shared.js";
import { delegations, subagentSections } from "./crew-events.js";

const at = (seq: number, body: Record<string, unknown>) => ({ seq, ts: seq, ...body }) as RunEvent;
const report = [
  "## Subagent 1: ada (gemini-4-argon, done)", "Usage: 1 model call, 50 in / 5 out tokens, $0.0010", "", "The plan is ready.",
  "", "## Subagent 2: lin (gemini-4-neon, error)", "Usage: 1 model call, 50 in / 0 out tokens, $0.0000", "Problem: The gateway refused the call.", "",
  "", "Total subagent cost: $0.0010",
].join("\n");

describe("crew delegations", () => {
  it("reads each teammate's section of the subagent report", () => {
    expect(subagentSections(report)).toEqual([
      { model: "gemini-4-argon", status: "done", body: "The plan is ready." },
      { model: "gemini-4-neon", status: "error", problem: "The gateway refused the call.", body: "" },
    ]);
  });

  it("follows a delegation from the lead's call to each teammate's answer", () => {
    const start = at(1, { type: "tool_start", id: "c1", name: "subagent", args: { tasks: [{ task: "Plan it", agent: "ada" }, { task: "Check it", agent: "lin" }] } });
    const working = delegations([start, at(2, { type: "tool_update", id: "c1", output: "## Subagent 1: ada (gemini-4-argon, running)\nUsage: 0 model calls\n\nDrafting" })]);
    expect(working.map((item) => [item.agent, item.status, item.answer])).toEqual([["ada", "working", "Drafting"], ["lin", "working", ""]]);
    const done = delegations([start, at(3, { type: "tool_end", id: "c1", name: "subagent", isError: false, output: report, durationMs: 5 })]);
    expect(done).toMatchObject([
      { callId: "c1", agent: "ada", task: "Plan it", model: "gemini-4-argon", status: "done", answer: "The plan is ready." },
      { agent: "lin", task: "Check it", status: "failed", problem: "The gateway refused the call." },
    ]);
  });

  it("shows a call refused before any teammate started as failed for every task", () => {
    const events = [
      at(1, { type: "tool_start", id: "c2", name: "subagent", args: { tasks: [{ task: "x", agent: "nobody" }] } }),
      at(2, { type: "tool_end", id: "c2", name: "subagent", isError: true, output: "No subagent was started.\nTask 1: no agent definition", durationMs: 1 }),
      at(3, { type: "tool_start", id: "c3", name: "read", args: {} }),
    ];
    expect(delegations(events)).toEqual([{ callId: "c2", agent: "nobody", task: "x", status: "failed", answer: "", problem: "No subagent was started.\nTask 1: no agent definition" }]);
  });
});
