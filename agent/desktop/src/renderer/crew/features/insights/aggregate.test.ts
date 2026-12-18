import { describe, expect, it } from "vitest";
import type { RunRecord } from "../../../../main/crew-features/shell/ledger.js";
import type { RunEventBody } from "../../../../../../src/runner/protocol.js";
import type { RunEvent } from "../../../../shared.js";
import { aggregate, runFacts } from "./aggregate.js";

const at = (ts: number, body: RunEventBody, seq = 1): RunEvent => ({ seq, ts, ...body } as RunEvent);
const turn = (model: string, costUsd: number, input: number, output: number): RunEvent =>
  at(0, { type: "turn", model, inputTokens: input, cachedInputTokens: 0, outputTokens: output, costUsd, durationMs: 10, stopReason: "stop" });
const now = new Date(2026, 11, 17, 15, 0).getTime();
const day = (back: number, hour = 10) => new Date(2026, 11, 17 - back, hour).getTime();
const run = (runId: string, botId: string, startedAt: number, credits: number, models = ["m-large"]): RunRecord =>
  ({ runId, conversationId: `c-${botId}`, chat: { kind: "bot", id: botId }, botId, startedAt, credits, turns: 1, models });

describe("insights aggregation", () => {
  it("reads tokens, tool calls and credits by model from a run's events, teammates included", () => {
    const facts = runFacts([
      turn("m-large", 0.05, 900, 100),
      at(1, { type: "tool_start", id: "s", name: "subagent", args: { tasks: [{ task: "x", agent: "orin" }] } }),
      at(2, { type: "tool_end", id: "s", name: "subagent", isError: false, durationMs: 1,
        output: "## Subagent 1: orin (m-small, done)\nUsage: 1 model call, 400 in / 100 out tokens, $0.0100\n\nok\n\nTotal subagent cost: $0.0100" }),
    ]);
    expect(facts).toEqual({ inputTokens: 1300, outputTokens: 200, tools: 1, byModel: { "m-large": { credits: 5, tokens: 1000 }, "m-small": { credits: 1, tokens: 500 } } });
  });

  it("sums the last 30 local days, by bot, by model and by kind of run, and ranks the most expensive runs", () => {
    const runs = [run("a", "ada", day(0), 4), run("b", "ada", day(0, 12), 1), run("c", "bo", day(3), 10, ["m-small"]), run("old", "bo", day(40), 99), run("d", "bo", day(29), 0.5)];
    const facts = new Map([
      ["a", { inputTokens: 100, outputTokens: 50, tools: 2, byModel: { "m-large": { credits: 4, tokens: 150 } } }],
      ["b", { inputTokens: 10, outputTokens: 5, tools: 0, byModel: { "m-large": { credits: 1, tokens: 15 } } }],
    ]);
    const insights = aggregate(runs, facts, now);
    expect(insights.days).toHaveLength(30);
    expect(insights.days.at(-1)).toMatchObject({ credits: 5, tokens: 165, runs: 2 });
    expect(insights.days[0]).toMatchObject({ credits: 0.5, runs: 1 });
    expect(insights.total).toEqual({ credits: 15.5, tokens: 165, runs: 4 });
    expect(insights.byBot.map((row) => [row.id, row.credits])).toEqual([["bo", 10.5], ["ada", 5]]);
    expect(insights.byModel.map((row) => [row.id, row.credits])).toEqual([["m-small", 10], ["m-large", 5.5]]);
    expect(insights.top.map((entry) => entry.runId)).toEqual(["c", "a", "b", "d"]);
    expect(insights.mix).toEqual({ tools: { runs: 1, credits: 4 }, chat: { runs: 1, credits: 1 }, unknown: { runs: 2, credits: 10.5 } });
  });
});
