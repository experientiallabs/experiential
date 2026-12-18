import { describe, expect, it } from "vitest";
import type { RunEvent, Turn } from "../../../shared.js";
import { findInTurns, latestContext, runWords, transcriptMarkdown } from "./transcript.js";

let seq = 0;
const ev = (body: Record<string, unknown>, ts = 1_700_000_000_000): RunEvent => ({ seq: seq++, ts, ...body }) as RunEvent;
const start = (prompt: string, attachments: string[] = [], ts?: number) => ev({ type: "run_start", runId: "r", model: "m", prompt, attachments, restored: false }, ts);
const text = (delta: string) => ev({ type: "text", delta });
const turnCall = (input: number, cached: number, output: number, model = "m") =>
  ev({ type: "turn", model, inputTokens: input, cachedInputTokens: cached, outputTokens: output, costUsd: null, durationMs: 1, stopReason: "stop" });
const turn = (id: string, events: RunEvent[]): Turn => ({ id, index: 0, events });

describe("runWords", () => {
  it("joins the prompt and messages steered mid-turn, and the reply", () => {
    const words = runWords(turn("r1", [start("Fix the bug", ["attachments/a.txt"]), text("Looking"), ev({ type: "user_message", text: "Also the test" }), text(" now. ")]));
    expect(words).toEqual({ runId: "r1", user: "Fix the bug\n\nAlso the test", bot: "Looking now.", startedAt: 1_700_000_000_000, attachments: ["attachments/a.txt"] });
  });
  it("copes with a run that has no start", () => {
    expect(runWords(turn("r2", [ev({ type: "user_message", text: "hi" })]))).toEqual({ runId: "r2", user: "hi", bot: "", startedAt: null, attachments: [] });
  });
});

describe("findInTurns", () => {
  const turns = [
    turn("r1", [start("Where is the Config file?"), text("The config lives in config/app.yaml.")]),
    turn("r2", [start("thanks"), text("You're welcome.")]),
  ];

  it("finds every place case-insensitively, with the hit marked in the snippet", () => {
    const hits = findInTurns(turns, "  CONFIG ", new Set(["r1", "r2"]));
    expect(hits.map((hit) => [hit.runId, hit.side])).toEqual([["r1", "user"], ["r1", "bot"], ["r1", "bot"]]);
    for (const hit of hits) expect(hit.snippet.slice(hit.start, hit.end).toLowerCase()).toBe("config");
    expect(hits.every((hit) => !hit.offBranch)).toBe(true);
  });

  it("marks hits on another branch", () => {
    const hits = findInTurns(turns, "welcome", new Set(["r1"]));
    expect(hits).toEqual([expect.objectContaining({ runId: "r2", side: "bot", offBranch: true })]);
  });

  it("returns nothing for an empty query", () => {
    expect(findInTurns(turns, "   ", new Set())).toEqual([]);
  });

  it("cuts long text around the hit and keeps the offsets right after folding whitespace", () => {
    const long = `${"a ".repeat(60)}needle\n\n\nhere${" b".repeat(60)}`;
    const [hit] = findInTurns([turn("r", [start(long)])], "needle", new Set(["r"]));
    expect(hit!.snippet.startsWith("…")).toBe(true);
    expect(hit!.snippet.endsWith("…")).toBe(true);
    expect(hit!.snippet.slice(hit!.start, hit!.end)).toBe("needle");
    expect(hit!.snippet).toContain("needle here");
  });

  it("stops at 100 hits", () => {
    const many = [turn("r", [start("x ".repeat(80)), text("x ".repeat(80))])];
    expect(findInTurns(many, "x", new Set(["r"]))).toHaveLength(100);
  });
});

it("renders the transcript as Markdown with speakers and attachments", () => {
  const md = transcriptMarkdown("Nova", [
    turn("r1", [start("Hello", ["attachments/a.txt"]), text("Hi there")]),
    turn("r2", [ev({ type: "user_message", text: "" }), text("Only a reply")]),
  ], (runId) => (runId === "r1" ? "Nova" : "Lead"));
  expect(md).toMatch(/^# Nova\n\n## You \(.+\)\n\nHello\n\n- Attached: attachments\/a\.txt\n\n## Nova\n\nHi there\n\n## Lead\n\nOnly a reply\n$/);
});

describe("latestContext", () => {
  it("reads the newest model call across runs", () => {
    const turns = [turn("r1", [turnCall(10, 0, 5, "old")]), turn("r2", [turnCall(100, 50, 20, "a"), turnCall(200, 80, 30, "b")]), turn("r3", [text("no call")])];
    expect(latestContext(turns)).toEqual({ tokens: 310, model: "b" });
  });
  it("is empty before any call", () => {
    expect(latestContext([])).toEqual({ tokens: 0, model: null });
  });
});
