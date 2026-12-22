import { describe, expect, it } from "vitest";
import type { Turn } from "../../shared.js";
import { renderTranscript, TOOL_OUTPUT_CHARS } from "./transcript.js";

describe("renderTranscript", () => {
  it("keeps each tool's output in a fence it cannot close, trimmed past the limit (GP-43)", () => {
    const tricky = "result\n````\n# Not a heading\n";
    const turn = { id: "r1", index: 0, events: [
      { seq: 1, ts: 0, type: "run_start", prompt: "Look it up" },
      { seq: 2, ts: 0, type: "tool_start", id: "t1", name: "web_fetch", args: {} },
      { seq: 3, ts: 0, type: "tool_end", id: "t1", name: "web_fetch", isError: false, output: tricky, durationMs: 1 },
      { seq: 4, ts: 0, type: "tool_end", id: "t2", name: "bash", isError: true, output: "x".repeat(TOOL_OUTPUT_CHARS + 10), durationMs: 1 },
      { seq: 5, ts: 0, type: "text", delta: "Found it." },
      { seq: 6, ts: 0, type: "run_end", status: "complete" },
    ] } as unknown as Turn;
    const markdown = renderTranscript("Nova", [turn], () => "Nova", new Date(0));
    expect(markdown).toContain("**web_fetch**\n\n`````text\nresult\n````\n# Not a heading\n\n`````");
    expect(markdown).toContain("**bash** (failed)");
    expect(markdown).toContain("(trimmed: 10 more characters)");
    expect(markdown).not.toContain("x".repeat(TOOL_OUTPUT_CHARS + 1));
  });
});
