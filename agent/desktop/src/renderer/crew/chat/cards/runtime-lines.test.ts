import { expect, it } from "vitest";
import type { RunEvent, Turn } from "../../../../shared.js";
import { compactedLine, retryCause, retryLine } from "./runtime-lines.js";

const event = (seq: number, body: Record<string, unknown>) => ({ seq, ts: 0, ...body }) as unknown as RunEvent;

it("draws one retry line per turn, at the latest attempt, naming the cause in words", () => {
  const first = event(1, { type: "retrying", attempt: 1, maxAttempts: 3, delayMs: 0, reason: "503 upstream unavailable" });
  const second = event(2, { type: "retrying", attempt: 2, maxAttempts: 3, delayMs: 0, reason: "429 Too Many Requests" });
  const turn: Turn = { id: "t", index: 0, events: [first, second] };
  expect(retryLine(first, turn)).toBeNull();
  expect(retryLine(second, turn)).toBe("Retrying (2 of 3) after a rate limit");
  expect([retryCause("fetch failed"), retryCause("boom")]).toEqual(["a network problem", "an error"]);
});

it("says when earlier messages were summarized, and when that failed", () => {
  expect(compactedLine(event(1, { type: "compacted", reason: "threshold", tokensBefore: 120000 }))).toMatch(/^Earlier messages \(120.000 tokens\) were summarized to make room\.$/);
  expect(compactedLine(event(1, { type: "compacted", reason: "manual" }))).toBe("Earlier messages were summarized to make room.");
  expect(compactedLine(event(1, { type: "compacted", reason: "overflow", failed: true }))).toBe("Couldn't summarize earlier messages to make room.");
});
