import { describe, expect, it } from "vitest";
import type { RunEvent } from "../../../shared.js";
import { attachmentName, citationsOf, dayLabel, isLong, promptOf, quoteOf, replySegments, replyText, withCitations, withQuote } from "./message-model.js";

const ev = (body: Record<string, unknown>, ts = 1): RunEvent => ({ seq: 0, ts, ...body }) as RunEvent;

describe("replySegments", () => {
  it("joins text deltas and splits at messages steered mid-turn", () => {
    const events = [ev({ type: "text", delta: "Hel" }), ev({ type: "thinking", delta: "hmm" }), ev({ type: "text", delta: "lo" }),
      ev({ type: "user_message", text: "faster" }, 9), ev({ type: "text", delta: "OK" })];
    expect(replySegments(events)).toEqual([{ kind: "text", text: "Hello" }, { kind: "steer", text: "faster", ts: 9 }, { kind: "text", text: "OK" }]);
    expect(replyText(events)).toBe("HelloOK");
  });
  it("drops blank text, keeps a steer", () => {
    expect(replySegments([ev({ type: "text", delta: "  " }), ev({ type: "user_message", text: "hi" }, 3)])).toEqual([{ kind: "steer", text: "hi", ts: 3 }]);
  });
});

it("promptOf reads the run start", () => {
  const turn = { id: "r", index: 0, events: [ev({ type: "run_start", runId: "r", model: "m", prompt: "Hi", attachments: ["a/b.png"], restored: false }, 5)] };
  expect(promptOf(turn)).toEqual({ text: "Hi", attachments: ["a/b.png"], ts: 5, model: "m" });
  expect(promptOf({ id: "r", index: 0, events: [] })).toEqual({ text: "", attachments: [], ts: null, model: "" });
  expect(attachmentName("attachments\\x\\c.txt")).toBe("c.txt");
});

describe("quotes", () => {
  it("round trips a quote and a body", () => {
    const text = withQuote("first line\nsecond line", "my answer\n\nmore");
    expect(text).toBe("> first line\n> second line\n\nmy answer\n\nmore");
    expect(quoteOf(text)).toEqual({ quote: "first line\nsecond line", body: "my answer\n\nmore" });
  });
  it("keeps at most six quoted lines", () => {
    expect(quoteOf(withQuote(["1", "2", "3", "4", "5", "6", "7"].join("\n"), "b")).quote).toBe("1\n2\n3\n4\n5\n6");
  });
  it("leaves a message without a leading quote alone", () => {
    expect(quoteOf("plain")).toEqual({ quote: null, body: "plain" });
    expect(quoteOf("> no blank line after")).toEqual({ quote: null, body: "> no blank line after" });
  });
});

it("isLong: over 600 characters or 8 lines", () => {
  expect(isLong("x".repeat(600))).toBe(false);
  expect(isLong("x".repeat(601))).toBe(true);
  expect(isLong("a\n".repeat(7) + "a")).toBe(false);
  expect(isLong("a\n".repeat(8) + "a")).toBe(true);
});

describe("dayLabel", () => {
  const now = new Date(2026, 11, 17, 15, 0).getTime();
  const time = (ts: number) => new Intl.DateTimeFormat(undefined, { hour: "numeric", minute: "2-digit" }).format(ts);
  it("says Today and Yesterday", () => {
    const today = new Date(2026, 11, 17, 9, 5).getTime();
    const yesterday = new Date(2026, 11, 16, 23, 59).getTime();
    expect(dayLabel(today, now)).toBe(`Today ${time(today)}`);
    expect(dayLabel(yesterday, now)).toBe(`Yesterday ${time(yesterday)}`);
  });
  it("gives a date this year, and the year for older ones", () => {
    const earlier = new Date(2026, 10, 3, 8, 0).getTime();
    const older = new Date(2025, 0, 2, 8, 0).getTime();
    const date = new Intl.DateTimeFormat(undefined, { weekday: "short", month: "short", day: "numeric" }).format(earlier);
    expect(dayLabel(earlier, now)).toBe(`${date} ${time(earlier)}`);
    expect(dayLabel(older, now)).toContain("2025");
    expect(dayLabel(older, now)).not.toMatch(/^(Today|Yesterday)/);
  });
});

describe("citations", () => {
  it("puts each citation on its own line first and reads them back", () => {
    const text = withCitations([{ quote: "the launch is\nFriday", comment: "why?" }, { quote: "three sources" }], "Can we move it?");
    expect(text).toBe("Cited: \u201cthe launch is Friday\u201d (comment: why?)\nCited: \u201cthree sources\u201d\n\nCan we move it?");
    expect(citationsOf(text)).toEqual({ citations: [{ quote: "the launch is Friday", comment: "why?" }, { quote: "three sources" }], body: "Can we move it?" });
    expect(citationsOf("Plain message")).toEqual({ citations: [], body: "Plain message" });
  });
});
