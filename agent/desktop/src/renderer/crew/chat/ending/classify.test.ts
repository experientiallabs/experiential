import { describe, expect, it } from "vitest";
import { call, done, end, events, fail, run, say, tool } from "../activity/fixtures.js";
import { announcement, retryTime, turnEnding } from "./classify.js";

const ending = (...bodies: Parameters<typeof events>[0]) => turnEnding({ events: events(bodies) }, new Date(2026, 11, 17, 10, 0).getTime());

describe("turnEnding", () => {
  it("is nothing while running or after a clean finish", () => {
    expect(ending(run(), say("hi")).kind).toBe("none");
    expect(ending(run(), say("hi"), call("stop"), end("complete")).kind).toBe("none");
  });
  it("calls a stop quiet and retryable, never red", () => {
    expect(ending(run(), end("aborted"))).toMatchObject({ kind: "stopped", tone: "quiet", cause: "You stopped this.", retryable: true });
  });
  it("names a gateway 500 in plain words with the raw message in Details", () => {
    expect(ending(run(), fail("500 Internal Server Error"), end("error"))).toMatchObject({ kind: "failed", tone: "danger", retryable: true,
      cause: "The model service had a problem and did not answer (error 500).", details: "500 Internal Server Error" });
  });
  it("offers Credits when out of credits or over a spend limit", () => {
    expect(ending(run(), fail("402 Insufficient credits", "insufficient_credits"), end("error"))).toMatchObject({ kind: "out_of_credits", fix: "credits", retryable: false });
    expect(ending(run(), fail("402 spend limit reached", "insufficient_credits"), end("error"))).toMatchObject({ kind: "spend_limit", fix: "credits" });
  });
  it("offers another model for an unavailable model, a too large request and a safety stop", () => {
    expect(ending(run(), fail("This model is not available", "model_unavailable"), end("error")).fix).toBe("switch_model");
    expect(ending(run(), fail("400 This model's maximum context length is 8192 tokens"), end("error"))).toMatchObject({ kind: "too_large", fix: "switch_model" });
    expect(ending(run(), fail("400 Output blocked by content filter"), end("error"))).toMatchObject({ kind: "refused", fix: "switch_model" });
    expect(ending(run(), call("content_filter"), end("complete")).kind).toBe("refused");
  });
  it("schedules a rate-limited retry at the time the gateway gave", () => {
    const info = ending(run(), fail("429 rate limited. The gateway asked to wait 1 hour before trying again (until 11:00), so exp-code did not retry.", "rate_limited"), end("error"));
    expect(info).toMatchObject({ kind: "rate_limited", fix: "retry_at", retryAt: new Date(2026, 11, 17, 11, 0).getTime() });
    expect(ending(run(), fail("429 slow down"), end("error"))).toMatchObject({ kind: "rate_limited", fix: null, retryAt: null });
  });
  it("tells a dropped stream from an app restart", () => {
    expect(ending(run(), fail("Error. The reply was interrupted after it started."), end("error")).kind).toBe("stream_dropped");
    expect(ending(run(), fail("The model call was interrupted too many times.", "interrupted"), end("error")).kind).toBe("stream_dropped");
    expect(ending(run(), end("interrupted"))).toMatchObject({ kind: "interrupted", tone: "quiet" });
  });
  it("reports limits and max length quietly without Retry", () => {
    expect(ending(run(), fail("limit", "run_limit"), end("limit"))).toMatchObject({ kind: "run_limit", tone: "quiet", retryable: false });
    expect(ending(run(), say("a"), call("length"), end("complete"))).toMatchObject({ kind: "max_length", retryable: false });
    expect(ending(run(), fail("restarting", "restart_limit"), end("error")).kind).toBe("restart_limit");
  });
  it("is partly done when the reply came back but a step failed", () => {
    const info = ending(run(), tool("1", "bash", { command: "npm test" }), done("1", "bash", "exit 1\nmore", true), say("Here it is."), call("stop"), end("complete"));
    expect(info).toMatchObject({ kind: "partly_done", tone: "quiet", retryable: false, details: "bash npm test: exit 1" });
  });
  it("never calls the person's own answer to a request a failed step", () => {
    expect(ending(run(), tool("1", "request_hand_off", { reason: "Solve the check" }), done("1", "request_hand_off", "Computer use is off.", true), say("Thanks."), call("stop"), end("complete")).kind).toBe("none");
    expect(ending(run(), tool("1", "request_credential", {}), done("1", "request_credential", "The user declined this tool request.", true), say("Thanks."), call("stop"), end("complete")).kind).toBe("none");
  });
  it("declines a connector form quietly and keeps other notices", () => {
    expect(ending(run(), fail("Docs asked you to fill in 2 fields, which can't show here, so the request was declined."), say("ok"), end("complete")).kind).toBe("form_declined");
    expect(ending(run(), fail("Continuing without GitHub for this turn."), say("ok"), end("complete"))).toMatchObject({ kind: "notice", tone: "quiet" });
  });
});

describe("retryTime", () => {
  const now = new Date(2026, 11, 17, 23, 30).getTime();
  it("rolls a clock time already past to tomorrow and reads waits", () => {
    expect(retryTime("(until 00:15)", now)).toBe(new Date(2026, 11, 18, 0, 15).getTime());
    expect(retryTime("(until 11:45 PM)", now)).toBe(new Date(2026, 11, 17, 23, 45).getTime());
    expect(retryTime("wait 3 minutes", now)).toBe(now + 180_000);
    expect(retryTime("nothing", now)).toBeNull();
  });
});

describe("announcement", () => {
  it("says what a finished turn did", () => {
    expect(announcement({ events: events([run(), say("x".repeat(200)), end("complete")]) }, "Nova")).toBe(`Nova replied: ${"x".repeat(140)}…`);
    expect(announcement({ events: events([run(), fail("500 boom"), end("error")]) }, "Nova")).toBe("Nova failed");
    expect(announcement({ events: events([run(), tool("1", "bash"), done("1", "bash", "x", true), say("ok"), end("complete")]) }, "Nova")).toBe("Nova partly done");
    expect(announcement({ events: events([run(), say("hi")]) }, "Nova")).toBeNull();
  });
});

it("says a turn the app stopped for making no progress stalled, never that the person stopped it", () => {
  const ending = turnEnding({ events: [
    { seq: 1, ts: 1, type: "error", code: "stalled", message: "The turn made no progress for 20 minutes and was stopped." },
    { seq: 2, ts: 2, type: "run_end", status: "aborted", turns: 0, costUsd: 0, durationMs: 0 },
  ] });
  expect(ending.kind).toBe("stalled");
  expect(ending.cause).toContain("20");
});
