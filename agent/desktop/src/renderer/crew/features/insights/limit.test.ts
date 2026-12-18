import { describe, expect, it } from "vitest";
import { classifyLimit } from "./limit.js";

describe("the limit-error classifier", () => {
  it("knows a credit refusal by its code or its 402", () => {
    expect(classifyLimit({ message: "Insufficient credits", code: "insufficient_credits", ts: 0 })).toEqual({ kind: "credits", resetAt: null });
    expect(classifyLimit({ message: "402 Payment required", ts: 0 })).toEqual({ kind: "credits", resetAt: null });
  });
  it("knows a plan allowance refusal by a 429 that names its limit, even when it mentions credits", () => {
    expect(classifyLimit({ message: "429 free_limit_reached: you used today's free allowance. Buy credits to continue.", code: "insufficient_credits", ts: 0 }))
      .toEqual({ kind: "plan", resetAt: null });
  });
  it("reads a reset time, absolute or relative", () => {
    expect(classifyLimit({ message: "429 Daily limit reached; resets at 2026-12-18T00:00:00Z", code: "rate_limited", ts: 0 })!.resetAt).toBe(Date.parse("2026-12-18T00:00:00Z"));
    expect(classifyLimit({ message: "429 quota exceeded, try again in 30 minutes", code: "rate_limited", ts: 1000 })!.resetAt).toBe(1000 + 30 * 60_000);
  });
  it("reads the wait the runner reports when it does not retry a long one", () => {
    const message = "429 (invalid_request_error): free_limit_reached: You used today's free allowance. The gateway asked to wait 2 hours 30 minutes before trying again (until 03:18 AM), so exp-code did not retry.";
    expect(classifyLimit({ message, code: "rate_limited", ts: 0 })).toEqual({ kind: "plan", resetAt: 2.5 * 3_600_000 });
  });
  it("leaves plain throttles and other errors to the default text", () => {
    expect(classifyLimit({ message: "429 Too Many Requests", code: "rate_limited", ts: 0 })).toBeNull();
    expect(classifyLimit({ message: "The agent reached its limit for one message.", code: "run_limit", ts: 0 })).toBeNull();
    expect(classifyLimit({ message: "500 upstream failed", ts: 0 })).toBeNull();
  });
});
