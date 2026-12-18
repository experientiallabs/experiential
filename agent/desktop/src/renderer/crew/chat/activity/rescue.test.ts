import { describe, expect, it } from "vitest";
import { done, end, events, run, say, tool } from "./fixtures.js";
import { FIRST_REPLY_MS, rescueLine, waitingForFirstReply } from "./rescue.js";

const START = 1_000_000;
describe("waitingForFirstReply", () => {
  const started = events([run()], START);
  it("waits 45 s from run_start", () => {
    expect(waitingForFirstReply(started, START + FIRST_REPLY_MS - 1)).toBe(false);
    expect(waitingForFirstReply(started, START + FIRST_REPLY_MS)).toBe(true);
  });
  it("stops once text, thinking or a tool call arrives, or the run ends", () => {
    const late = START + 10 * FIRST_REPLY_MS;
    expect(waitingForFirstReply(events([run(), say("hi")], START), late)).toBe(false);
    expect(waitingForFirstReply(events([run(), { type: "thinking", delta: "hm" }], START), late)).toBe(false);
    expect(waitingForFirstReply(events([run(), tool("1", "read"), done("1", "read")], START), late)).toBe(false);
    expect(waitingForFirstReply(events([run(), end("error")], START), late)).toBe(false);
    expect(waitingForFirstReply(events([{ type: "error", message: "slow" }], START), late)).toBe(false);
  });
  it("ignores events that are not a first token", () => {
    expect(waitingForFirstReply(events([run(), { type: "error", message: "retrying" }], START), START + FIRST_REPLY_MS + 2000)).toBe(true);
  });
});

it("words the rescue line", () => {
  expect(rescueLine("Nova", "Model Two")).toBe("Nova hasn't heard back from Model Two yet.");
});
