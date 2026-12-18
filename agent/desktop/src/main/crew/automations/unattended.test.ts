import { describe, expect, it } from "vitest";
import type { RunEvent } from "../../../shared.js";
import { LOST_TURN_MS, UNATTENDED_LIMITS, countEvent, countStop, emptyTally, outOfTime, unattendedStop } from "./unattended.js";
import { unattendedLimit } from "../../crew-features/board-dispatch.js";

const turn = (ts = 1, costUsd = 0): RunEvent => ({ type: "turn", ts, costUsd } as unknown as RunEvent);
const declined = (ts = 1): RunEvent => ({ type: "tool_end", ts, isError: true, output: "The user declined this tool request." } as unknown as RunEvent);

describe("unattended limits (one implementation)", () => {
  it("stops at five declined tools, at 400 requests and at a credit budget", () => {
    expect(unattendedStop(Array.from({ length: 5 }, () => declined()), 0, 1)?.detail).toBe("Stopped after 5 tool requests were declined.");
    expect(unattendedStop(Array.from({ length: UNATTENDED_LIMITS.maxRequests }, () => turn()), 0, 1)?.detail).toMatch(/400 model requests/);
    const tally = emptyTally(0);
    countEvent(tally, turn(1, 0.5));
    expect(countStop(tally, 50)?.detail).toBe("Stopped at its budget of 50 credits.");
    expect(countStop(tally, 60)).toBeNull();
  });

  it("stops after four hours and after the lost window without progress", () => {
    expect(unattendedStop([turn(4 * 3_600_000 - 1)], 0, 4 * 3_600_000)?.detail).toBe(outOfTime(240));
    expect(outOfTime(240)).toMatch(/4 hours/);
    expect(outOfTime(30)).toMatch(/30 minutes/);
    const lost = unattendedStop([turn(10)], 0, 10 + LOST_TURN_MS);
    expect(lost).toEqual({ detail: "No progress for 15 minutes; stopped.", lost: true });
    expect(unattendedStop([turn(10)], 0, 10 + LOST_TURN_MS - 1)).toBeNull();
  });

  it("is what the team board stops its automatic runs with", () => {
    const events = Array.from({ length: 5 }, () => declined());
    expect(unattendedLimit(events, 0, 1)).toBe(unattendedStop(events, 0, 1)!.detail);
    expect(unattendedLimit([turn()], 0, 60_000)).toBeNull();
  });
});
