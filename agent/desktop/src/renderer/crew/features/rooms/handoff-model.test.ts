import { describe, expect, it } from "vitest";
import type { RunEvent } from "../../../../shared.js";
import type { Delegation } from "../../crew-events.js";
import { chipText, doneWhen, exchangeLine, filesIn, handoffState } from "./handoff-model.js";

const item = (patch: Partial<Delegation>): Delegation => ({ callId: "c1", agent: "orin", task: "Find facts.\nDone when: three sources", status: "working", answer: "", ...patch });

describe("hand-off chips", () => {
  it("reads the chip from the task and the run", () => {
    expect(handoffState(item({}), true, false)).toBe("working");
    expect(handoffState(item({}), true, true)).toBe("waiting");
    expect(handoffState(item({}), false, false)).toBe("stopped");
    expect(chipText(handoffState(item({ status: "failed", problem: "no key" }), false, false), "no key")).toBe("failed: no key");
    expect(chipText("failed", "400 (invalid_request_error): The page could not be opened.")).toBe("failed: The page could not be opened.");
    expect(doneWhen(item({}).task)).toBe("three sources");
    expect(filesIn("I wrote notes/plan.md and `report.csv`.")).toEqual(["notes/plan.md", "report.csv"]);
  });
  it("words the live exchange line", () => {
    const events = [{ seq: 1, ts: 1000, type: "tool_start", id: "c1", name: "subagent", args: {} }, { seq: 2, ts: 13_000, type: "tool_end", id: "c1", name: "subagent", isError: false, output: "", durationMs: 12_000 }] as RunEvent[];
    expect(exchangeLine("Nova", "Orin", item({}), [])).toBe("Nova is asking Orin…");
    expect(exchangeLine("Nova", "Orin", item({ answer: "partial" }), [])).toBe("Orin is working on it…");
    expect(exchangeLine("Nova", "Orin", item({ status: "done" }), events)).toBe("Orin answered in 12s");
    expect(exchangeLine("Nova", "Orin", item({ status: "failed", problem: "Timed out" }), [])).toBe("Orin ran out of time");
  });
});
