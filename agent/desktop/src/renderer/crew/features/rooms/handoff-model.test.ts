import { describe, expect, it } from "vitest";
import type { Delegation } from "../../crew-events.js";
import { chipText, doneWhen, filesIn, handoffState, shownAnswer } from "./handoff-model.js";

const item = (patch: Partial<Delegation>): Delegation => ({ callId: "c1", agent: "orin", task: "Find facts.\nDone when: three sources", status: "working", answer: "", ...patch });

describe("hand-off chips", () => {
  it("reads the chip from the task and the run", () => {
    expect(handoffState(item({}), true, false)).toBe("working");
    expect(handoffState(item({}), true, true)).toBe("waiting");
    expect(handoffState(item({}), false, false)).toBe("stopped");
    expect(chipText(handoffState(item({ status: "failed", problem: "no key" }), false, false))).toBe("Couldn't finish");
    expect(chipText("working")).toBe("Working");
    expect(chipText("waiting")).toBe("Waiting on you");
    expect(doneWhen(item({}).task)).toBe("three sources");
    expect(filesIn("I wrote notes/plan.md and `report.csv`.")).toEqual(["notes/plan.md", "report.csv"]);
  });
  it("drops a bare (no answer), however it is marked up", () => {
    expect(shownAnswer("(no answer)")).toBe("");
    expect(shownAnswer("  **(no answer)**\n")).toBe("");
    expect(shownAnswer("Found it.\n\n_(no answer)_")).toBe("Found it.");
    expect(shownAnswer("They said (no answer) twice.")).toBe("They said (no answer) twice.");
  });
});
