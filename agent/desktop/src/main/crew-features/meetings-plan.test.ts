import { describe, expect, it } from "vitest";
import { currentVersion, describeHistory, emptyPlan, PLAN_VERSIONS_KEPT, planFile, restorePlan, writePlan } from "./meetings-plan.js";

const id = "8d3c1f9e-2b1a-4c5d-9e8f-0a1b2c3d4e5f";
const at = new Date("2026-12-17T10:00:00Z");

describe("room plan", () => {
  it("names a data file the feature context accepts", () => {
    expect(planFile(id)).toBe(`plan-${id}.json`);
    expect(() => planFile("../x")).toThrow("Unknown channel.");
  });

  it("saves versions, refuses a stale write and skips a no-op", () => {
    const one = writePlan(emptyPlan(id), "# Plan\r\n- ship", "Nova", 0, at);
    expect(currentVersion(one)).toEqual({ version: 1, text: "# Plan\n- ship", savedAt: at.toISOString(), by: "Nova" });
    const two = writePlan(one, "# Plan\n- ship\n- test", "Orin", 1, at);
    expect(currentVersion(two)?.version).toBe(2);
    expect(() => writePlan(two, "mine", "Nova", 1)).toThrow("The plan changed since version 1 (it is at version 2 now). Read it again, then write.");
    expect(writePlan(two, "# Plan\n- ship\n- test", "Nova")).toBe(two);
    expect(() => writePlan(two, 5, "Nova")).toThrow("Write the plan as Markdown text.");
  });

  it("restores an old version as a new one and keeps a bounded history", () => {
    let plan = writePlan(writePlan(emptyPlan(id), "first", "Nova", undefined, at), "second", "Orin", undefined, at);
    plan = restorePlan(plan, 1, "You", at);
    expect(currentVersion(plan)).toMatchObject({ version: 3, text: "first", restoredFrom: 1, by: "You" });
    expect(restorePlan(plan, 3, "You")).toBe(plan);
    expect(() => restorePlan(plan, 9, "You")).toThrow("Version 9 is not in the plan's history.");
    expect(describeHistory(plan).split("\n")[0]).toBe(`v3 by You at ${at.toISOString()} (restored v1): first`);
    for (let n = 0; n < PLAN_VERSIONS_KEPT + 5; n += 1) plan = writePlan(plan, `text ${n}`, "Nova");
    expect(plan.versions).toHaveLength(PLAN_VERSIONS_KEPT);
    expect(currentVersion(plan)?.version).toBe(3 + PLAN_VERSIONS_KEPT + 5);
  });
});
