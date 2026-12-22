import { describe, expect, it } from "vitest";
import { repeatedTasks, taskKey, withoutRepeats } from "./repeats.js";

describe("repeated subagent tasks", () => {
  it("finds a task repeated for the same agent, whatever its case and punctuation", () => {
    const tasks = [{ task: "Research the market.", agent: "orin" }, { task: "research the  market", agent: "Orin" }, { task: "Research the market.", agent: "wren" }];
    expect(repeatedTasks(tasks)).toEqual([null, 0, null]);
    expect(withoutRepeats(tasks)).toEqual([tasks[0], tasks[2]]);
  });
  it("never drops an unnamed task: identical ones are parallel attempts", () => {
    expect(repeatedTasks([{ task: "A" }, { task: "a!" }, { task: "A", agent: "orin" }, { task: "A ", agent: "ORIN" }])).toEqual([null, null, null, 2]);
    expect(taskKey("  Hello, World! ")).toBe("hello world");
  });
});
