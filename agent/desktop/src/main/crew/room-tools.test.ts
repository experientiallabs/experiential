import { describe, expect, it } from "vitest";
import { PostBudget } from "./room-tools.js";

describe("post budget", () => {
  it("refuses duplicates, floods without the user, and loops", () => {
    let now = 1;
    const budget = new PostBudget(() => now);
    expect(budget.check("a", "b", "hi")).toBeNull();
    budget.record("a", "b", "hi");
    expect(budget.check("a", "b", "hi")).toMatch(/same message/);
    budget.record("a", "b", "again");
    now += 1000;
    expect(budget.check("c", "b", "third")).toMatch(/waiting for the user/);
    budget.human("b");
    now += 1;
    budget.record("b", "c", "pass it on");
    expect(budget.check("c", "a", "back to you")).toMatch(/loop/);
  });
});
