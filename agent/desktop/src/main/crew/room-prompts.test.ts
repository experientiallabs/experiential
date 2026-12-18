import { describe, expect, it } from "vitest";
import { contextBlock, goalDecision, passed, visibleText } from "./room-prompts.js";

describe("room prompts", () => {
  it("keeps the last 30 lines within the budget", () => {
    const lines = Array.from({ length: 40 }, (_, index) => `User: line ${index}`);
    const block = contextBlock(lines);
    expect(block).toHaveLength(32);
    expect(block.at(-1)).toBe("User: line 39");
  });
  it("reads the last valid goal block and hides it", () => {
    const text = 'Done.\n<crew-goal>{"status":"continue","next":"@Ben","instruction":"check"}</crew-goal>';
    expect(goalDecision(text)).toEqual({ status: "continue", next: "Ben", instruction: "check" });
    expect(goalDecision("<crew-goal>nope</crew-goal>")).toBeNull();
    expect(visibleText(text)).toBe("Done.");
    expect(passed("(pass)")).toBe(true);
    expect(passed("Pass.")).toBe(true);
    expect(passed("Passing thoughts")).toBe(false);
  });
});
