import { expect, test } from "vitest";
import { skillWords } from "./skill-title.js";

test("a skill id reads as words", () => {
  expect(skillWords("weekly-report")).toBe("Weekly report");
  expect(skillWords("review")).toBe("Review");
});
