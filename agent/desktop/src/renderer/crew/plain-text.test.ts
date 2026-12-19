import { expect, it } from "vitest";
import { plainText } from "./plain-text.js";

it("turns Markdown into the plain words a preview shows", () => {
  expect(plainText("**The market is growing** and `plan.md` is [here](https://x.test).")).toBe("The market is growing and plan.md is here.");
  expect(plainText("## Plan\n- Beta\n> quoted")).toBe("Plan\nBeta\nquoted");
  expect(plainText("| Week | Goal |\n| --- | --- |\n| 1 | Private beta |")).toBe("Week · Goal\n1 · Private beta");
  expect(plainText("```ts\nconst a = 1;\n```")).toBe("const a = 1;");
  expect(plainText("snake_case_name and 2*3*4")).toBe("snake_case_name and 2*3*4");
});
