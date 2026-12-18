import { expect, it } from "vitest";
import { runCommand } from "./command.js";

it("writes the run command with quoted values and leaves blanks out", () => {
  expect(runCommand("ship", {})).toBe("/ship");
  expect(runCommand("ship", { branch: "main", note: "two words", empty: " " })).toBe('/ship branch=main note="two words"');
});
