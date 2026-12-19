import { expect, it } from "vitest";
import { parseResume, resumeText, runCommand } from "./command.js";

it("writes the run command with quoted values and leaves blanks out", () => {
  expect(runCommand("ship", {})).toBe("/ship");
  expect(runCommand("ship", { branch: "main", note: "two words", empty: " " })).toBe('/ship branch=main note="two words"');
});

it("keeps the run token in the resume message and reads back only its step", () => {
  const text = resumeText('Write "notes".md', "wr-65a52e0cd8b90709f");
  expect(text).toContain("resume run wr-65a52e0cd8b90709f");
  expect(parseResume(text)).toBe('Write "notes".md');
  expect(parseResume("Go on with the run, please")).toBeNull();
});
