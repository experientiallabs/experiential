import { describe, expect, it } from "vitest";
import { parseSlash, resumeToken, slashInstruction } from "./slash.js";

const saved = [{ name: "ship-it", inputs: [{ name: "branch" }, { name: "note" }] }, { name: "notes", inputs: [] }];

describe("slash commands", () => {
  it("finds a saved workflow and its inputs", () => {
    expect(parseSlash('/ship-it branch=main note="two words" and be quick', saved)).toEqual({ name: "ship-it", args: { branch: "main", note: "two words" }, unknown: [], rest: "and be quick" });
    expect(parseSlash("@Ada /notes", saved)).toMatchObject({ name: "notes", args: {} });
    expect(parseSlash("/ship-it branch: dev; color=red", saved)).toMatchObject({ args: { branch: "dev" }, unknown: ["color"] });
  });
  it("ignores unknown names and slashes later in the text", () => {
    expect(parseSlash("/deploy now", saved)).toBeNull();
    expect(parseSlash("please /ship-it", saved)).toBeNull();
    expect(parseSlash("/ship-itx", saved)).toBeNull();
  });
  it("tells the bot to call the tool with the args", () => {
    const text = slashInstruction(parseSlash("/ship-it branch=main color=red today", saved)!);
    expect(text).toContain('Call run_workflow now with name "ship-it" and args {"branch":"main"}');
    expect(text).toContain("from what they wrote: today");
    expect(text).toContain("color is not an input");
  });
  it("finds the run to go on with", () => {
    expect(resumeToken('Go on with the run from "Write notes.md": resume run wr-0a1b2c3d4e.')).toBe("wr-0a1b2c3d4e");
    expect(resumeToken("resume it")).toBeNull();
  });
});
