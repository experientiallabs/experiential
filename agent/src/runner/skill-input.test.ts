import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, expect, it } from "vitest";
import { withSkillInput } from "./skill-input.js";

let root: string;
beforeEach(async () => { root = await mkdtemp(join(tmpdir(), "skill-input-")); });
afterEach(async () => { await rm(root, { recursive: true, force: true }); });

it("puts a skill command's text where the skill says {input}, and leaves other prompts to Pi", async () => {
  await writeFile(join(root, "sum.md"), "---\nname: sum-up\ndescription: Sum up.\n---\n\nSummarize {input} in one line.");
  await writeFile(join(root, "plain.md"), "---\nname: plain\ndescription: Plain.\n---\n\nBe brief.");
  const skills = [{ name: "sum-up", filePath: join(root, "sum.md"), baseDir: root }, { name: "plain", filePath: join(root, "plain.md"), baseDir: root }];
  expect(withSkillInput("/skill:sum-up the release notes", skills))
    .toBe(`<skill name="sum-up" location="${join(root, "sum.md")}">\nReferences are relative to ${root}.\n\nSummarize the release notes in one line.\n</skill>`);
  expect(withSkillInput("/skill:sum-up", skills)).toContain("Summarize  in one line.");
  expect(withSkillInput("/skill:plain the notes", skills)).toBe("/skill:plain the notes");
  expect(withSkillInput("/skill:missing x", skills)).toBe("/skill:missing x");
  expect(withSkillInput("hello {input}", skills)).toBe("hello {input}");
});
