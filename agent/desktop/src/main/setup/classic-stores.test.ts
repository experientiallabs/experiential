import { mkdtemp, readFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { INSTRUCTIONS_MAX, OffSkills, StandingInstructions } from "./classic-stores.js";

describe("the classic app's setup stores", () => {
  it("keeps instructions, appends imported sections and scrubs secrets", async () => {
    const dir = await mkdtemp(join(tmpdir(), "setup-classic-"));
    const store = new StandingInstructions(join(dir, "instructions.md"));
    expect(await store.read()).toBe("");
    await store.write("Be brief.");
    await store.append("Use metric units. ghp_abcdefghijklmnopqrstuvwxyz0123456789", "~/.codex/AGENTS.md");
    const text = await new StandingInstructions(join(dir, "instructions.md")).read();
    expect(text).toBe("Be brief.\n\n## ~/.codex/AGENTS.md\n\nUse metric units. [secret removed]\n");
    await expect(store.write("x".repeat(INSTRUCTIONS_MAX + 1))).rejects.toThrow(/at most/);
    await expect(store.write(3)).rejects.toThrow(/as text/);
  });

  it("remembers which shared skills are off", async () => {
    const dir = await mkdtemp(join(tmpdir(), "setup-classic-"));
    const off = new OffSkills(join(dir, "skills-off.json"));
    expect(await off.set("cite", false)).toEqual(["cite"]);
    expect(await off.set("lint", false)).toEqual(["cite", "lint"]);
    expect(await off.set("cite", true)).toEqual(["lint"]);
    expect(JSON.parse(await readFile(join(dir, "skills-off.json"), "utf8"))).toEqual({ off: ["lint"] });
    expect([...await new OffSkills(join(dir, "skills-off.json")).list()]).toEqual(["lint"]);
    await expect(off.set("", true)).rejects.toThrow();
  });
});
