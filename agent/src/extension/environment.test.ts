import { chmodSync, mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { missingCommandsNote, onPath } from "./environment.js";
import { addCoworkSection, COWORK_SECTION } from "./prompt.js";

describe("missing commands", () => {
  it("finds executables on PATH", () => {
    const dir = mkdtempSync(join(tmpdir(), "exp-code-path-"));
    writeFileSync(join(dir, "tool"), "#!/bin/sh\n");
    chmodSync(join(dir, "tool"), 0o755);
    writeFileSync(join(dir, "plain"), "");
    expect(onPath("tool", { PATH: dir }, "linux")).toBe(true);
    expect(onPath("plain", { PATH: dir }, "linux")).toBe(false);
    expect(onPath("tool", { PATH: "" }, "linux")).toBe(false);
    writeFileSync(join(dir, "win.EXE"), "");
    expect(onPath("win", { PATH: dir, PATHEXT: ".COM;.EXE" }, "win32")).toBe(true);
  });

  it("names what is missing and what to use instead", () => {
    expect(missingCommandsNote(() => true)).toBeUndefined();
    expect(missingCommandsNote((name) => name === "python")).toBe("- Not installed on this computer: rg (search with grep -rn instead).");
    expect(missingCommandsNote(() => false)).toMatch(/^- Not installed on this computer: rg \(.*\); python3 \(.*install Python 3.*\)\.$/);
  });

  it("appends the note to the cowork section", () => {
    const options = { sections: {} as Record<string, string> };
    addCoworkSection(options, "- Not installed on this computer: rg.");
    expect(options.sections.cowork).toBe(`${COWORK_SECTION}\n- Not installed on this computer: rg.`);
    addCoworkSection(options);
    expect(options.sections.cowork).toBe(COWORK_SECTION);
  });
});
