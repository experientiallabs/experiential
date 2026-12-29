import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { describeSubagentModel, runSubagentModelCommand } from "./command.js";
import { readSubagentModelSetting, writeSubagentModelSetting } from "./settings.js";

let dir: string;

beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), "exp-code-subagent-settings-"));
});

afterEach(() => {
  rmSync(dir, { recursive: true, force: true });
});

const settings = () => JSON.parse(readFileSync(join(dir, "settings.json"), "utf8")) as Record<string, unknown>;
const listModels = async () => [{ id: "gemini-4-neon" }, { id: "gemini-4-argon" }, { id: "gemini-3.5-flash" }, { id: "gemini-3.5-flash-lite" }];

describe("the subagent model setting", () => {
  it("saves next to the other settings and keeps them", () => {
    writeFileSync(join(dir, "settings.json"), JSON.stringify({ defaultModel: "gpt-6-luna", defaultThinkingLevel: "high" }));
    writeSubagentModelSetting(dir, "gemini-4-neon");
    expect(settings()).toEqual({ defaultModel: "gpt-6-luna", defaultThinkingLevel: "high", subagentModel: "gemini-4-neon" });
    expect(readSubagentModelSetting(dir)).toBe("gemini-4-neon");
    writeSubagentModelSetting(dir, undefined);
    expect(settings()).toEqual({ defaultModel: "gpt-6-luna", defaultThinkingLevel: "high" });
    expect(readSubagentModelSetting(dir)).toBeUndefined();
  });

  it("creates the directory and file when there is none", () => {
    const nested = join(dir, "agent");
    writeSubagentModelSetting(nested, "gemini-4-neon");
    expect(readSubagentModelSetting(nested)).toBe("gemini-4-neon");
  });

  it("never overwrites a settings file that is not a JSON object", () => {
    writeFileSync(join(dir, "settings.json"), "[1, 2]");
    expect(() => writeSubagentModelSetting(dir, "gemini-4-neon")).toThrow(/not a JSON object/);
    expect(readFileSync(join(dir, "settings.json"), "utf8")).toBe("[1, 2]");
  });
});

describe("/subagent-model", () => {
  it("shows the current default with no argument", async () => {
    const shown = await runSubagentModelCommand("", { settingsDir: dir, listModels, env: {} }, "experiential-large");
    expect(shown).toEqual({ level: "info", text: describeSubagentModel(undefined, undefined, "experiential-large") });
    expect(shown.text).toMatch(/^Subagents run on the session's model, now experiential-large when a task names no model\./);
    const fromEnv = await runSubagentModelCommand("", { settingsDir: dir, listModels, env: { EXP_CODE_SUBAGENT_MODEL: "gpt-6-luna" } }, undefined);
    expect(fromEnv.text).toMatch(/^Subagents run on gpt-6-luna \(EXP_CODE_SUBAGENT_MODEL\)/);
  });

  it("saves a short name as the slug it resolves to, and clears it", async () => {
    expect(await runSubagentModelCommand("neon", { settingsDir: dir, listModels, env: {} }, undefined)).toEqual({ level: "info", text: "Subagents now run on gemini-4-neon when a task names no model." });
    expect(readSubagentModelSetting(dir)).toBe("gemini-4-neon");
    expect((await runSubagentModelCommand("", { settingsDir: dir, listModels, env: {} }, undefined)).text).toMatch(/^Subagents run on gemini-4-neon \(saved with \/subagent-model\)/);
    expect((await runSubagentModelCommand("default", { settingsDir: dir, listModels, env: {} }, undefined)).level).toBe("info");
    expect(readSubagentModelSetting(dir)).toBeUndefined();
  });

  it("refuses an ambiguous or unknown name and saves nothing", async () => {
    const ambiguous = await runSubagentModelCommand("flash", { settingsDir: dir, listModels, env: {} }, undefined);
    expect(ambiguous.level).toBe("error");
    expect(ambiguous.text).toMatch(/matches several models: gemini-3.5-flash, gemini-3.5-flash-lite/);
    expect((await runSubagentModelCommand("nothing-like-it", { settingsDir: dir, listModels, env: {} }, undefined)).level).toBe("error");
    expect(readSubagentModelSetting(dir)).toBeUndefined();
  });
});
