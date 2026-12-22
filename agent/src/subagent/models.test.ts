import { describe, expect, it } from "vitest";
import { chooseModelName, resolutionProblem, resolveModelName } from "./models.js";

const LISTED = ["gemini-4-neon", "gemini-4-argon", "gemini-3.5-flash", "gemini-3.5-flash-lite", "experiential-large", "claude-sonnet-4.6", "gpt-6-luna"];

describe("resolveModelName", () => {
  it.each([
    ["gemini-4-neon", "gemini-4-neon"],
    ["Gemini-4-Neon", "gemini-4-neon"],
    ["experiential/gemini-4-neon", "gemini-4-neon"],
    ["google/gemini-4-neon", "gemini-4-neon"],
    ["Gemini 4 Neon", "gemini-4-neon"],
    ["neon", "gemini-4-neon"],
    ["NEON", "gemini-4-neon"],
    ["4 neon", "gemini-4-neon"],
    ["argon", "gemini-4-argon"],
    ["luna", "gpt-6-luna"],
    ["sonnet", "claude-sonnet-4.6"],
    // An exact id beats the longer ids it is part of.
    ["gemini-3.5-flash", "gemini-3.5-flash"]
  ])("resolves %s to %s", (name, id) => {
    expect(resolveModelName(name, LISTED)).toEqual({ status: "resolved", id });
  });

  it("refuses a short name several models share, naming them", () => {
    const resolution = resolveModelName("flash", LISTED);
    expect(resolution).toEqual({ status: "ambiguous", query: "flash", candidates: ["gemini-3.5-flash", "gemini-3.5-flash-lite"] });
    expect(resolutionProblem(resolution as Exclude<typeof resolution, { status: "resolved" }>)).toBe(
      'Model "flash" matches several models: gemini-3.5-flash, gemini-3.5-flash-lite. Name one of them exactly.'
    );
  });

  it("refuses an unknown name with close matches", () => {
    const resolution = resolveModelName("gemini-4-nean", LISTED);
    expect(resolution.status).toBe("unknown");
    if (resolution.status !== "unknown") return;
    expect(resolution.candidates[0]).toBe("gemini-4-neon");
    expect(resolutionProblem(resolution)).toMatch(/^The gateway lists no model "gemini-4-nean"\. Close matches: gemini-4-neon/);
  });

  it("refuses a name nothing is close to, without suggestions", () => {
    const resolution = resolveModelName("zzzz", LISTED);
    expect(resolution).toEqual({ status: "unknown", query: "zzzz", candidates: [] });
    expect(resolutionProblem(resolution as Exclude<typeof resolution, { status: "resolved" }>)).toBe('The gateway lists no model "zzzz". Run exp-code --list-models to see every model.');
  });

  it("refuses a blank name", () => {
    expect(resolveModelName("  ", LISTED).status).toBe("unknown");
  });
});

describe("chooseModelName", () => {
  const all = { task: "a", agent: "b", setting: "c", env: "d", parent: "e" };

  it("takes the task, then the agent definition, the setting, the environment and the parent", () => {
    expect(chooseModelName(all)).toEqual({ name: "a", source: "task" });
    expect(chooseModelName({ ...all, task: undefined })).toEqual({ name: "b", source: "agent" });
    expect(chooseModelName({ ...all, task: undefined, agent: undefined })).toEqual({ name: "c", source: "setting" });
    expect(chooseModelName({ ...all, task: undefined, agent: undefined, setting: undefined })).toEqual({ name: "d", source: "env" });
    expect(chooseModelName({ parent: "e" })).toEqual({ name: "e", source: "parent" });
  });

  it("skips blank values and answers undefined when nothing names a model", () => {
    expect(chooseModelName({ task: " ", env: "", parent: "e" })).toEqual({ name: "e", source: "parent" });
    expect(chooseModelName({})).toBeUndefined();
  });
});
