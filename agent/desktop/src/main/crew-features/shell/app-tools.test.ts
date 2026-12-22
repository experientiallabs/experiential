import { describe, expect, it } from "vitest";
import type { CrewFeatureContext, CrewRunPlan } from "../types.js";
import { APP_GUIDE, APP_SETTINGS, appTools } from "./app-tools.js";
import type { CrewShell } from "./core.js";

const shell = { settings: { language: "system", notifications: { enabled: true, sound: false } } } as unknown as CrewShell;
const tools = appTools({ speaker: { name: "Nova" } } as CrewRunPlan, {} as CrewFeatureContext, () => shell);
const settings = tools.find((tool) => tool.name === "app_settings")!;
const run = (args: Record<string, unknown>) => Promise.resolve(settings.run(args, { plan: {} as CrewRunPlan, signal: new AbortController().signal }));

describe("app tools", () => {
  it("asks for every change and nothing else", () => {
    const approval = settings.approval as (args: Record<string, unknown>) => string;
    expect(approval({ action: "set" })).toBe("app-settings");
    for (const action of ["find", "get", "about", "doctor"]) expect(approval({ action })).toBe("never");
  });
  it("finds settings by words, refuses values outside the choices, and answers where things are", async () => {
    expect(await run({ action: "find", query: "sound" })).toContain("notification-sound: off");
    await expect(run({ action: "set", id: "chat-width", value: "huge" })).rejects.toThrow(/narrow, standard, wide/);
    await expect(run({ action: "set", id: "api-key", value: "x" })).rejects.toThrow(/no setting api-key/);
    expect(await run({ action: "about", query: "board" })).toContain("Workspace > Board");
    expect(APP_SETTINGS.map((entry) => entry.id)).toEqual(["theme", "chat-width", "text-size", "show-steps", "language", "notifications", "notification-sound"]);
    expect(APP_GUIDE.every((entry) => !/[\u2013\u2014]/.test(entry.text))).toBe(true);
  });
});
