import { describe, expect, it } from "vitest";
import { isSettingsSection, matchSettings, settingsSectionIds, settingsSections } from "./sections.js";

describe("settings search", () => {
  it("lists every section in order for an empty query", () => {
    expect(matchSettings("  ").map((match) => match.id)).toEqual([...settingsSectionIds]);
  });

  it("puts an exact label first", () => {
    // "model" is the Model section's label and also a row of it; "Backup models" matches too.
    expect(matchSettings("model")[0]?.id).toBe("model");
  });

  it("matches rows and reports which", () => {
    const [match] = matchSettings("parallel");
    expect(match).toEqual({ id: "limits", label: "Limits", rows: ["Parallel threads"] });
  });

  it("matches keywords without listing rows", () => {
    const matches = matchSettings("fallback");
    expect(matches.map((match) => match.id)).toEqual(["model"]);
    expect(matches[0]?.rows).toEqual([]);
  });

  it("needs every word to match", () => {
    expect(matchSettings("reply style").map((match) => match.id)).toEqual(["instructions"]);
    expect(matchSettings("reply zebra")).toEqual([]);
  });

  it("is case-insensitive", () => {
    expect(matchSettings("AVATAR").map((match) => match.id)).toEqual(["identity"]);
  });

  it("ranks a label containing the query above a keyword match", () => {
    expect(matchSettings("folder").map((match) => match.id)).toEqual(["folder"]);
    expect(matchSettings("every").map((match) => match.id)[0]).toBe("every-bot");
  });

  it("finds the new rows", () => {
    expect(matchSettings("chief")[0]).toEqual({ id: "permissions", label: "Permissions", rows: ["Chief of Staff"] });
    expect(matchSettings("cache warm")[0]?.id).toBe("model");
    expect(matchSettings("checked by")[0]).toEqual({ id: "check", label: "Check before done", rows: ["Checked by"] });
    expect(matchSettings("setup")[0]?.id).toBe("overview");
    expect(matchSettings("standing")[0]?.rows).toEqual(["Standing instructions"]);
  });

  it("knows its section ids", () => {
    expect(settingsSections.map((section) => section.id)).toEqual([...settingsSectionIds]);
    expect(isSettingsSection("limits")).toBe(true);
    expect(isSettingsSection("vault")).toBe(false);
    expect(isSettingsSection(undefined)).toBe(false);
  });
});
