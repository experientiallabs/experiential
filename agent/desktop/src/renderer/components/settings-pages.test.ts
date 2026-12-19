import { describe, expect, it } from "vitest";
import { pageOf, settingsPages } from "./settings-pages.js";

const sections = [
  { id: "general", label: "General", advanced: false },
  { id: "crew-language", label: "Language", advanced: false },
  { id: "crew-diagnostics", label: "Diagnostics", advanced: true },
  { id: "crew-new", label: "New feature", advanced: false },
];

describe("settings pages", () => {
  it("gives every section its own entry without a layout", () => {
    expect(settingsPages(sections).map((page) => page.parts)).toEqual([["general"], ["crew-language"], ["crew-diagnostics"], ["crew-new"]]);
  });
  it("stacks the named sections, drops missing ones, and keeps unplaced sections reachable", () => {
    const pages = settingsPages(sections, [
      { id: "page:general", label: "General", group: "App", parts: ["general", "crew-language", "crew-gone"] },
      { id: "page:advanced", label: "Advanced", group: "Advanced", parts: ["crew-diagnostics"] },
      { id: "page:empty", label: "Empty", parts: ["crew-gone"] },
    ]);
    expect(pages[0]!.continues).toEqual([]);
    expect(pages.map((page) => [page.id, page.parts, page.advanced])).toEqual([
      ["page:general", ["general", "crew-language"], false],
      ["page:advanced", ["crew-diagnostics"], true],
      ["crew-new", ["crew-new"], false],
    ]);
    expect(pageOf(pages, "crew-language")?.id).toBe("page:general");
    expect(pageOf(pages, "page:advanced")?.parts).toEqual(["crew-diagnostics"]);
    expect(pageOf(pages, "nothing")).toBeUndefined();
  });
});
