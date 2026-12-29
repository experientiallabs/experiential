import { describe, expect, it } from "vitest";
import { pageOf, settingsPages } from "./settings-pages.js";

const sections = [
  { id: "general", label: "General", advanced: false },
  { id: "connectors", label: "Connectors", advanced: false },
  { id: "about", label: "About", advanced: true },
];

describe("settings pages", () => {
  it("gives every section its own entry", () => {
    const pages = settingsPages(sections);
    expect(pages.map((page) => [page.id, page.parts, page.advanced])).toEqual([["general", ["general"], false], ["connectors", ["connectors"], false], ["about", ["about"], true]]);
    expect(pageOf(pages, "connectors")?.label).toBe("Connectors");
    expect(pageOf(pages, "nothing")).toBeUndefined();
  });
});
