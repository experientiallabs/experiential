// @vitest-environment happy-dom
import { expect, it } from "vitest";
import { mergeSections, settingsPages, type SettingsSpec } from "./Sectioned.js";

const spec = (id: string, order: number, text: string): SettingsSpec => ({ id, label: id, rows: [], keywords: [id], order, render: () => text });

it("orders sections and folds a feature page into the built-in section of its id", () => {
  const merged = mergeSections([spec("voice", 16, "v"), spec("skills", 18, "launcher"), spec("overview", 0, "o"), spec("skills", 100, "feature")]);
  expect(merged.map((entry) => entry.id)).toEqual(["overview", "voice", "skills"]);
  const skills = merged[2]!;
  expect(skills.keywords).toEqual(["skills", "skills"]);
  expect(skills.order).toBe(18);
});

it("groups sections into pages in each group's order, and gives every section no group names a page of its own", () => {
  const sections = mergeSections([spec("model", 14, "m"), spec("identity", 10, "i"), spec("voice", 16, "v"), spec("api", 80, "a"), spec("overview", 0, "o")]);
  const pages = settingsPages(sections, [
    { id: "page-profile", label: "Profile", sections: ["voice", "identity", "missing"] },
    { id: "page-model", label: "Model", sections: ["model"] },
    { id: "page-empty", label: "Empty", sections: ["nothing"] },
  ]);
  expect(pages.map((page) => [page.id, page.sections.map((section) => section.id)])).toEqual([
    ["page-profile", ["voice", "identity"]], ["page-model", ["model"]], ["overview", ["overview"]], ["api", ["api"]],
  ]);
});
