// @vitest-environment happy-dom
import { expect, it } from "vitest";
import { mergeSections, type SettingsSpec } from "./Sectioned.js";

const spec = (id: string, order: number, text: string): SettingsSpec => ({ id, label: id, rows: [], keywords: [id], order, render: () => text });

it("orders sections and folds a feature page into the built-in section of its id", () => {
  const merged = mergeSections([spec("voice", 16, "v"), spec("skills", 18, "launcher"), spec("overview", 0, "o"), spec("skills", 100, "feature")]);
  expect(merged.map((entry) => entry.id)).toEqual(["overview", "voice", "skills"]);
  const skills = merged[2]!;
  expect(skills.keywords).toEqual(["skills", "skills"]);
  expect(skills.order).toBe(18);
});
