import { describe, expect, it } from "vitest";
import type { DesktopModel } from "../../shared.js";
import { distinctModels, modelLabel, pickerGroups } from "./model-groups.js";

const models = [
  { id: "sample-coder" },
  { id: "sample-coder:free", promotion: "Free" },
  { id: "experiential-large", resolvesTo: { id: "glm-5.3", name: "GLM 5.3" } },
] as DesktopModel[];
const labels = (rows: readonly DesktopModel[]) => rows.map((row) => row.id);

describe("pickerGroups", () => {
  it("pins the model in use first, in its own group, and never repeats it", () => {
    const { groups, ordered } = pickerGroups(models, "experiential-large", "", false);
    expect(groups.map((group) => [group.label, labels(group.rows), group.start])).toEqual([
      ["current", ["experiential-large"], 0], ["promotional", ["sample-coder:free"], 1], ["all", ["sample-coder"], 2],
    ]);
    expect(labels(ordered)).toEqual(["experiential-large", "sample-coder:free", "sample-coder"]);
    expect(modelLabel(ordered[0]!)).toBe("GLM 5.3");
  });
  it("keeps the current model while searching only when it matches", () => {
    expect(labels(pickerGroups(models, "experiential-large", "glm", false).ordered)).toEqual(["experiential-large"]);
    expect(labels(pickerGroups(models, "experiential-large", "coder", false).ordered)).toEqual(["sample-coder:free", "sample-coder"]);
  });
  it("applies the promotional filter to the current model too", () => {
    expect(labels(pickerGroups(models, "sample-coder", "", true).ordered)).toEqual(["sample-coder:free"]);
    expect(labels(pickerGroups(models, "sample-coder:free", "", true).groups[0]!.rows)).toEqual(["sample-coder:free"]);
  });
  it("has no current group when the value is not in the catalog", () => {
    const { groups } = pickerGroups(models, "gone", "", false);
    expect(groups[0]!.rows).toEqual([]);
  });
});

describe("distinctModels", () => {
  const catalog = [
    { id: "experiential-large", resolvesTo: { id: "gpt-6-sol", name: "GPT-6 Sol" } },
    { id: "gpt-6-sol", name: "GPT-6 Sol", contextWindow: 400000, prices: { input: 2_000_000_000, output: 8_000_000_000 } },
    { id: "experiential-small", resolvesTo: { id: "gemini-3.8-flash", name: "Gemini 3.8 Flash" }, contextWindow: 1000000 },
  ] as DesktopModel[];
  it("lists each real model once, the default alias folded in as a role", () => {
    const rows = distinctModels(catalog, "");
    expect(rows.map((row) => [row.id, modelLabel(row), row.roles])).toEqual([
      ["gpt-6-sol", "GPT-6 Sol", ["large"]], ["experiential-small", "Gemini 3.8 Flash", ["small"]],
    ]);
    expect(rows[0]!.aliases).toEqual(["experiential-large"]);
  });
  it("keeps an alias the person chose as the row's id, with the real model's price and context", () => {
    const [row] = distinctModels(catalog, "experiential-large");
    expect(row).toMatchObject({ id: "experiential-large", contextWindow: 400000, prices: { input: 2_000_000_000 }, roles: ["large"] });
  });
  it("finds a model by the id of an alias that serves it", () => {
    expect(labels(pickerGroups(catalog, "", "experiential-large", false).ordered)).toEqual(["gpt-6-sol"]);
  });
});
