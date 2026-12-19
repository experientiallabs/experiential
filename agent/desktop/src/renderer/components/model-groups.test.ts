import { describe, expect, it } from "vitest";
import type { DesktopModel } from "../../shared.js";
import { modelLabel, pickerGroups } from "./model-groups.js";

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
      ["Current", ["experiential-large"], 0], ["Promotional", ["sample-coder:free"], 1], ["Models", ["sample-coder"], 2],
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
