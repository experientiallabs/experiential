import { expect, it } from "vitest";
import { familyName, modelFamilies, modelFamily, visibleModels } from "./model-families.js";

it("families come from the served model, and a hidden family never hides the model in use", () => {
  const models = [{ id: "gpt-5.6-luna" }, { id: "claude-fable-5.1" }, { id: "qwen3.8-27b" }, { id: "experiential-small", resolvesTo: { id: "qwen3.8-27b" } }, { id: "openai/gpt-4o" }];
  expect(models.map(modelFamily)).toEqual(["gpt", "claude", "qwen", "qwen", "gpt"]);
  expect(modelFamilies(models)).toEqual(["claude", "gpt", "qwen"]);
  expect(familyName("gpt")).toBe("GPT");
  expect(familyName("acme")).toBe("Acme");
  expect(visibleModels(models, "qwen3.8-27b", new Set(["qwen"])).map((model) => model.id)).toEqual(["gpt-5.6-luna", "claude-fable-5.1", "qwen3.8-27b", "openai/gpt-4o"]);
});
