import { describe, expect, it } from "vitest";
import { defaultModel, mapModel } from "./model-map.js";

const models = ["experiential-small", "experiential-medium", "experiential-large", "claude-fable-5.1", "claude-opus-5-5", "gpt-6-astra", "gemini-3.1-pro"].map((id) => ({ id }));

describe("model mapping", () => {
  it("keeps an id we serve, maps tiers and families, else the default", () => {
    expect(mapModel("gpt-6-astra", models)).toBe("gpt-6-astra");
    expect(mapModel("opus", models)).toBe("experiential-large");
    expect(mapModel("haiku", models)).toBe("experiential-small");
    expect(mapModel("claude-opus-5-1-20261001", models)).toBe("claude-opus-5-5");
    expect(mapModel("openai/gpt-6-astra#high", models)).toBe("gpt-6-astra");
    expect(mapModel("anthropic/claude-sonnet-5", models)).toBe("experiential-medium");
    expect(mapModel("gemini-3.1-pro", models)).toBe("gemini-3.1-pro");
    expect(mapModel("inherit", models)).toBe("experiential-large");
    expect(mapModel("some-local-model", models)).toBe("experiential-large");
    expect(mapModel(undefined, [])).toBe("");
    expect(defaultModel([{ id: "x" }])).toBe("x");
  });
});
