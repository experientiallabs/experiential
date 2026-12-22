import { expect, it } from "vitest";
import { effortsFor, supportedEffort } from "./model-efforts.js";

it("offers the efforts a model advertises, none for a model that does not reason, and the older three when unstated", () => {
  expect(effortsFor({ reasoningEfforts: ["high", "persistent", "low"] })).toEqual(["low", "high", "persistent"]);
  expect(effortsFor({ reasoning: false })).toEqual([]);
  expect(effortsFor(undefined)).toEqual(["low", "medium", "high"]);
  expect(supportedEffort({ reasoningEfforts: ["low", "high"] }, "persistent")).toBeNull();
  expect(supportedEffort({ reasoningEfforts: ["low", "persistent"] }, "persistent")).toBe("persistent");
  expect(supportedEffort({ reasoning: false }, "high")).toBeNull();
  expect(supportedEffort(undefined, null)).toBeNull();
});
