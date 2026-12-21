import { expect, test } from "vitest";

import { schemaProblem } from "./connector-schema.js";

const labels = {
  type: "object",
  properties: {
    labels: { type: "object", patternProperties: { "^[a-z]+$": { type: "string" } }, additionalProperties: false },
  },
};

test("pattern properties admit matching keys before additional keys are rejected", () => {
  expect(schemaProblem({ labels: { team: "core" } }, labels)).toBeNull();
  expect(schemaProblem({ labels: { team: 3 } }, labels)).toBe("labels.team should be string, not integer");
  expect(schemaProblem({ labels: { Team: "core" } }, labels)).toBe("labels.Team is not a parameter of this tool");
});

test("a key matching both a property and a pattern must satisfy both", () => {
  const schema = { type: "object", properties: { name: { type: "string" } }, patternProperties: { "^n": { minLength: 3 } }, additionalProperties: false };
  expect(schemaProblem({ name: "abc" }, schema)).toBeNull();
  expect(schemaProblem({ name: "ab" }, schema)).toBe("name should have at least 3 characters");
});

test("an invalid pattern in a server schema neither throws nor rejects the call", () => {
  const schema = { type: "object", patternProperties: { "([a-z": { type: "string" } }, additionalProperties: false };
  expect(() => schemaProblem({ anything: 1 }, schema)).not.toThrow();
  expect(schemaProblem({ anything: 1 }, schema)).toBeNull();
});

test("a server pattern that backtracks without end never stalls the app: it counts as matching", () => {
  const schema = { type: "object", patternProperties: { "^(a+)+$": { type: "string" } }, additionalProperties: false };
  const key = `${"a".repeat(31)}!`;
  const started = performance.now();
  expect(schemaProblem({ [key]: 1 }, schema)).toBeNull();
  expect(performance.now() - started).toBeLessThan(1_000);
  // The pattern is not tried again: a second call answers at once.
  const again = performance.now();
  expect(schemaProblem({ [key]: 1 }, schema)).toBeNull();
  expect(performance.now() - again).toBeLessThan(20);
});
