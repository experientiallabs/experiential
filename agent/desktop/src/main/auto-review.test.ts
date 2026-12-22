import { expect, it } from "vitest";
import { verdictOf } from "./auto-review.js";

it("reads the review's answer, and anything unclear asks", () => {
  expect(verdictOf('{"decision":"allow","reason":"Runs its tests."}')).toEqual({ allow: true, reason: "Runs its tests." });
  expect(verdictOf('```json\n{"decision":"ask","reason":"It reaches the network."}\n```')).toEqual({ allow: false, reason: "It reaches the network." });
  expect(verdictOf("Sure, go ahead").allow).toBe(false);
  expect(verdictOf('{"decision":"ALLOW"}')).toEqual({ allow: false, reason: "The review gave no reason." });
});
