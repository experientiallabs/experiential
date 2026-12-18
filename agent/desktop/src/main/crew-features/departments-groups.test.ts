import { expect, it } from "vitest";
import type { Department } from "../../crew-departments.js";
import { groupBots } from "./departments-groups.js";

const dept = (id: string, botIds: string[], chiefId: string | null): Department => ({ id, name: id, color: null, chiefId, botIds, instructions: "", defaults: {}, order: 0 });

it("puts a department's chief first, and Everyone holds each department's chief (else first bot) then bots in none", () => {
  const list = [dept("a", ["a1", "a2"], "a2"), dept("b", ["b1", "b2"], null)];
  expect(groupBots("a", list, [])).toEqual(["a2", "a1"]);
  expect(groupBots("everyone", list, ["a1", "a2", "b1", "b2", "x"])).toEqual(["a2", "b1", "x"]);
  expect(groupBots("gone", list, [])).toEqual([]);
  expect(groupBots("everyone", [dept("a", ["a1", "a2"], null)], ["a1", "a2"])).toEqual(["a1", "a2"]);
});
