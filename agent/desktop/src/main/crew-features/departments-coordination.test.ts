import { expect, it } from "vitest";
import type { Coordination, Department } from "../../crew-departments.js";
import { reachProblem } from "./departments-coordination.js";

const dept = (id: string, botIds: string[], chiefId: string | null): Department => ({ id, name: id, color: null, chiefId, botIds, instructions: "", defaults: {}, order: 0 });
const list = [dept("a", ["a1", "a2"], "a1"), dept("b", ["b1", "b2"], "b1"), dept("c", ["c1"], "c1")];
const rule = (mode: Coordination["mode"], links: [string, string][] = []): Coordination => ({ mode, links });

it("lets bots reach each other by the coordination rule", () => {
  expect(reachProblem("a2", "b2", list, rule("all"))).toBeNull();
  expect(reachProblem("a2", "a1", list, rule("none"))).toBeNull();
  expect(reachProblem("a2", "b2", list, rule("none"))).toMatch(/on its own/);
  expect(reachProblem("a1", "b1", list, rule("chiefs"))).toBeNull();
  expect(reachProblem("a2", "b1", list, rule("chiefs"))).toMatch(/department chiefs/);
  expect(reachProblem("a1", "c1", list, rule("chiefs", [["a", "b"]]))).toMatch(/not linked/);
  expect(reachProblem("a2", "a1", list, rule("chief-coordinates"))).toBeNull();
  expect(reachProblem("a1", "a2", list, rule("chief-coordinates"))).toBeNull();
  expect(reachProblem("a2", "b2", list, rule("chief-coordinates"))).toMatch(/only to their department chief/);
  expect(reachProblem("a1", "a1", list, rule("all"))).toMatch(/itself/);
});
