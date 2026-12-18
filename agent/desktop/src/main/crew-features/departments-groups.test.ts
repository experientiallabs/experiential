import { expect, it } from "vitest";
import type { CrewBot } from "../../shared.js";
import type { Department } from "../../crew-departments.js";
import { chiefTeamOf, groupBots } from "./departments-groups.js";

const dept = (id: string, botIds: string[], chiefId: string | null): Department => ({ id, name: id, color: null, chiefId, botIds, instructions: "", defaults: {}, order: 0 });

it("puts a department's chief first, and Everyone holds each department's chief (else first bot) then bots in none", () => {
  const list = [dept("a", ["a1", "a2"], "a2"), dept("b", ["b1", "b2"], null)];
  expect(groupBots("a", list, [])).toEqual(["a2", "a1"]);
  expect(groupBots("everyone", list, ["a1", "a2", "b1", "b2", "x"])).toEqual(["a2", "b1", "x"]);
  expect(groupBots("gone", list, [])).toEqual([]);
  expect(groupBots("everyone", [dept("a", ["a1", "a2"], null)], ["a1", "a2"])).toEqual(["a1", "a2"]);
});

it("gives the crew's Chief of Staff each department's chief, its own department and the bots in none", () => {
  const bot = (id: string) => ({ id, name: id }) as CrewBot;
  const others = ["a1", "a2", "b1", "b2", "c1", "x"].map(bot);
  const list = [dept("a", ["a1", "a2"], "a2"), dept("b", ["b1", "b2"], null), dept("c", ["cos", "c1"], null), { ...dept("p", ["p1"], "p1"), paused: true }];
  const team = chiefTeamOf(bot("cos"), others, list)!;
  expect(team.teammates.map((entry) => entry.id)).toEqual(["a2", "b1", "c1", "x"]);
  expect(team.departments).toEqual({ a2: { name: "a", chief: true }, b1: { name: "b", chief: false }, c1: { name: "c", chief: false } });
  expect(chiefTeamOf(bot("cos"), others, [])).toBeNull();
  expect(chiefTeamOf(bot("cos"), others, [dept("e", ["gone"], null)])).toBeNull();
});
