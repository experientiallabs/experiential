import { expect, it } from "vitest";
import { departmentTemplate, pausedBotIds, type Department } from "./crew-departments.js";
import type { CrewBot } from "./crew-types.js";

const department: Department = { id: "d", name: "Research", color: "blue", chiefId: "b2", botIds: ["b2", "b1"], instructions: "Cite sources.", defaults: { model: "m" }, order: 0, paused: true };
const bot = (id: string, name: string) => ({ id, name, role: "R", personality: "P", model: "m", color: "green", conversationId: "c", extensions: { x: 1 } }) as unknown as CrewBot;

it("makes a template without ids or conversations, in the department's order", () => {
  const template = departmentTemplate(department, [bot("b1", "Orin"), bot("b2", "Nova")]);
  expect(template).toEqual({ kind: "crew-department-template", version: 1, name: "Research", color: "blue", instructions: "Cite sources.", defaults: { model: "m" },
    bots: [{ name: "Nova", role: "R", personality: "P", model: "m", color: "green", chief: true }, { name: "Orin", role: "R", personality: "P", model: "m", color: "green", chief: false }] });
  expect(JSON.stringify(template)).not.toContain("conversationId");
  expect([...pausedBotIds([department])]).toEqual(["b2", "b1"]);
});
