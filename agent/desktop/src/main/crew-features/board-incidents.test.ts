import { expect, it } from "vitest";
import type { Department } from "../../crew-departments.js";
import type { CrewBot, CrewRoster } from "../../shared.js";
import { translate } from "../../renderer/crew/locales/index.js";
import type { Problem } from "./board-problems.js";
import { incidentNotice } from "./board-incidents.js";

const bot = (id: string, name: string) => ({ id, name, conversationId: `conv-${id}`, extensions: {} }) as unknown as CrewBot;
const roster: CrewRoster = { bots: [bot("chief", "Ada"), bot("member", "Orin"), bot("loner", "Wren")], channels: [] };
const department = (chiefId: string | null): Department => ({ id: "d", name: "Ops", color: null, chiefId, botIds: ["chief", "member"], instructions: "", defaults: {}, order: 0 }) as Department;
const problem = (botId: string, kind: Problem["kind"], muted = false): Problem => ({
  id: "p", chat: { kind: "bot", id: botId }, conversationId: `conv-${botId}`, botId, kind, error: "No activity for 20 minutes; it is still running.",
  lastRequest: "", lastReply: "", runId: "r", count: 1, firstAt: 0, lastAt: 0, recent: [], retries: 0, muted, status: "open", reportTo: null, reportedAt: null,
}) as Problem;
const t = (key: string, vars?: Record<string, string>) => translate("en", key, vars);

it("tells the person when a Chief, or a bot without one, stalls", () => {
  expect(incidentNotice(problem("chief", "stalled"), roster, [department("chief")], t)).toEqual({ kind: "failed", chat: { kind: "bot", id: "chief" }, title: "Ada hit a problem", body: "No activity for 20 minutes; it is still running." });
  expect(incidentNotice(problem("member", "stalled"), roster, [department(null)], t)?.title).toBe("Orin hit a problem");
  expect(incidentNotice(problem("loner", "start"), roster, [department("chief")], t)?.title).toBe("Wren hit a problem");
});

it("leaves a bot under a Chief to its Chief, and never repeats the run-end notice or a muted problem", () => {
  expect(incidentNotice(problem("member", "stalled"), roster, [department("chief")], t)).toBeNull();
  expect(incidentNotice(problem("loner", "failed"), roster, [], t)).toBeNull();
  expect(incidentNotice(problem("loner", "stalled", true), roster, [], t)).toBeNull();
});
