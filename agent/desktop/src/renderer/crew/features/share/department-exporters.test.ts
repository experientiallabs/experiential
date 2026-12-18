import { describe, expect, it, vi } from "vitest";
import type { CrewBot, CrewChannel } from "../../../../shared.js";
import type { Department } from "../../../../crew-departments.js";
import { botFields } from "../../../../crew-bot.fixture.js";

vi.mock("../../view.js", () => ({ crewFeature: () => ({}) }));
vi.mock("./store.js", () => ({ openShare: () => {} }));
const { departmentExportTarget } = await import("./department-exporters.js");
const { templateExporters } = await import("../departments/templates.js");

const bot = (id: string): CrewBot => ({ id, name: id, role: "", personality: "", model: "m", color: "green", avatar: { kind: "initial" }, pinned: false, hidden: false, unread: false, conversationId: `c-${id}`, createdAt: 0, ...botFields(), extensions: {} });
const channel = (id: string, leadId: string, memberIds: string[]): CrewChannel => ({ id, name: id, leadId, memberIds, instructions: "", folder: { kind: "private" }, responder: "lead", pinned: false, unread: false, conversationId: `c-${id}`, createdAt: 0, ...botFields(), extensions: {} });
const department: Department = { id: "d", name: "Research", color: null, chiefId: "a", botIds: ["a", "b", "gone"], instructions: "", defaults: {} as Department["defaults"], order: 0 };

describe("department templates as Crew files", () => {
  it("takes the department's bots and the channels made only of them", () => {
    const roster = { bots: ["a", "b", "c"].map(bot), channels: [channel("own", "a", ["b"]), channel("mixed", "a", ["c"]), channel("other", "c", ["b"])] };
    expect(departmentExportTarget(department, roster)).toEqual({ kind: "team", name: "Research", botIds: ["a", "b"], channelIds: ["own"] });
  });
  it("is the default exporter, ahead of the JSON file", () => {
    expect(templateExporters.entries().map((entry) => entry.id)).toEqual(["crew-file", "crew-gallery", "file"]);
    expect(templateExporters.entries()[0]!.label).toBe("Save a Crew file");
  });
});
