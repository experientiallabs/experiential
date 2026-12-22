import { describe, expect, it, vi } from "vitest";
import type { CrewBot, CrewChannel, CrewRoster } from "../../shared.js";
import type { CrewFeatureContext, CrewRunPlan } from "../crew-features/types.js";
import type { RoomEngine } from "./rooms.js";
import { newestRun, projectFolder, teamTools } from "./team-tools.js";
import { botFields } from "../../crew-bot.fixture.js";

const id = (n: number) => `00000000-0000-4000-8000-${String(n).padStart(12, "0")}`;
const bot = (n: number, name: string): CrewBot => ({ id: id(n), name, role: "Role", personality: "", model: "m", color: "green", avatar: { kind: "initial" },
  pinned: false, hidden: false, unread: false, conversationId: id(100 + n), createdAt: 0, ...botFields(), extensions: {} });

function setup() {
  const ada = bot(1, "Ada"), ben = bot(2, "Ben"), cy = bot(3, "Cy");
  const channel: CrewChannel = { id: id(10), name: "Room", leadId: ada.id, memberIds: [ben.id, cy.id], instructions: "", folder: { kind: "private" }, responder: "lead",
    pinned: false, unread: false, conversationId: id(20), createdAt: 0, ...botFields(), extensions: {} };
  const roster: CrewRoster = { bots: [ada, ben, cy], channels: [channel] };
  const engine = { wake: vi.fn(async () => {}), pending: vi.fn(() => [{ botId: cy.id, fromId: ada.id, task: "check" }]),
    runs: vi.fn(async () => ({ r: { origin: "post", botId: ben.id, fromId: ada.id, brief: "draft", ended: "complete" } })) } as unknown as RoomEngine;
  const ctx = { roster: () => roster, model: (model: string) => model === "m" ? { id: "m", vision: true } : model === "experiential-small" ? { id: model, vision: false } : undefined, saveBot: vi.fn(async (_id: string | null, draft: Partial<CrewBot>) => ({ ...ada, ...draft, id: id(9) })) } as unknown as CrewFeatureContext;
  const plan: CrewRunPlan = { chat: { kind: "channel", id: channel.id }, conversationId: channel.conversationId, prompt: "", speaker: ada, channel, teammates: [ben, cy] };
  const tools = new Map(teamTools(plan, ctx, engine).map((tool) => [tool.name, tool]));
  const run = (name: string, args: Record<string, unknown>) => tools.get(name)!.run(args, { plan, signal: new AbortController().signal });
  return { tools, run, engine, ctx, ben, cy };
}

describe("team tools", () => {
  it("hands work to members one at a time and reports it", async () => {
    const team = setup();
    expect(await team.run("coordinate_bots", { assignments: [{ bot: "Ben", task: "draft" }, { bot: "@cy", task: "check" }] }))
      .toBe("These run one at a time in this channel, not in parallel: Ben (1 of 2, next), Cy (2 of 2).");
    expect(team.engine.wake).toHaveBeenCalledWith(id(10), [id(2), id(3)], id(1), "draft\ncheck", id(20), { [id(2)]: "draft", [id(3)]: "check" });
    await expect(team.run("coordinate_bots", { assignments: [{ bot: "Zed", task: "x" }] })).rejects.toThrow(/^Couldn't reach Zed/);
    expect(await team.run("coordination_status", {})).toBe("- Ben: done, task: draft\n- Cy: waiting its turn, task: check");
  });
  it("gives a lead create_bot and manage_room, and applies a reviewed model proposal", async () => {
    const team = setup();
    expect([...team.tools.keys()]).toEqual(expect.arrayContaining(["create_bot", "manage_room", "start_thread", "list_threads", "post_to_thread", "retry_thread"]));
    // The catalog says the new model cannot see pictures: the result says so, for the bot to tell the person.
    expect(await team.run("propose_model", { model_selection: "experiential-small", reason: "cheaper", for_bot_id: "Ben" })).toBe("Ben now runs on experiential-small. Note: experiential-small cannot see pictures, which m could. Tell the person.");
    expect(team.ctx.saveBot).toHaveBeenCalledWith(id(2), expect.objectContaining({ model: "experiential-small", name: "Ben" }), { by: id(1), via: "tool" });
  });
  it("lets a new bot work only in a project folder the person already chose", () => {
    const roster = { bots: [{ settings: { folder: { kind: "project", path: "/work/site" } } }], channels: [{ folder: { kind: "private" } }] } as unknown as CrewRoster;
    expect(projectFolder(roster, "/work/site/")).toEqual({ kind: "project", path: "/work/site" });
    expect(() => projectFolder(roster, "/etc")).toThrow(/Use a folder the person already gave a bot or channel: \/work\/site/);
    expect(() => projectFolder({ bots: [], channels: [] } as unknown as CrewRoster, "/work")).toThrow(/no bot or channel a project folder/);
  });
  it("judges retry_thread by the newest run, by start time", async () => {
    const failed = { origin: "user", botId: id(2), ended: "error", startedAt: 1 } as const;
    const retried = { origin: "mention", botId: id(2), ended: "complete", startedAt: 2 } as const;
    expect(newestRun([retried, failed])).toBe(retried);
    expect(newestRun([failed, { ...retried, startedAt: undefined }])).toBe(failed);
    // The lead's own turn, still running in the thread, is not the thread's last turn.
    expect(newestRun([retried, { origin: "user", botId: id(1), startedAt: 3 }])).toBe(retried);
    const team = setup();
    vi.mocked(team.engine.runs).mockResolvedValueOnce({ b: retried, a: failed });
    await expect(team.run("retry_thread", { thread_id: id(30) })).rejects.toThrow("That thread's last turn did not fail.");
    vi.mocked(team.engine.runs).mockResolvedValueOnce({ a: failed });
    expect(await team.run("retry_thread", { thread_id: id(30) })).toBe("Retrying it.");
  });
});
