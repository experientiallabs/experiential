import { afterEach, describe, expect, it } from "vitest";
import { startFakeCloudAgents, type FakeCloudAgents } from "../../../../src/testing/fake-cloud-agents.js";
import type { CrewBot, CrewRoster, Turn } from "../../shared.js";
import { CloudSessions, setCloudSessions } from "../cloud-sessions.js";
import type { CrewRunPlan } from "./types.js";
import { ASK_TOOL, askableCloudBots, cloud, conversationText, linkOf } from "./cloud.js";

const turn = (id: string, prompt: string, answer: string): Turn => ({ id, index: 0, events: [
  { seq: 1, ts: 1, type: "run_start", runId: id, model: "m", prompt, attachments: [], restored: false },
  { seq: 2, ts: 2, type: "text", delta: answer },
] });

describe("Crew cloud bots", () => {
  it("reads a bot's link only when it names an agent", () => {
    expect(linkOf({ extensions: { cloud: { agentId: "a1" } } })).toEqual({ agentId: "a1" });
    expect(linkOf({ extensions: { cloud: { agentId: "" } } })).toBeNull();
    expect(linkOf({ extensions: {} })).toBeNull();
  });
  it("carries the recent conversation, newest kept within the limit", () => {
    const turns = [turn("1", "old question", "old answer"), turn("2", "new question", "new answer")];
    expect(conversationText(turns, "Nova", "Me")).toBe("Me: old question\n\nNova: old answer\n\nMe: new question\n\nNova: new answer");
    expect(conversationText(turns, "Nova", "Me", 40)).toBe("Me: new question\n\nNova: new answer");
  });
});

describe("Crew cloud bots run in the cloud", () => {
  const fakeBot = (id: string, name: string, cloudId?: string) => ({ id, name, archivedAt: null, paused: false, extensions: cloudId ? { cloud: { agentId: cloudId } } : {} }) as unknown as CrewBot;
  const roster = (bots: CrewBot[]) => ({ bots, channels: [] }) as unknown as CrewRoster;
  let fake: FakeCloudAgents | undefined;
  afterEach(async () => { setCloudSessions(null); await fake?.close(); fake = undefined; });

  async function cloudHost() {
    fake = await startFakeCloudAgents();
    const sessions = new CloudSessions({ gateway: async () => ({ kind: "hosted", baseUrl: `${fake!.origin}/v1`, apiKey: "xpl_member" }), emit: () => {}, env: {}, platformUrl: "https://platform.test", backoffMs: 10 });
    setCloudSessions(sessions);
    const made = await sessions.api().create({ name: "Owl", model: "claude-fable-5.1" });
    if (!made.ok) throw new Error(made.error.message);
    return made.value.agent.agentId;
  }

  it("lists the cloud bots another bot may ask, never itself", () => {
    const nova = fakeBot("n", "Nova"), owl = fakeBot("o", "Owl", "a1");
    expect(askableCloudBots(roster([nova, owl]), "n").map((entry) => entry.agentId)).toEqual(["a1"]);
    expect(askableCloudBots(roster([nova, owl]), "o")).toEqual([]);
  });

  it("sends a cloud bot's message to its cloud machine instead of running it here", async () => {
    const agentId = await cloudHost();
    const owl = fakeBot("o", "Owl", agentId);
    const plan = { chat: { kind: "bot", id: "o" }, conversationId: "c", prompt: "Morning digest", speaker: owl, teammates: [] } as unknown as CrewRunPlan;
    expect(await cloud.holdSend!(plan, {} as never)).toBe(true);
    expect(fake!.requests.find((request) => request.method === "POST" && request.path.endsWith("/runs"))?.body).toEqual({ prompt: "Morning digest" });
    expect(await cloud.holdSend!({ ...plan, speaker: fakeBot("n", "Nova") }, {} as never)).toBe(false);
    await expect(cloud.holdSend!({ ...plan, channel: { id: "ch" } } as unknown as CrewRunPlan, {} as never)).rejects.toThrow(/cannot answer in a channel/);
  });

  it("gives other bots a tool that runs the cloud bot's turn in the cloud and returns its answer", async () => {
    const agentId = await cloudHost();
    const nova = fakeBot("n", "Nova"), owl = fakeBot("o", "Owl", agentId);
    const ctx = { roster: () => roster([nova, owl]) } as never;
    const plan = { speaker: nova } as unknown as CrewRunPlan;
    const tools = await cloud.tools!(plan, ctx);
    const tool = tools.find((entry) => entry.name === ASK_TOOL)!;
    expect(tool.description).toContain("Owl");
    const answer = await tool.run({ bot: "owl", message: "check the build" }, { plan, signal: new AbortController().signal });
    expect(answer).toBe("Done: Nova asks: check the build");
    await expect(Promise.resolve(tool.run({ bot: "Lin", message: "x" }, { plan, signal: new AbortController().signal }))).rejects.toThrow(/No cloud teammate is called "Lin"/);
    expect(await cloud.tools!({ speaker: owl } as unknown as CrewRunPlan, { roster: () => roster([owl]) } as never)).toEqual([]);
  }, 15_000);
});
