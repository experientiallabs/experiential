import { randomUUID } from "node:crypto";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { connect } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { ActiveRun, ConnectorSelection, Conversation, SkillDraft, Turn } from "../../shared.js";
import { CrewRosterStore, type CrewHost } from "../crew.js";
import { CrewFeatureHost } from "../crew-features/host.js";
import type { CrewAppServices } from "../crew-features/services.js";
import { closeShareControl, share, type ShareApi } from "../crew-features/share.js";
import type { RunListener } from "../service.js";
import { parseCrewFile } from "./share-format.js";
import { testServices } from "../crew-features/services.js";

let root: string;
let conversations: Map<string, Conversation>;
let skills: Map<string, SkillDraft[]>;
let histories: Map<string, Turn[]>;
let active: ActiveRun[];
let listeners: RunListener[];
let handlers: Map<string, (...args: unknown[]) => unknown>;
let store: CrewRosterStore;
let saveTo: string | null;
let github_calls: { connector: string; tool: string; args: Record<string, unknown> }[] = [];
let opened: string[] = [];
let githubReply: (tool: string, args: Record<string, unknown>) => string = () => "ok";
const github: ConnectorSelection = { id: "github", connectionId: "a1b2c3d4-0000-4000-8000-000000000001" };

const api = new Proxy({}, { get: (_t, name: string) => (...args: unknown[]) => handlers.get(`desktop:crew-share:${name}`)!(...args) }) as ShareApi;

/** Ends the run the last send started with a reply, as the runner would. */
function reply(conversationId: string, text: string, extra: Turn["events"] = []) {
  const conversation = conversations.get(conversationId)!;
  const runId = conversation.runs.at(-1)!;
  histories.set(conversationId, [...histories.get(conversationId) ?? [], { id: runId, index: conversation.runs.length - 1, events: [
    { seq: 1, ts: 1, type: "run_start", runId, model: "m", prompt: "p", attachments: [], restored: false },
    { seq: 2, ts: 2, type: "text", delta: text }, ...extra,
    { seq: 8, ts: 8, type: "turn", model: "m", inputTokens: 1, cachedInputTokens: 0, outputTokens: 1, costUsd: 0.02, durationMs: 5, stopReason: "stop" },
    { seq: 9, ts: 9, type: "run_end", status: "complete", turns: 1, costUsd: 0.02, durationMs: 5 },
  ] }]);
  active = active.filter((run) => run.runId !== runId);
  for (const listener of listeners) listener.ended?.({ conversationId, runId, status: "complete" });
}

beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), "crs-"));
  conversations = new Map(); skills = new Map(); histories = new Map(); active = []; listeners = []; handlers = new Map(); saveTo = null;
  const host: CrewHost = {
    store: {
      newConversation: async (_project, connectors = []) => {
        const conversation: Conversation = { id: randomUUID(), title: "New conversation", workspace: root, updatedAt: 0, runs: [], connectors, temporary: true };
        conversations.set(conversation.id, conversation);
        return conversation;
      },
      get: (id) => { const found = conversations.get(id); if (!found) throw new Error("Unknown conversation or turn."); return found; },
      save: async () => {},
      setConnectors: async (id, connectors) => { const updated = { ...conversations.get(id)!, connectors }; conversations.set(id, updated); return updated; },
    },
    send: vi.fn(async (target: string) => {
      const conversation = conversations.get(target)!;
      const runId = randomUUID();
      conversation.runs.push(runId);
      active.push({ conversationId: target, runId });
      return conversation;
    }),
    deleteConversation: async (id) => { conversations.delete(id); },
    connectedAccounts: async () => [github],
    confirm: async () => true,
  };
  store = new CrewRosterStore(join(root, "crew"), host);
  await store.load();
  const services: CrewAppServices = testServices({
    version: "9.9.9", roster: store, conversation: (id) => host.store.get(id),
    skills: {
      list: async (id) => (skills.get(id ?? "") ?? []).map((skill) => ({ name: skill.name, scope: "chat" as const, description: skill.description })),
      read: async (id, ref) => skills.get(id ?? "")!.find((skill) => skill.name === ref.name)!,
      add: async (id, draft) => { skills.set(id, [...skills.get(id) ?? [], draft]); },
      remove: async (id, name) => { skills.set(id, (skills.get(id) ?? []).filter((skill) => skill.name !== name)); },
    },
    connectors: async () => [{ id: "github", name: "GitHub", kind: "github", description: "", configured: true, connectionId: github.connectionId }],
    models: async () => [{ id: "experiential-large" }, { id: "experiential-small" }] as never,
    history: async (id) => histories.get(id) ?? [], activeRuns: () => active, approvals: () => [], workingDirectory: async () => root,
    stop: async (id) => { active = active.filter((run) => run.conversationId !== id); },
    listen: (listener) => { listeners.push(listener); },
    dialogs: { open: async () => null, save: async () => saveTo },
    accountUsage: async () => { throw new Error("No account usage in this test."); },
    encryption: { available: async () => true, encrypt: async (value: string) => Buffer.from(value), decrypt: async (value: Buffer) => value.toString() },
    addCustomServer: async () => { throw new Error("Not used in these tests."); },
    callConnectorTool: async (connector, tool, args) => { github_calls.push({ connector, tool, args }); return githubReply(tool, args); },
    openGitHub: async (url) => { opened.push(url); },
  });
  await new CrewFeatureHost([share], { root: join(root, "crew"), roster: store, listen: () => {}, emit: () => {},
    handle: (channel, action) => handlers.set(channel, action), send: (chat, prompt) => store.send(chat, prompt), services }).start();
});
afterEach(async () => { await closeShareControl(); await rm(root, { recursive: true, force: true }); });

async function seed() {
  const nova = await store.saveBot(null, { name: "Nova", role: "Engineer", personality: "You code. Token xpl_abcdefghijklmnopqrst.", model: "experiential-large", color: "green" });
  const orin = await store.saveBot(null, { name: "Orin", role: "Researcher", personality: "You check.", model: "experiential-small", color: "blue" });
  await store.setConnectors(nova.id, ["github"]);
  skills.set(nova.conversationId, [{ name: "release-notes", description: "Notes.", instructions: "Write them." }]);
  const channel = await store.saveChannel(null, { name: "Launch", leadId: nova.id, memberIds: [orin.id], responder: "auto", instructions: "Be brief." });
  return { nova, orin, channel };
}

describe("Sharing", () => {
  it("exports a team without credentials, then imports it back with skills held until enabled", async () => {
    const { nova, orin, channel } = await seed();
    const markdown = await api.preview({ kind: "team", name: "Launch crew" });
    expect(markdown).not.toContain("xpl_");
    expect(markdown).not.toContain(github.connectionId);
    const file = parseCrewFile(markdown);
    expect(file.bots.map((bot) => [bot.name, bot.model, bot.connectors])).toEqual([["Nova", "experiential-large", ["github"]], ["Orin", "experiential-small", []]]);
    expect(file.channels).toEqual([{ name: "Launch", lead: "Nova", members: ["Orin"], responder: "auto", instructions: "Be brief." }]);
    expect((await api.summary({ kind: "team" })).removedSecrets).toBe(1);

    await store.removeChannel(channel.id); await store.removeBot(orin.id); await store.removeBot(nova.id);
    const [candidate] = await api.open({ type: "text", text: markdown, label: "launch.crew.md" });
    const plan = await api.review(candidate!.token);
    expect(plan.bots.map((bot) => [bot.name, bot.action, bot.connectors])).toEqual([["Nova", "add", [{ id: "github", name: "GitHub", connected: true }]], ["Orin", "add", []]]);
    const outcome = await api.install(candidate!.token, { enableSkills: false });
    expect(outcome.result).toMatchObject({ bots: ["Nova", "Orin"], channels: ["Launch"], pendingSkills: 1 });
    const roster = store.roster();
    const back = roster.bots.find((bot) => bot.name === "Nova")!;
    expect(back.personality).toBe("You code. Token [secret removed].");
    expect(roster.bots.find((bot) => bot.name === "Orin")!.model).toBe("experiential-small");
    expect(roster.channels[0]).toMatchObject({ name: "Launch", responder: "auto", instructions: "Be brief.", leadId: back.id });
    expect(outcome.open).toEqual({ kind: "channel", id: roster.channels[0]!.id });
    // Imported bots get no connector access and their skills wait.
    expect(conversations.get(back.conversationId)!.connectors).toEqual([]);
    expect(skills.get(back.conversationId)).toBeUndefined();
    expect((await api.pendingSkills(back.id)).map((skill) => skill.name)).toEqual(["release-notes"]);
    expect(await api.enableSkills(back.id, null)).toBe(1);
    expect(skills.get(back.conversationId)!.map((skill) => skill.name)).toEqual(["release-notes"]);
    expect(await api.pendingSkills(back.id)).toEqual([]);
  });

  it("undoes everything an import created when a step fails", async () => {
    await seed();
    const markdown = await api.preview({ kind: "team", name: "Crew" });
    const [candidate] = await api.open({ type: "text", text: markdown, label: "crew.crew.md" });
    const before = store.roster();
    const real = store.saveChannel.bind(store);
    store.saveChannel = async () => { throw new Error("Disk full."); };
    await expect(api.install(candidate!.token, { enableSkills: true })).rejects.toThrow("Disk full. Nothing was added.");
    store.saveChannel = real;
    expect(store.roster().bots.map((bot) => bot.id)).toEqual(before.bots.map((bot) => bot.id));
    expect(store.roster().channels.map((channel) => channel.id)).toEqual(before.channels.map((channel) => channel.id));
    expect(conversations.size).toBe(before.bots.length + before.channels.length);
  });

  it("makes a fresh copy from a template each time, renaming on a clash", async () => {
    const { nova } = await seed();
    const card = await api.saveTemplate({ kind: "bot", id: nova.id });
    expect((await api.templates())[0]).toMatchObject({ id: card.id, source: "saved", name: "Nova", kind: "bot" });
    const [candidate] = await api.open({ type: "template", id: card.id });
    const plan = await api.review(candidate!.token);
    expect(plan.bots[0]).toMatchObject({ name: "Nova 2", action: "rename" });
    await api.install(candidate!.token, { enableSkills: true });
    const copy = store.roster().bots.find((bot) => bot.name === "Nova 2")!;
    expect(copy.id).not.toBe(nova.id);
    expect(skills.get(copy.conversationId)!.map((skill) => skill.name)).toEqual(["release-notes"]);
    await expect(api.install(candidate!.token, { enableSkills: true })).rejects.toThrow("This import expired.");
    const [team] = await api.open({ type: "template", id: "research-desk" });
    expect(team).toMatchObject({ kind: "team", name: "Research desk", bots: 3, channels: 1 });
    await api.removeTemplate(card.id);
    await expect(api.removeTemplate("research-desk")).rejects.toThrow("Only templates you saved");
  });

  it("publishes to the user's repository through the GitHub connector, refusing a file that had credentials", async () => {
    const { nova, orin } = await seed();
    const request = { repo: "acme/crews", base: "main", path: "crews/orin.crew.md", pullRequest: false };
    await expect(api.publish({ kind: "bot", id: nova.id }, request)).rejects.toThrow("1 credential-like value");
    github_calls = [];
    const card = await api.publish({ kind: "bot", id: orin.id }, request);
    expect(github_calls.map((call) => call.tool)).toEqual(["github_get_file_contents", "github_create_or_update_file"]);
    expect(card).toMatchObject({ status: "published", published: { repo: "acme/crews", branch: "main", fileUrl: "https://github.com/acme/crews/blob/main/crews/orin.crew.md" } });
    await api.openPublished(card.token, "file");
    expect(opened).toEqual(["https://github.com/acme/crews/blob/main/crews/orin.crew.md"]);
    await api.openUpload(request);
    expect(opened.at(-1)).toBe("https://github.com/acme/crews/upload/main/crews");
    const saved = await api.cardSaveTemplate(card.token);
    expect(saved.templateId).toBeTruthy();
    expect((await api.cardRemove(card.token)).templateId).toBeUndefined();
  });

  it("writes an export and a conversation transcript where the user chose", async () => {
    const { nova } = await seed();
    saveTo = join(root, "nova.crew.md");
    expect(await api.saveFile({ kind: "bot", id: nova.id })).toEqual({ path: saveTo, removedSecrets: 1 });
    expect(parseCrewFile(await readFile(saveTo, "utf8")).bots[0]!.name).toBe("Nova");
    await store.send({ kind: "bot", id: nova.id }, "hi");
    reply(nova.conversationId, "Hello there.");
    saveTo = join(root, "nova.md");
    await api.exportConversation({ kind: "bot", id: nova.id });
    const transcript = await readFile(saveTo, "utf8");
    expect(transcript).toContain("## You\n\n```text\np\n```\n\n## Nova\n\nHello there.");
  });
});

/** One request over the control socket, as the CLI sends it. */
async function call(method: string, params: Record<string, unknown> = {}, tokenOverride?: string) {
  const discovery = JSON.parse(await readFile(join(root, "crew", "share", "control.json"), "utf8")) as { socket: string };
  // A key made the way Settings, Sharing makes one (control-host.ts).
  const token = tokenOverride ?? ((await handlers.get("desktop:crew-share:createKey")!("tests", "control", 1)) as { token: string }).token;
  return new Promise<{ result?: unknown; error?: { code: string; message: string } }>((resolve, reject) => {
    const socket = connect(discovery.socket);
    let buffer = "";
    socket.on("data", (chunk) => { buffer += chunk.toString(); if (buffer.includes("\n")) { socket.end(); resolve(JSON.parse(buffer)); } });
    socket.on("error", reject);
    socket.write(`${JSON.stringify({ id: 1, token, method, params })}\n`);
  });
}

describe("Control socket", () => {
  it("lists, sends and waits for the reply, and refuses a wrong token", async () => {
    const { nova } = await seed();
    expect((await call("health")).result).toMatchObject({ protocol: 2, version: "9.9.9", bots: 2, channels: 1, signedIn: true });
    expect((await call("list", {}, "0".repeat(64))).error?.code).toBe("unauthorized");
    const list = (await call("list")).result as { bots: { name: string }[]; channels: { name: string; lead: string; members: string[] }[] };
    expect(list.bots.map((bot) => bot.name)).toEqual(["Nova", "Orin"]);
    expect(list.channels[0]).toMatchObject({ name: "Launch", lead: "Nova", members: ["Orin"] });
    const waiting = call("send", { target: "nova", text: "hi", wait: true, timeoutMs: 5000 });
    await vi.waitFor(() => expect(active).toHaveLength(1));
    expect((await call("send", { target: "Nova", text: "again" })).error?.code).toBe("busy");
    reply(nova.conversationId, "Hi from Nova.");
    expect((await waiting).result).toMatchObject({ status: "complete", target: { kind: "bot", name: "Nova" }, turn: { reply: "Hi from Nova.", credits: 2 } });
    expect((await call("messages", { target: "Nova" })).result).toMatchObject({ messages: [{ reply: "Hi from Nova.", from: "Nova" }] });
    expect((await call("send", { target: "nobody", text: "x" })).error?.code).toBe("not_found");
    expect((await call("export", { target: "Launch" })).result).toMatchObject({ fileName: "launch.crew.md" });
  });

  it("reports a question as needing input and times out", async () => {
    const { nova } = await seed();
    await call("send", { target: "Nova", text: "plan" });
    reply(nova.conversationId, "Which one?", [{ seq: 3, ts: 3, type: "question", id: "q", question: "Which one?", options: ["A", "B"] }]);
    expect((await call("wait", { target: "Nova" })).result).toMatchObject({ status: "needs_input", turn: { question: { text: "Which one?" } } });
    await call("send", { target: "Nova", text: "slow" });
    expect((await call("wait", { target: "Nova", timeoutMs: 50 })).result).toMatchObject({ status: "timeout" });
  });

  it("applies a file by name: a second apply changes nothing, and a dry run writes nothing", async () => {
    await seed();
    const markdown = (await call("export", { kind: "team", name: "Crew" })).result as { markdown: string };
    const again = (await call("apply", { markdown: markdown.markdown })).result as { plan: { bots: { action: string }[]; channels: { action: string }[] } };
    expect(again.plan.channels.map((channel) => channel.action)).toEqual(["unchanged"]);
    const extra = markdown.markdown.replace("bots:\n", "bots:\n  - name: Wren\n    color: violet\n");
    const dry = (await call("apply", { markdown: extra, dryRun: true })).result as { plan: { bots: { name: string; action: string }[] }; result?: unknown };
    expect(dry.plan.bots.find((bot) => bot.name === "Wren")!.action).toBe("add");
    expect(dry.result).toBeUndefined();
    expect(store.roster().bots).toHaveLength(2);
    await call("apply", { markdown: extra });
    expect(store.roster().bots.map((bot) => bot.name)).toEqual(["Nova", "Orin", "Wren"]);
    expect((await call("apply", { markdown: "nope" })).error).toMatchObject({ code: "invalid" });
    await writeFile(join(root, "unused"), "");
  });
});
