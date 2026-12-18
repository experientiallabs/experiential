import { randomUUID } from "node:crypto";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { CORRUPT_SELECTION, parseSelectors, parseToolSettings, selectorEntries, toolPolicyFor } from "../../crew-tools.js";
import type { Conversation, Turn } from "../../shared.js";
import { CrewRosterStore, type CrewHost } from "../crew.js";
import type { RunListener } from "../service.js";
import { applyToolPolicy, capHostTools } from "../tool-policy.js";
import type { ConnectorSession } from "../connector-tools.js";
import { CrewFeatureHost } from "./host.js";
import type { CrewAppServices } from "./services.js";
import { tools } from "./tools.js";
import { defineCrewFeature } from "./types.js";

let root: string;
let roster: CrewRosterStore;
let listeners: RunListener[];
let handlers: Map<string, (...args: unknown[]) => unknown>;
let history: Turn[];
const conversations = new Map<string, Conversation>();

beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), "crew-tools-"));
  listeners = []; handlers = new Map(); history = [];
  const host: CrewHost = {
    store: {
      newConversation: async () => {
        const conversation: Conversation = { id: randomUUID(), title: "New conversation", workspace: root, updatedAt: 0, runs: [], connectors: [] };
        conversations.set(conversation.id, conversation);
        return conversation;
      },
      get: (id) => conversations.get(id)!,
      save: async () => {},
      setConnectors: async (id) => conversations.get(id)!,
    },
    send: async (id) => conversations.get(id)!,
    deleteConversation: async (id) => { conversations.delete(id); },
    connectedAccounts: async () => [],
    confirm: async () => true,
  };
  roster = new CrewRosterStore(join(root, "crew"), host);
  await roster.load();
});
afterEach(async () => { await rm(root, { recursive: true, force: true }); });

function start(features = [tools]) {
  const services = {
    connectors: async () => [{ id: "github", name: "GitHub", kind: "github", description: "", connectionId: "c1" }],
    history: async () => history,
    roster: { speakers: () => ({}) },
  } as unknown as CrewAppServices;
  const app = new CrewFeatureHost(features, {
    root: join(root, "crew"), roster, emit: vi.fn(), listen: (listener) => listeners.push(listener),
    handle: (channel, action) => { handlers.set(channel, action); }, send: vi.fn(), services,
  });
  return { app, ready: app.start() };
}
const draft = { name: "Nova", role: "", personality: "", model: "m", color: "green" as const };
const call = (name: string, ...args: unknown[]) => handlers.get(`desktop:crew-tools:${name}`)!(...args);
const plan = (bot: Awaited<ReturnType<CrewRosterStore["saveBot"]>>) => ({ chat: { kind: "bot" as const, id: bot.id }, conversationId: bot.conversationId, prompt: "hi", speaker: roster.roster().bots.find((b) => b.id === bot.id)!, teammates: [] });

it("reads selectors and maps them to the runner's tool names", () => {
  expect(parseSelectors("native:read\n\nmcp:github:*\nmcp:linear-app:create-issue", "Allow")).toEqual({ selectors: ["native:read", "mcp:github:*", "mcp:linear-app:create-issue"] });
  expect(parseSelectors("native:re*", "Allow")).toMatchObject({ problem: expect.stringContaining("line 1") });
  expect(parseSelectors("read", "Exclude")).toMatchObject({ problem: expect.stringContaining("native:NAME") });
  expect(parseSelectors(Array.from({ length: 257 }, (_, i) => `native:t${i}`).join("\n"), "Allow")).toMatchObject({ problem: expect.stringContaining("256") });
  expect(selectorEntries("mcp:github:get_commit")).toEqual(["github_get_commit"]);
  expect(selectorEntries("mcp:slack:slack_send_message")).toEqual(["slack_send_message"]);
  expect(selectorEntries("mcp:linear-app:*")).toEqual(["mcp__linear_app__*"]);
  expect(selectorEntries("native:*")).toContain("bash");
});

it("turns settings into one policy: groups off, exclude wins, apps scoped, a call limit by default", () => {
  expect(toolPolicyFor({})).toEqual({ maxToolCalls: 200 });
  const policy = toolPolicyFor({
    off: ["web", "apps"], maxToolCalls: 30,
    selection: { onlyAllowed: true, allow: ["native:read", "native:bash"], exclude: ["native:bash"] },
    limitApps: true, apps: { slack: "read", linear: "off" }, appTools: { github: ["github_get_commit"] },
  });
  expect(policy).toMatchObject({ maxToolCalls: 30, allow: ["read", "bash"] });
  expect(policy.deny).toEqual(expect.arrayContaining(["web_search", "web_fetch", "github_*", "slack_*", "mcp__*", "bash", "mcp__linear__*"]));
  expect(policy.scopes).toEqual([{ prefix: "slack_", readOnly: true }, { prefix: "github_", allow: ["github_get_commit"] }]);
  expect(() => parseToolSettings({ off: ["nope"] })).toThrow(CORRUPT_SELECTION);
  expect(() => parseToolSettings({ maxToolCalls: 5 })).toThrow(CORRUPT_SELECTION);
});

it("saves a bot's settings, adds the off note and policy to its runs, and refuses a damaged selection", async () => {
  const { app, ready } = start();
  await ready;
  const nova = await roster.saveBot(null, draft);
  expect(await app.extend(plan(nova))).toMatchObject({ toolPolicy: { maxToolCalls: 200 } });
  await call("save", nova.id, { off: ["web", "images"] });
  const extended = await app.extend(plan(nova));
  expect(extended.instructions).toContain("Web and Images");
  expect(extended.toolPolicy?.deny).toEqual(expect.arrayContaining(["web_search", "generate_image"]));
  await expect(call("save", nova.id, { selection: { onlyAllowed: true, allow: ["read"], exclude: [] } })).rejects.toThrow(/could not be saved/);
  await call("save", nova.id, null);
  expect(roster.roster().bots[0]!.extensions.tools).toBeUndefined();
  await roster.setExtension({ kind: "bot", id: nova.id }, "tools", { selection: "garbage" });
  await expect(app.extend(plan(nova))).rejects.toThrow(CORRUPT_SELECTION);
  expect(await call("overview", nova.id)).toMatchObject({ corrupt: true, settings: null, connectors: [{ id: "github", connected: true }] });
});

it("merges every feature's policy: the API fence's empty allow list wins", async () => {
  const fence = defineCrewFeature({ id: "fence", title: "Fence", toolPolicy: () => ({ allow: [], maxToolCalls: 5 }) });
  const { app, ready } = start([tools, fence]);
  await ready;
  const nova = await roster.saveBot(null, draft);
  await call("save", nova.id, { off: ["web"] });
  expect((await app.extend(plan(nova))).toolPolicy).toEqual({ maxToolCalls: 5, deny: ["web_search", "web_fetch"], allow: [] });
});

it("remembers the last turn's tool budget per bot", async () => {
  const { ready } = start();
  await ready;
  const nova = await roster.saveBot(null, draft);
  history = [{ id: "run-1", index: 0, events: [{ seq: 2, ts: 5, type: "tools", tools: [{ name: "read", chars: 400 }, { name: "github_get_commit", chars: 800, host: true }] }] }];
  await Promise.all(listeners.map((listener) => listener.ended?.({ conversationId: nova.conversationId, runId: "run-1", status: "complete" })));
  await vi.waitFor(async () => expect(await call("overview", nova.id)).toMatchObject({ budget: { at: 5, tools: [{ name: "read" }, { name: "github_get_commit" }] }, sizes: { read: 400 } }));
});

function session(names: [string, boolean][], calls: string[]): ConnectorSession {
  return {
    tools: names.map(([name, readOnly]) => ({ name, description: name, schema: {}, readOnly })),
    close: async () => {},
    call: async (name) => { calls.push(name); return "ok"; },
  };
}

it("filters host tools before the runner sees them and refuses a removed one at call time, with a log line", async () => {
  const calls: string[] = []; const log: string[] = [];
  const [github] = applyToolPolicy([session([["github_get_commit", true], ["github_create_issue", false]], calls)], { scopes: [{ prefix: "github_", readOnly: true }] }, (line) => log.push(line));
  expect(github!.tools.map((tool) => tool.name)).toEqual(["github_get_commit"]);
  await expect(github!.call("github_create_issue", {}, new AbortController().signal, async () => true)).rejects.toThrow(/turned off/);
  expect(log).toEqual([expect.stringContaining("github_create_issue")]);
  expect(await github!.call("github_get_commit", {}, new AbortController().signal, async () => true)).toBe("ok");
  expect(calls).toEqual(["github_get_commit"]);
});

it("caps the host tools at the budget by fair shares", () => {
  const many = (prefix: string, count: number) => session(Array.from({ length: count }, (_, i) => [`${prefix}${i}`, true] as [string, boolean]), []);
  const capped = capHostTools([many("a_", 5), many("b_", 80), many("c_", 80)], 100);
  expect(capped.map((entry) => entry.tools.length)).toEqual([5, 48, 47]);
  expect(capHostTools([many("a_", 5)], 100)[0]!.tools).toHaveLength(5);
});
