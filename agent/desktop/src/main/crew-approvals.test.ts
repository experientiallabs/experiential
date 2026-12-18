import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { randomUUID } from "node:crypto";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import type { Conversation, ToolRequest } from "../shared.js";
import { CrewRosterStore, type CrewHost } from "./crew.js";
import { installBotApprovals } from "./crew-approvals.js";
import { highestLevel, mergedAllowlist } from "./crew-roster.js";
import { ToolApprovals } from "./tool-approvals.js";

let root: string;
let host: CrewHost;
const signal = new AbortController().signal;
const write = { provider: "local" as const, account: "/workspace", tool: "write", arguments: {} } satisfies ToolRequest;
const bash = (command: string) => ({ ...write, tool: "bash", arguments: { command } });

beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), "crew-approvals-"));
  const conversations = new Map<string, Conversation>();
  host = {
    store: {
      newConversation: async (_project, connectors = []) => {
        const conversation: Conversation = { id: randomUUID(), title: "New conversation", workspace: root, updatedAt: 0, runs: [], connectors, temporary: true };
        conversations.set(conversation.id, conversation);
        return conversation;
      },
      get: (id) => { const found = conversations.get(id); if (!found) throw new Error("Unknown conversation or turn."); return found; },
      save: async () => {},
      setWorkspace: async (id) => conversations.get(id)!,
      setConnectors: async (id, connectors) => { const updated = { ...conversations.get(id)!, connectors }; conversations.set(id, updated); return updated; },
    },
    send: vi.fn(async (target: string) => { const conversation = conversations.get(target)!; conversation.runs.push(randomUUID()); return conversation; }),
    deleteConversation: vi.fn(async () => {}),
    connectedAccounts: async () => [],
    confirm: async () => true,
    copySkills: vi.fn(async () => {}),
  };
});
afterEach(async () => { await rm(root, { recursive: true, force: true }); });

const bot = (name: string) => ({ name, role: "", personality: "", model: "experiential-large", color: "green" as const });

it("orders levels and merges allowlists, dropping entries that no longer check out", () => {
  expect(highestLevel(["ask", "full", "edits"])).toBe("full");
  expect(highestLevel(["ask", "yolo", undefined])).toBe("ask");
  expect(mergedAllowlist(["npm test"], [" npm   test ", "a\nb", 3, "git status"])).toEqual(["npm test", "git status"]);
});

it("moves a version 4 roster's approval choice and the shell's level and commands into one setting per bot", async () => {
  const first = new CrewRosterStore(root, host);
  await first.load();
  const nova = await first.saveBot(null, bot("Nova"));
  const orin = await first.saveBot(null, bot("Orin"));
  const file = join(root, "roster.json");
  const saved = JSON.parse(await readFile(file, "utf8"));
  saved.version = 4;
  for (const entry of saved.bots) {
    entry.settings.approval = entry.id === nova.id ? "allow" : "ask";
    entry.extensions = entry.id === nova.id ? { shell: { approvals: "edits", notify: "off" } }
      : { shell: { approvals: "edits", commands: ["npm test && npm run lint", " npm test "] }, other: { kept: true } };
  }
  await writeFile(file, JSON.stringify(saved));
  const store = new CrewRosterStore(root, host);
  await store.load();
  // "Allow every tool" is Full access; the higher of the two levels wins; the shell keeps its other data.
  expect(store.bot(nova.id).settings.approval).toEqual({ level: "full", allowlist: [] });
  expect(store.bot(nova.id).extensions).toEqual({ shell: { notify: "off" } });
  expect(store.bot(orin.id).settings.approval).toEqual({ level: "edits", allowlist: ["npm test && npm run lint", "npm test"] });
  expect(store.bot(orin.id).extensions).toEqual({ other: { kept: true } });
  expect(JSON.parse(await readFile(file, "utf8")).version).toBe(5);
});

it("gives a bot's chats, threads and channel turns the bot's level, and takes over its main chat's old values once", async () => {
  const folder = await mkdtemp(join(tmpdir(), "crew-approvals-file-"));
  try {
    const crew = new CrewRosterStore(root, host);
    await crew.load();
    const nova = await crew.saveBot(null, bot("Nova"));
    const orin = await crew.saveBot(null, bot("Orin"));
    const channel = await crew.saveChannel(null, { name: "Launch", leadId: nova.id, memberIds: [orin.id] });
    const file = join(folder, "tool-approvals.json");
    const old = new ToolApprovals(() => {}, { file });
    await old.setLevel(orin.conversationId, "edits");
    await old.setAllowlist(orin.conversationId, ["git status"]);
    await old.setLevel(nova.conversationId, "ask");

    const approvals = new ToolApprovals(() => {}, { file });
    await installBotApprovals(approvals, crew);
    expect(crew.bot(orin.id).settings.approval).toEqual({ level: "edits", allowlist: ["git status"] });
    expect(approvals.settings(orin.conversationId)).toMatchObject({ level: "edits", owner: { id: orin.id, name: "Orin" } });
    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(JSON.parse(await readFile(file, "utf8")).chats).toEqual({});

    // A thread uses its bot's level; the chip there edits the bot.
    const thread = await crew.newThread(orin.id);
    expect(await approvals.confirm({ id: thread.thread!, title: "t" }, write, signal)).toBe(true);
    await approvals.setLevel(thread.thread!, "ask");
    expect(crew.bot(orin.id).settings.approval.level).toBe("ask");

    // A channel uses its answering bot's level: the lead until a member answers.
    await crew.patchBot(nova.id, { settings: { approval: { level: "edits" } } });
    const room = { id: channel.conversationId, title: "Launch" };
    expect(approvals.settings(channel.conversationId).owner?.name).toBe("Nova");
    expect(await approvals.confirm(room, write, signal)).toBe(true);
    await crew.runTurn({ channelId: channel.id, speakerId: orin.id, prompt: "hi", instructions: "" });
    expect(approvals.settings(channel.conversationId).owner?.name).toBe("Orin");
    const waiting = approvals.confirm(room, bash("npm test"), signal);
    expect(approvals.current(channel.conversationId)?.tool).toBe("bash");
    // The settings panel edits the same bot value; a refresh runs what it now allows.
    await crew.patchBot(orin.id, { settings: { approval: { allowlist: ["npm test"] } } });
    approvals.refresh();
    expect(await waiting).toBe(true);
  } finally { await rm(folder, { recursive: true, force: true }); }
});
