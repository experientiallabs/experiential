import { randomUUID } from "node:crypto";
import { mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { afterEach, beforeEach, expect, it } from "vitest";
import type { CrewBot, CrewChannel, CrewRoster } from "../../shared.js";
import { DesktopSkills } from "../skills.js";
import { ConversationStore } from "../storage.js";
import { skills, type SkillsApi } from "./skills.js";
import { matchScore } from "./skills-tools.js";
import { skillFacts } from "./skills-text.js";
import { projectSkills } from "./skills-found.js";
import type { CrewFeatureContext, CrewRunPlan } from "./types.js";
import { testServices } from "./services.js";
import { textOf, unusedContext } from "./context.fixture.js";

let root: string, library: DesktopSkills, ctx: CrewFeatureContext, roster: CrewRoster, workspace: { path: string; private: boolean };
const bot = (name: string, conversationId: string): CrewBot => ({ id: randomUUID(), name, role: "", personality: "", model: "m", color: "green", avatar: { kind: "initial" },
  pinned: false, hidden: false, unread: false, conversationId, extensions: {} } as CrewBot);

beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), "crew-skills-tools-"));
  const store = new ConversationStore(join(root, "conversations"));
  await store.load();
  library = new DesktopSkills(store, resolve("../skills"));
  roster = { bots: [bot("Nova", (await store.create(root)).id), bot("Orin", (await store.create(root)).id), bot("Wren", (await store.create(root)).id)], channels: [] };
  workspace = { path: root, private: true };
  const dataDir = join(root, "crew", "skills");
  ctx = {
    ...unusedContext(), id: "skills", dataDir,
    readJson: async (file, fallback) => { try { return JSON.parse(await readFile(join(dataDir, file), "utf8")); } catch { return fallback; } },
    writeJson: async (file, value) => { await mkdir(dataDir, { recursive: true }); await writeFile(join(dataDir, file), JSON.stringify(value)); },
    roster: () => roster, emit: () => {}, setExtension: async () => {}, send: async () => { throw new Error("unused"); }, workspace: async () => ({ ...workspace, updatedAt: 0 }),
    chatFor: (id) => { const found = roster.bots.find((entry) => entry.conversationId === id); return found ? { kind: "bot", id: found.id } : null; },
    app: testServices({ skillLibrary: library, workingDirectory: async () => root, history: async () => [], reveal: async () => {}, openPath: async () => {},
      pickFiles: async () => [], pickSaveTarget: async () => null, confirm: async () => true }),
  };
  await skills.onReady!(ctx);
});
afterEach(async () => { await rm(root, { recursive: true, force: true }); });

const api = new Proxy({}, { get: (_t, name: string) => (...args: unknown[]) => (skills.handlers![name] as (...a: unknown[]) => unknown)(ctx, ...args) }) as SkillsApi;
const plan = (speaker: CrewBot): CrewRunPlan => ({ chat: { kind: "bot", id: speaker.id }, conversationId: speaker.conversationId, prompt: "", speaker, teammates: [] });
const call = async (speaker: CrewBot, name: string, args: Record<string, unknown>) => {
  const found = skills.tools!(plan(speaker), ctx).find((entry) => entry.name === name);
  if (!found) throw new Error(`${name} is not offered`);
  return textOf(await found.run(args, { plan: plan(speaker), signal: new AbortController().signal }));
};
const md = (name: string, body: string) => `---\nname: ${name}\ndescription: Do ${name}.\n---\n\n${body}\n`;

it("skill_manage create with person_rules puts the rule's whole text in every run once enabled", async () => {
  const [nova] = roster.bots;
  const output = await call(nova!, "skill_manage", { action: "create", skill_md: md("house-style", "Never use exclamation marks."), person_rules: true, source: "The person, in chat" });
  const id = /proposal ([0-9a-f-]{36})/.exec(output)![1]!;
  expect(await skills.instructions!(plan(nova!), ctx)).toBeUndefined();
  expect((await api.proposal(id))!.sha).toMatch(/^[0-9a-f]{8}$/);
  await api.decide(id, true);
  const rules = (await skills.instructions!(plan(nova!), ctx))!;
  expect(rules).toContain("Follow exactly");
  expect(rules).toContain("Never use exclamation marks.");
  const own = (await api.bot({ kind: "bot", id: nova!.id })).own[0]!;
  expect(own).toMatchObject({ personRules: true, source: "The person, in chat (proposed by Nova)" });
  expect(await skills.instructions!(plan(roster.bots[1]!), ctx)).toBeUndefined();
});

it("skill_manage batch stages 2 to 20 skills as one batch: enabled together and undone together", async () => {
  const [nova] = roster.bots;
  await expect(call(nova!, "skill_manage", { action: "batch", skills: [{ skill_md: md("one", "1") }] })).rejects.toThrow("2 to 20");
  const output = await call(nova!, "skill_manage", { action: "batch", skills: ["one", "two", "three"].map((name) => ({ name, description: `Do ${name}.`, instructions: `Step ${name}.` })) });
  const batch = /\(batch ([0-9a-f-]{36})\)/.exec(output)![1]!;
  expect((await api.batch(batch)).map((entry) => entry.status)).toEqual(["waiting", "waiting", "waiting"]);
  expect((await api.decideBatch(batch, true)).notice).toBe("Enabled 3 skills: one, two, three.");
  expect((await api.bot({ kind: "bot", id: nova!.id })).own.filter((item) => item.on).map((item) => item.name)).toEqual(["one", "three", "two"]);
  await api.undoBatch(batch);
  expect((await api.bot({ kind: "bot", id: nova!.id })).own).toEqual([]);
  expect((await api.batch(batch)).map((entry) => entry.status)).toEqual(["undone", "undone", "undone"]);
});

it("assignMany puts library skills on several bots at once and one Undo takes it all back; an unknown name refuses", async () => {
  for (const name of ["alpha", "beta"]) await api.create("library", { name, description: `Do ${name}.`, instructions: "x" });
  const [nova, orin] = roster.bots;
  await api.assignMany([`bot:${nova!.id}`, `bot:${orin!.id}`], ["alpha", "beta"], false);
  expect((await api.bot({ kind: "bot", id: orin!.id })).available.map((entry) => entry.name)).toEqual(["alpha", "beta"]);
  await api.assignMany([`bot:${nova!.id}`, `bot:${orin!.id}`], ["alpha", "beta"], true);
  expect((await api.bot({ kind: "bot", id: nova!.id })).library.map((entry) => entry.name)).toEqual(["alpha", "beta"]);
  expect((await api.undo()).notice).toBe("Undid assign.");
  expect((await api.bot({ kind: "bot", id: nova!.id })).library).toEqual([]);
  await expect(api.assignMany([`bot:${nova!.id}`], ["alpha", "ghost"], true)).rejects.toThrow("no skill named ghost");
});

it("skill_teammates: a lead turns a library skill off for teammates, the person's own Off wins over a lead's On", async () => {
  const [nova, orin, wren] = roster.bots;
  roster.channels = [{ id: randomUUID(), name: "Launch", leadId: nova!.id, memberIds: [orin!.id, wren!.id], conversationId: randomUUID() } as CrewChannel];
  await api.settings();
  await api.setSettings({ teammateSkills: "yes" });
  await api.create("library", { name: "deploy", description: "Deploy.", instructions: "x" });
  expect(skills.tools!(plan(orin!), ctx).some((entry) => entry.name === "skill_teammates")).toBe(false);
  expect(await call(nova!, "skill_teammates", { skill_name: "deploy", on: false, bots: ["Orin", "Wren"] })).toBe("Turned deploy off for Orin, Wren.");
  // The person turns it off for Wren themselves: from now on that Off is theirs.
  await api.setOn("library/deploy", false, { forLocation: `bot:${wren!.id}` });
  expect(await call(nova!, "skill_teammates", { skill_name: "deploy", on: true, bots: ["Orin", "Wren"] })).toBe("Turned deploy on for Orin. Left Wren as the person set it; ask the person to change that.");
  await api.setSettings({ teammateSkills: "ask" });
  await expect(call(nova!, "skill_teammates", { skill_name: "deploy", on: true, bots: ["Orin"] })).rejects.toThrow("Ask the person");
});

it("skills_list ranks the best 8 matches first, each with the file to read", async () => {
  for (let index = 0; index < 10; index++) await api.create("library", { name: `report-${index}`, description: `Write report number ${index}.`, instructions: "x" });
  await api.create("library", { name: "weekly-report", description: "Write the weekly status report.", instructions: "x" });
  const output = await call(roster.bots[0]!, "skills_list", { query: "weekly report" });
  const lines = output.split("\n").filter((line) => line.startsWith("- "));
  expect(lines).toHaveLength(8);
  expect(lines[0]).toContain("weekly-report");
  expect(output).toMatch(/Read: .*weekly-report\.md/);
  expect(output).toContain("3 more match");
  expect(matchScore({ name: "weekly-report", description: "x" }, ["weekly"])).toBeGreaterThan(matchScore({ name: "notes", description: "weekly notes" }, ["weekly"]));
});

it("reads frontmatter facts, project skills, and per-bot use counts", async () => {
  expect(skillFacts("---\nname: a\ndescription: b\nversion: 1.2\nlicense: MIT\nmetadata:\n  tags: [Writing, docs]\n---\nx")).toEqual({ version: "1.2", license: "MIT", tags: ["writing", "docs"] });
  const [nova] = roster.bots;
  await api.importText(`bot:${nova!.id}`, "---\nname: notes\ndescription: Take notes.\nversion: 2.0\ntags: research\n---\n\nWrite notes.");
  expect((await api.bot({ kind: "bot", id: nova!.id })).own[0]).toMatchObject({ version: "2.0", tags: ["research"], source: "Pasted" });
  await mkdir(join(root, ".skills", "lint"), { recursive: true });
  await writeFile(join(root, ".skills", "lint", "SKILL.md"), md("lint", "Run the linter."));
  expect((await projectSkills(root)).map((skill) => skill.draft.name)).toEqual(["lint"]);
  expect((await api.bot({ kind: "bot", id: nova!.id })).project).toEqual([]);
  workspace = { path: root, private: false };
  const project = (await api.bot({ kind: "bot", id: nova!.id })).project;
  expect(project.map((item) => [item.name, item.origin, item.readOnly])).toEqual([["lint", "project", true]]);
  expect((await api.transfer([project[0]!.key], `bot:${nova!.id}`, "copy")).notice).toContain("Copied");
  expect((await api.read(`bot:${nova!.id}/lint`)).text).toContain("Run the linter.");
});
