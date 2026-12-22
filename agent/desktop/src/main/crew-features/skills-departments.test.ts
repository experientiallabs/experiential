import { randomUUID } from "node:crypto";
import { mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { afterEach, beforeEach, expect, it } from "vitest";
import type { Department } from "../../crew-departments.js";
import { departmentFolderPath } from "../../crew-departments.js";
import type { CrewBot, CrewRoster, Turn } from "../../shared.js";
import { DesktopSkills } from "../skills.js";
import { ConversationStore } from "../storage.js";
import { unusedContext } from "./context.fixture.js";
import { testServices } from "./services.js";
import { excludedWithGrants, GRANTS_FILE } from "./skills-departments.js";
import { skills, type SkillsApi } from "./skills.js";
import type { CrewFeatureContext, CrewRunPlan } from "./types.js";
import { textOf } from "./context.fixture.js";

let root: string, store: ConversationStore, library: DesktopSkills, ctx: CrewFeatureContext, roster: CrewRoster;
let history: Record<string, Turn[]> = {};
const bot = (name: string, conversationId: string): CrewBot => ({ id: randomUUID(), name, role: "", personality: "", model: "m", color: "green", avatar: { kind: "initial" },
  pinned: false, hidden: false, unread: false, conversationId, extensions: {} } as CrewBot);
const department = (id: string, name: string, botIds: string[]): Department => ({ id, name, color: null, chiefId: null, botIds, instructions: "", defaults: {}, order: 0 } as Department);
const draft = { name: "review", description: "Review the changes.", instructions: "Report one observation." };

beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), "crew-skill-grants-"));
  store = new ConversationStore(join(root, "conversations"));
  await store.load();
  library = new DesktopSkills(store, resolve("../skills"));
  roster = { bots: [bot("Nova", (await store.create(root)).id), bot("Orin", (await store.create(root)).id)], channels: [] };
  const dataDir = join(root, "crew", "skills");
  ctx = {
    ...unusedContext(),
    id: "skills", dataDir,
    readJson: async (file, fallback) => { try { return JSON.parse(await readFile(join(dataDir, file), "utf8")); } catch { return fallback; } },
    writeJson: async (file, value) => { await mkdir(dataDir, { recursive: true }); await writeFile(join(dataDir, file), JSON.stringify(value)); },
    roster: () => roster, setExtension: async () => {}, emit: () => {}, send: async () => { throw new Error("unused"); },
    chatFor: (id) => { const found = roster.bots.find((entry) => entry.conversationId === id); return found ? { kind: "bot", id: found.id } : null; },
    app: testServices({ skillLibrary: library, workingDirectory: async () => root, gateway: async () => null, history: async (id) => history[id] ?? [], reveal: async () => {}, openPath: async () => {},
      pickFiles: async () => [], pickSaveTarget: async () => null, confirm: async () => true }),
  };
  await skills.onReady!(ctx);
});
afterEach(async () => { history = {}; await rm(root, { recursive: true, force: true }); });

const api = new Proxy({}, { get: (_t, name: string) => (...args: unknown[]) => (skills.handlers![name] as (...a: unknown[]) => unknown)(ctx, ...args) }) as SkillsApi;
async function saveDepartments(list: Department[]): Promise<void> {
  await mkdir(join(root, "crew", "departments"), { recursive: true });
  await writeFile(join(root, "crew", "departments", "departments.json"), JSON.stringify({ version: 1, departments: list }));
}
async function runSkills(conversationId: string): Promise<string[]> {
  const directory = join(root, "runs", randomUUID()); await mkdir(directory, { recursive: true });
  return (await library.forRun(conversationId, directory)).map((path) => path.split("/").at(-1)!.replace(/\.md$/, ""));
}
const plan = (speaker: CrewBot): CrewRunPlan => ({ chat: { kind: "bot", id: speaker.id }, conversationId: speaker.conversationId, prompt: "", speaker, teammates: [] });

it("scopes a granted skill to its departments: in for their bots unless one took it off, out for everyone else, off still wins", () => {
  const departments = [department("d1", "Research", ["nova"]), department("d2", "Sales", ["orin"])];
  const grants = { d1: ["review"] };
  expect([...excludedWithGrants({ off: [], unassigned: [], botId: "nova", grants, departments })]).toEqual([]);
  // A bot's own "Take off this list" beats its department's grant.
  expect([...excludedWithGrants({ off: [], unassigned: ["review"], botId: "nova", grants, departments })]).toEqual(["review"]);
  expect([...excludedWithGrants({ off: [], unassigned: [], botId: "orin", grants, departments })]).toEqual(["review"]);
  expect([...excludedWithGrants({ off: ["review"], unassigned: [], botId: "nova", grants, departments })]).toEqual(["review"]);
  expect([...excludedWithGrants({ off: [], unassigned: [], botId: null, grants, departments })]).toEqual(["review"]);
  // A grant to a department that no longer exists scopes nothing.
  expect([...excludedWithGrants({ off: [], unassigned: [], botId: "orin", grants: { gone: ["review"] }, departments })]).toEqual([]);
});

it("gives a library skill only to the granted department's bots, and an unreadable grants file grants nothing", async () => {
  const [nova, orin] = roster.bots;
  await saveDepartments([department(randomUUID(), "Research", [nova!.id])]);
  const id = JSON.parse(await readFile(join(root, "crew", "departments", "departments.json"), "utf8")).departments[0].id as string;
  await api.create("library", draft);
  await api.assign(`bot:${nova!.id}`, "review", false);
  expect(await runSkills(nova!.conversationId)).toEqual([]);
  expect(await api.setGrant(id, "review", true)).toEqual({ [id]: ["review"] });
  expect(await runSkills(nova!.conversationId)).toEqual(["review"]);
  expect(await runSkills(orin!.conversationId)).toEqual([]);
  expect((await api.snapshot()).grants).toEqual({ [id]: ["review"] });
  expect((await api.bot({ kind: "bot", id: orin!.id })).library.map((item) => item.name)).toEqual([]);
  expect((await api.bot({ kind: "bot", id: nova!.id })).library.map((item) => item.name)).toEqual(["review"]);
  // Taken off Nova's list after the grant: the bot's own choice wins over the department's.
  await api.assign(`bot:${nova!.id}`, "review", false);
  expect(await runSkills(nova!.conversationId)).toEqual([]);
  expect((await api.bot({ kind: "bot", id: nova!.id })).available.map((item) => item.name)).toEqual(["review"]);
  await api.assign(`bot:${nova!.id}`, "review", true);
  await writeFile(join(root, "crew", "skills", GRANTS_FILE), "{ not json");
  expect(await runSkills(orin!.conversationId)).toEqual(["review"]);
  await expect(api.setGrant("missing", "review", true)).rejects.toThrow("no longer exists");
});

it("shares a bot's learned skill with its department on enable: ask offers it, automatic moves it; a busy teammate is told once", async () => {
  const [nova, orin] = roster.bots;
  await saveDepartments([department(randomUUID(), "Research", [nova!.id, orin!.id])]);
  history[orin!.conversationId] = [{ id: "r1", index: 0, events: [] }];
  const propose = skills.tools!(plan(nova!), ctx).find((entry) => entry.name === "skill_propose")!;
  const stage = async () => /proposal ([0-9a-f-]{36})/.exec(textOf(await propose.run({ ...draft }, { plan: plan(nova!), signal: new AbortController().signal })))![1]!;

  await api.setSettings({ shareLearned: "ask" });
  const asked = await api.decide(await stage(), true);
  expect(asked.shareOffer).toMatchObject({ key: `bot:${nova!.id}/review`, departmentName: "Research" });
  expect(await runSkills(orin!.conversationId)).toEqual([]);

  await api.setSettings({ shareLearned: "auto" });
  const shared = await api.decide(await stage(), true);
  expect(shared.notice).toContain("Shared review with Research.");
  expect((await api.snapshot()).items.filter((item) => item.name === "review").map((item) => item.location)).toEqual(["library"]);
  expect(await runSkills(nova!.conversationId)).toEqual(["review"]);
  // Orin's conversation keeps its skill list (prompt cache) and hears about the skill once instead.
  expect(await runSkills(orin!.conversationId)).toEqual([]);
  expect(await skills.context!(plan(orin!), ctx)).toContain('Skill "review"');
  expect(await skills.context!(plan(orin!), ctx) ?? "").not.toContain('Skill "review"');
  expect((await api.settings()).shareLearned).toBe("auto");
});

it("puts a department's team files under departments/<name>", () => {
  expect(departmentFolderPath("Research")).toBe("departments/Research");
  expect(departmentFolderPath("R&D / Labs")).toBe("departments/R&D - Labs");
  expect(departmentFolderPath("..")).toBe("departments/department");
});
