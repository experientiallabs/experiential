import { randomUUID } from "node:crypto";
import { mkdir, mkdtemp, readdir, readFile, realpath, rm, stat, symlink, utimes, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import type { Conversation, DesktopEvent } from "../../shared.js";
import { CrewRosterStore, type CrewHost } from "../crew.js";
import type { RunListener } from "../service.js";
import { cleanName, cleanRelative, confined, diffSnapshots, snapshot, unsettledPaths } from "./files-paths.js";
import { files } from "./files.js";
import { makePdf } from "./files.fixture.js";
import { CrewFeatureHost } from "./host.js";
import { teamFilesDir } from "./knowledge-io.js";
import type { CrewAppServices } from "./services.js";
import { testServices } from "./services.js";

let root: string;
let roster: CrewRosterStore;
let events: DesktopEvent[];
let handlers: Map<string, (...args: unknown[]) => unknown>;
let listeners: RunListener[];
let services: CrewAppServices;
const conversations = new Map<string, Conversation>();
const work = (id: string) => join(root, "work", id);

beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), "crew-files-"));
  events = []; handlers = new Map(); listeners = [];
  const host: CrewHost = {
    store: {
      newConversation: async () => {
        const conversation: Conversation = { id: randomUUID(), title: "New conversation", workspace: root, updatedAt: 0, runs: [], connectors: [] };
        conversations.set(conversation.id, conversation);
        await mkdir(work(conversation.id), { recursive: true });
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
    changed: () => {},
  };
  roster = new CrewRosterStore(join(root, "crew"), host);
  await roster.load();
  services = testServices({
    workingDirectory: async (id) => work(id), gateway: async () => null,
    skillLibrary: { list: vi.fn(), read: vi.fn(), save: vi.fn(), remove: vi.fn() } as unknown as CrewAppServices["skillLibrary"],
    reveal: vi.fn(async () => {}), openPath: vi.fn(async () => {}), pickFiles: vi.fn(async () => []), pickSaveTarget: vi.fn(async () => null), confirm: vi.fn(async () => true),
  });
});
afterEach(async () => { await rm(root, { recursive: true, force: true }); });

async function start() {
  const app = new CrewFeatureHost([files], {
    root: join(root, "crew"), roster, emit: (event) => events.push(event), listen: (listener) => listeners.push(listener),
    handle: (channel, action) => { handlers.set(channel, action); }, send: vi.fn(), services,
  });
  await app.start();
  return app;
}
const call = <T>(name: string, ...args: unknown[]) => handlers.get(`desktop:crew-files:${name}`)!(...args) as Promise<T>;
const bot = (name: string) => ({ name, role: "", personality: "", model: "m", color: "green" as const });
const team = () => teamFilesDir({ dataDir: join(root, "crew", "files") });

/** Runs a fake turn: extend (as Crew does before sending), start, the work, then end. */
async function turn(app: CrewFeatureHost, plan: Parameters<CrewFeatureHost["extend"]>[0], work: () => Promise<void>) {
  await app.extend(plan);
  const run = { conversationId: plan.conversationId, runId: randomUUID() };
  for (const listener of listeners) listener.started?.(run);
  await new Promise((resolve) => setTimeout(resolve, 50));
  await new Promise((resolve) => setTimeout(resolve, 20));
  await work();
  for (const listener of listeners) listener.ended?.({ ...run, status: "complete" });
}

it("keeps relative paths inside the folder and refuses links out of it", async () => {
  expect(cleanRelative("./notes//plan.md")).toBe("notes/plan.md");
  expect(cleanRelative("")).toBe("");
  for (const bad of ["../x", "/etc/passwd", "a/../../b", "C:/x", ".env", "a/.git/config", "nul\u0000"]) expect(() => cleanRelative(bad)).toThrow();
  expect(() => cleanName("a/b")).toThrow(/slash/);
  const folder = join(root, "f");
  await mkdir(folder);
  await symlink(tmpdir(), join(folder, "out"));
  await expect(confined(folder, "out/secret")).rejects.toThrow(/Links/);
  expect(diffSnapshots(new Map([["a", "1:1"], ["b", "1:1"]]), new Map([["a", "2:1"], ["c", "1:1"]]))).toEqual({ created: ["c"], changed: ["a"], deleted: ["b"] });
});

it("never trusts a file written in the last two seconds as unchanged: same mtime and size, other content, counts as changed", async () => {
  const dir = join(root, "settle");
  await mkdir(dir, { recursive: true });
  await writeFile(join(dir, "a.txt"), "aaaa");
  await writeFile(join(dir, "b.txt"), "bbbb");
  const info = await stat(join(dir, "a.txt"));
  const before = await snapshot(dir, info.mtimeMs + 500);
  expect([...unsettledPaths(before)].sort()).toEqual(["a.txt", "b.txt"]);
  // A second write within the same coarse clock tick: same size, same mtime, new content.
  await writeFile(join(dir, "a.txt"), "AAAA");
  await utimes(join(dir, "a.txt"), info.atime, info.mtime);
  const after = await snapshot(dir, info.mtimeMs + 10_000, unsettledPaths(before));
  expect(diffSnapshots(before, after)).toEqual({ created: [], changed: ["a.txt"], deleted: [] });
  // Settled on both sides: the plain stamp is trusted.
  const settledBefore = await snapshot(dir, info.mtimeMs + 10_000);
  expect(unsettledPaths(settledBefore).size).toBe(0);
  expect(diffSnapshots(settledBefore, await snapshot(dir, info.mtimeMs + 20_000)).changed).toEqual([]);
});

it("credits a run's file changes to the bot that answered, in its own folder and in a channel's", async () => {
  const app = await start();
  const nova = await roster.saveBot(null, bot("Nova"));
  const orin = await roster.saveBot(null, bot("Orin"));
  const channel = await roster.saveChannel(null, { name: "Launch", leadId: nova.id, memberIds: [orin.id] });
  await writeFile(join(work(nova.conversationId), "old.txt"), "before");

  await turn(app, { chat: { kind: "bot", id: nova.id }, conversationId: nova.conversationId, prompt: "", speaker: nova, teammates: [] },
    () => writeFile(join(work(nova.conversationId), "hello.md"), "# Hi"));
  await turn(app, { chat: { kind: "channel", id: channel.id }, conversationId: channel.conversationId, prompt: "", speaker: orin, teammates: [nova], channel },
    async () => { await mkdir(join(work(channel.conversationId), "docs")); await writeFile(join(work(channel.conversationId), "docs/plan.md"), "plan"); });

  await vi.waitFor(async () => expect((await call<{ path: string }[]>("activity", null)).length).toBe(2));
  const novaFolder = await call<{ files: { path: string; last?: { by: unknown } }[] }>("list", `bot:${nova.id}`);
  expect(novaFolder.files.map((file) => file.path)).toEqual(["hello.md", "old.txt"]);
  expect(novaFolder.files[0]!.last?.by).toEqual({ kind: "bot", id: nova.id, name: "Nova" });
  expect(novaFolder.files[1]!.last).toBeUndefined();
  const orinLibrary = await call<{ label: string; files: { path: string }[] }[]>("library", orin.id);
  expect(orinLibrary.map((group) => [group.label, group.files.map((file) => file.path)])).toEqual([["Its folder", []], ["In Launch", ["docs/plan.md"]]]);
  const novaLibrary = await call<{ label: string }[]>("library", nova.id);
  expect(novaLibrary.map((group) => group.label)).toEqual(["Its folder"]);
  expect(events).toContainEqual(expect.objectContaining({ type: "crew-feature", feature: "files", name: "changed" }));
});

it("gives every bot read-only team tools, and the write tool only when its setting is on", async () => {
  const app = await start();
  const nova = await roster.saveBot(null, bot("Nova"));
  await mkdir(join(team(), "templates"), { recursive: true });
  await writeFile(join(team(), "brief.md"), "Ship on Friday.");
  await writeFile(join(team(), "report.pdf"), makePdf([["Q3 numbers"]]));
  const plan = () => ({ chat: { kind: "bot" as const, id: nova.id }, conversationId: nova.conversationId, prompt: "", speaker: roster.roster().bots[0]!, teammates: [] });
  let additions = await app.extend(plan());
  expect(additions.instructions).toContain(team());
  expect(additions.instructions).toContain("read-only for you");
  let [session] = additions.tools!;
  expect(session!.tools.map((tool) => tool.name)).toEqual(["team_files_list", "team_files_read"]);
  const confirm = vi.fn(async () => true), signal = new AbortController().signal;
  expect(await session!.call("team_files_list", {}, signal, confirm)).toMatch(/brief\.md {2}15 B/);
  expect(await session!.call("team_files_read", { path: "brief.md" }, signal, confirm)).toBe("Ship on Friday.");
  expect(await session!.call("team_files_read", { path: "report.pdf" }, signal, confirm)).toContain("Q3 numbers");
  await expect(session!.call("team_files_read", { path: "../../roster.json" }, signal, confirm)).rejects.toThrow(/inside the folder/);
  expect(confirm).not.toHaveBeenCalled();

  await call("setCanEditTeam", nova.id, true);
  additions = await app.extend(plan());
  [session] = additions.tools!;
  expect(session!.tools.map((tool) => tool.name)).toEqual(["team_files_list", "team_files_read", "team_files_write"]);
  expect(await session!.call("team_files_write", { path: "notes/today.md", content: "Done." }, signal, confirm)).toBe("Created notes/today.md in the team files.");
  expect(await session!.call("team_files_write", { path: "notes/today.md", content: " More.", mode: "append" }, signal, confirm)).toBe("Updated notes/today.md in the team files.");
  expect(await readFile(join(team(), "notes/today.md"), "utf8")).toBe("Done. More.");
  await expect(session!.call("team_files_write", { path: "templates/x.md", content: "" }, signal, confirm)).rejects.toThrow(/read-only/);
  await expect(session!.call("team_files_write", { path: "brief.md", content: "", mode: "create" }, signal, confirm)).rejects.toThrow(/already exists/);
  const log = await call<{ path: string; action: string; by: { name?: string } }[]>("activity", "team");
  expect(log.map((entry) => [entry.path, entry.action, entry.by.name])).toEqual([["notes/today.md", "changed", "Nova"], ["notes/today.md", "created", "Nova"]]);
});

it("never lends the lead's team_files_write to a teammate whose own setting is off", async () => {
  const app = await start();
  const nova = await roster.saveBot(null, bot("Nova"));
  const orin = await roster.saveBot(null, bot("Orin"));
  const wren = await roster.saveBot(null, bot("Wren"));
  await call("setCanEditTeam", nova.id, true);
  await call("setCanEditTeam", wren.id, true);
  const byId = (id: string) => roster.roster().bots.find((entry) => entry.id === id)!;
  const additions = await app.extend({ chat: { kind: "bot", id: nova.id }, conversationId: nova.conversationId, prompt: "", speaker: byId(nova.id), teammates: [byId(orin.id), byId(wren.id)] });
  expect(additions.tools![0]!.tools.map((tool) => tool.name)).toContain("team_files_write");
  expect(additions.teammateExcludedTools).toEqual({ [orin.id]: ["team_files_write"] });
  expect(additions.teammateInstructions?.[orin.id]).toContain("read-only for you");
  expect(additions.teammateInstructions?.[wren.id] ?? "").not.toContain("read-only");
});

it("lets the person upload, organize, preview, download and delete team files", async () => {
  await start();
  const source = join(root, "upload.csv");
  await writeFile(source, "a,b\n1,2\n");
  vi.mocked(services.pickFiles).mockResolvedValueOnce([source]).mockResolvedValueOnce([source]);
  expect(await call("upload", "")).toEqual(["upload.csv"]);
  expect(await call("upload", "")).toEqual(["upload (2).csv"]);
  expect(await call("makeFolder", "", "Specs")).toBe("Specs");
  await expect(call("makeFolder", "", "Specs")).rejects.toThrow(/already here/);
  expect(await call("uploadBytes", "Specs", "deck.txt", new TextEncoder().encode("slides"))).toBe("Specs/deck.txt");
  expect(await call("rename", "Specs", "Plans")).toBe("Plans");
  expect(await call("preview", "team", "Plans/deck.txt")).toMatchObject({ kind: "text", text: "slides" });
  expect(await call("preview", "team", "upload.csv")).toMatchObject({ kind: "table", table: { rows: [["a", "b"], ["1", "2"]] } });
  const listing = await call<{ files: { path: string; last?: { action: string; by: { kind: string } } }[]; folders: string[] }>("list", "team");
  expect(listing.folders).toEqual(["Plans"]);
  expect(listing.files.find((file) => file.path === "Plans/deck.txt")?.last).toMatchObject({ action: "uploaded", by: { kind: "person" } });
  expect((await stat(join(team(), "Plans/deck.txt"))).mode & 0o777).toBe(0o600);

  const target = join(root, "copy.csv");
  vi.mocked(services.pickSaveTarget).mockResolvedValueOnce(target);
  expect(await call("download", "team", "upload.csv")).toBe(target);
  expect(await readFile(target, "utf8")).toBe("a,b\n1,2\n");
  await writeFile(join(team(), "run.sh"), "echo hi");
  await call("download", "team", "run.sh");
  expect(services.pickSaveTarget).toHaveBeenLastCalledWith({ title: "Save a copy", defaultName: "run.sh.txt" });
  await expect(call("open", "team", "run.sh")).rejects.toThrow(/could run a program/);
  await call("reveal", "team", "upload.csv");
  expect(services.reveal).toHaveBeenCalledWith(join(await realpath(team()), "upload.csv"));

  vi.mocked(services.confirm).mockResolvedValueOnce(false);
  expect(await call("remove", "Plans")).toBe(false);
  expect(await call("remove", "Plans")).toBe(true);
  expect(services.confirm).toHaveBeenLastCalledWith("Delete Plans?", expect.stringContaining("can't be undone"), "Delete");
  await expect(stat(join(team(), "Plans"))).rejects.toThrow();
  await expect(call("rename", "../x", "y")).rejects.toThrow(/inside the folder/);
});

it("keeps comments on files and lines, and moves them with a rename", async () => {
  await start();
  await mkdir(team(), { recursive: true });
  await writeFile(join(team(), "a.md"), "one\ntwo\n");
  const comment = await call<{ id: string }>("addComment", "team", "a.md", 2, "Make this shorter");
  await expect(call("addComment", "team", "a.md", 0, "x")).rejects.toThrow(/line/);
  await expect(call("addComment", "team", "missing.md", null, "x")).rejects.toThrow(/no longer exists/);
  await call("setComment", comment.id, "inserted");
  await call("rename", "a.md", "b.md");
  expect(await call("comments", "team")).toEqual([expect.objectContaining({ path: "b.md", line: 2, text: "Make this shorter", state: "inserted" })]);
  await call("removeComment", comment.id);
  expect(await call("comments", null)).toEqual([]);
});

it("previews by kind with size limits", async () => {
  await start();
  const nova = await roster.saveBot(null, bot("Nova"));
  const dir = work(nova.conversationId);
  await writeFile(join(dir, "a.png"), Buffer.from([0x89, 0x50]));
  await writeFile(join(dir, "app.ts"), "const a = 1;\n");
  await writeFile(join(dir, "blob.bin"), Buffer.from([0, 1, 2]));
  await writeFile(join(dir, "big.md"), Buffer.alloc(3 * 1024 * 1024, 97));
  const root = `bot:${nova.id}`;
  expect(await call("preview", root, "a.png")).toMatchObject({ kind: "image", dataUrl: "data:image/png;base64,iVA=" });
  expect(await call("preview", root, "app.ts")).toMatchObject({ kind: "code", language: "TypeScript" });
  expect(await call("preview", root, "blob.bin")).toMatchObject({ kind: "none", reason: expect.stringMatching(/No preview/) });
  expect(await call("preview", root, "big.md")).toMatchObject({ kind: "none", reason: expect.stringMatching(/Too large/) });
  await expect(call("preview", "bot:nope", "a.png")).rejects.toThrow(/Choose a folder/);
});

it("keeps the earlier copy of a text file a run changed, and tells shared files from the rest", async () => {
  const app = await start();
  const nova = await roster.saveBot(null, bot("Nova"));
  const dir = work(nova.conversationId);
  await writeFile(join(dir, "notes.md"), "one\ntwo\n");
  await writeFile(join(dir, "draft.txt"), "x");
  services.history = vi.fn(async () => [{ id: "r", index: 0, events: [{ seq: 1, ts: 0, type: "text" as const, delta: "I updated `notes.md` for you." }] }]);
  const plan = { chat: { kind: "bot" as const, id: nova.id }, conversationId: nova.conversationId, prompt: "", speaker: nova, teammates: [] };
  await turn(app, plan, () => writeFile(join(dir, "notes.md"), "one\nTWO\nthree\n"));
  await vi.waitFor(async () => expect(await call("changes", `bot:${nova.id}`, "notes.md")).toMatchObject({ before: "one\ntwo\n", after: "one\nTWO\nthree\n", by: { name: "Nova" } }));
  const listing = await call<{ files: { path: string; shared?: boolean; last?: { changes?: boolean } }[] }>("list", `bot:${nova.id}`);
  expect(listing.files.find((file) => file.path === "notes.md")).toMatchObject({ shared: true, last: { changes: true } });
  expect(listing.files.find((file) => file.path === "draft.txt")?.shared).toBe(false);
  expect(await call("changes", `bot:${nova.id}`, "draft.txt")).toBeNull();
});

it("keeps an attachment's text as sent outside the pruned copies, compares it with the bot's edit, and drops it with the bot", async () => {
  const app = await start();
  const nova = await roster.saveBot(null, bot("Nova"));
  const dir = work(nova.conversationId);
  await mkdir(join(dir, "attachments"), { recursive: true });
  await writeFile(join(dir, "attachments", "draft.txt"), "sent\n");
  const plan = { chat: { kind: "bot" as const, id: nova.id }, conversationId: nova.conversationId, prompt: "", speaker: nova, teammates: [] };
  await turn(app, plan, () => writeFile(join(dir, "attachments", "draft.txt"), "edited\n"));
  await vi.waitFor(async () => expect(await call("original", `bot:${nova.id}`, "attachments/draft.txt")).toEqual({ before: "sent\n", after: "edited\n" }));
  // Pruning the earlier copies (300 at most) never reaches the original.
  await rm(join(root, "crew", "files", "previous"), { recursive: true, force: true });
  expect(await call("original", `bot:${nova.id}`, "attachments/draft.txt")).toEqual({ before: "sent\n", after: "edited\n" });
  const listing = await call<{ files: { path: string; original?: boolean }[] }>("list", `bot:${nova.id}`);
  expect(listing.files.find((file) => file.path === "attachments/draft.txt")?.original).toBe(true);
  // A second run does not replace the original with the edited text.
  await turn(app, plan, () => writeFile(join(dir, "attachments", "draft.txt"), "again\n"));
  await vi.waitFor(async () => expect(await call("original", `bot:${nova.id}`, "attachments/draft.txt")).toEqual({ before: "sent\n", after: "again\n" }));
  // Removing the bot drops its kept originals.
  await new Promise((resolve) => setTimeout(resolve, 100));
  await roster.removeBot(nova.id, true);
  await vi.waitFor(async () => expect(await readdir(join(root, "crew", "files", "originals"))).toEqual([]));
});

it("names a bot's working folder, asks before moving it and remembers chosen folders", async () => {
  await start();
  const nova = await roster.saveBot(null, bot("Nova"));
  const chat = { kind: "bot", id: nova.id };
  expect(await call("folderInfo", chat)).toMatchObject({ kind: "project", recent: [] });
  const project = join(root, "project");
  await mkdir(project);
  vi.mocked(services.confirm).mockResolvedValueOnce(false);
  expect(await call("confirmFolder", chat, { kind: "project", path: project })).toBe(false);
  expect(services.confirm).toHaveBeenLastCalledWith("Move Nova to project?", expect.stringContaining("Files it already made stay where they are"), "Move");
  services.workingDirectory = async () => project;
  await call("folderChanged", chat, { kind: "project", path: project });
  services.workingDirectory = async (id) => work(id);
  expect((await call<{ recent: string[] }>("folderInfo", chat)).recent).toEqual([await realpath(project)]);
  await expect(call("folderInfo", { kind: "bot", id: "nope" })).rejects.toThrow(/Choose a bot/);
});

it("resolves a file a chat names: its folder's viewer inside, a path panel outside, keys refused", async () => {
  await start();
  const nova = await roster.saveBot(null, bot("Nova"));
  const dir = work(nova.conversationId);
  await writeFile(join(dir, "notes.md"), "# Notes\n");
  await writeFile(join(root, "plan.txt"), "plan");
  await mkdir(join(root, ".ssh"));
  await writeFile(join(root, ".ssh", "id_rsa"), "secret");
  expect(await call("chatFile", nova.conversationId, { kind: "bot", id: nova.id }, "notes.md")).toEqual({ kind: "inside", root: `bot:${nova.id}`, path: "notes.md" });
  expect(await call("chatFile", nova.conversationId, null, join(dir, "notes.md"))).toEqual({ kind: "inside", root: `bot:${nova.id}`, path: "notes.md" });
  const plan = join(await realpath(root), "plan.txt");
  expect(await call("chatFile", nova.conversationId, null, "../../plan.txt")).toEqual({ kind: "outside", path: plan, exists: true });
  expect(await call("chatFile", nova.conversationId, null, join(root, ".ssh", "id_rsa"))).toMatchObject({ kind: "outside", refused: true });
  // A conversation that is not a bot's or channel's own (a thread) keeps its files under its own key.
  const thread = randomUUID();
  await mkdir(work(thread), { recursive: true });
  await writeFile(join(work(thread), "a.txt"), "a");
  expect(await call("chatFile", thread, null, "a.txt")).toEqual({ kind: "inside", root: `chat:${thread}`, path: "a.txt" });
  expect(await call("preview", `chat:${thread}`, "a.txt")).toMatchObject({ kind: "text", text: "a" });

  await call("outside", nova.conversationId, "../../plan.txt", "reveal");
  expect(services.reveal).toHaveBeenCalledWith(plan);
  await expect(call("outside", nova.conversationId, join(root, ".ssh", "id_rsa"), "open")).rejects.toThrow(/keys, passwords/);
  await expect(call("outside", nova.conversationId, join(root, ".ssh", "id_rsa"), "save")).rejects.toThrow(/keys, passwords/);
  vi.mocked(services.pickSaveTarget).mockResolvedValueOnce(join(root, "copy.txt"));
  expect(await call("outside", nova.conversationId, "../../plan.txt", "save")).toBe(join(root, "copy.txt"));
  expect(await readFile(join(root, "copy.txt"), "utf8")).toBe("plan");
});

it("saves a table as CSV and keeps a comment's selected words", async () => {
  await start();
  await mkdir(team(), { recursive: true });
  await writeFile(join(team(), "people.tsv"), "name\tnote\nAda\tsays \"hi\", twice\n");
  vi.mocked(services.pickSaveTarget).mockResolvedValueOnce(join(root, "people.csv"));
  expect(await call("saveTable", "team", "people.tsv", 0)).toBe(join(root, "people.csv"));
  expect(vi.mocked(services.pickSaveTarget).mock.calls.at(-1)?.[0]).toMatchObject({ defaultName: "people.csv" });
  expect(await readFile(join(root, "people.csv"), "utf8")).toBe("name,note\r\nAda,\"says \"\"hi\"\", twice\"\r\n");
  await writeFile(join(team(), "hello.md"), "# Hello\n\nFirst draft of the plan.\n");
  const comment = await call<{ quote: string; anchor: { kind: string } }>("addComment", "team", "hello.md", 3, "Rewrite", { quote: "First draft", anchor: { kind: "passage" } });
  expect(comment).toMatchObject({ quote: "First draft", anchor: { kind: "passage" }, line: 3 });
  await expect(call("addComment", "team", "hello.md", null, "x", { quote: "", anchor: { kind: "passage" } })).rejects.toThrow(/Select/);
  await expect(call("addComment", "team", "hello.md", null, "x", { quote: "a", anchor: { kind: "elsewhere" } })).rejects.toThrow(/where/);
  expect(await call("addComment", "team", "hello.md", null, "Page note", { quote: "plan", anchor: { kind: "page", page: 2 } })).toMatchObject({ anchor: { kind: "page", page: 2 } });
});
