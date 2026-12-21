import { randomUUID } from "node:crypto";
import { access, mkdir, mkdtemp, readFile, readdir, realpath, rename, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, expect, it } from "vitest";
import { sidebarOrder } from "../conversation-order.js";
import { checkedId, ConversationStore, readBytes, workspaceFile } from "./storage.js";

const temporary: string[] = [];
afterEach(async () => { await Promise.all(temporary.splice(0).map((path) => rm(path, { recursive: true, force: true }))); });
async function directory() { const path = await mkdtemp(join(tmpdir(), "exp-desktop-storage-")); temporary.push(path); return path; }
it("numbers forks across a conversation family within one sidebar group", async () => {
  const root = await directory();
  const store = new ConversationStore(join(root, "state"), root);
  await store.load();
  const source = await store.create(root);
  const standalone = await store.create();
  source.title = standalone.title = "Notes";
  const [one, two] = await Promise.all([store.forkConversation(source.id), store.forkConversation(source.id)]);
  expect([one.title, two.title].sort()).toEqual(["Notes (1)", "Notes (2)"]);
  await store.setArchived(two.id, true);
  const three = await store.forkConversation(one.id);
  expect(three).toMatchObject({ title: "Notes (3)", workspace: source.workspace, forkedFrom: { id: one.id, runCount: 0 } });
  const tempFork = await store.forkConversation(standalone.id);
  expect(tempFork.title).toBe("Notes (1)");
  const reopened = new ConversationStore(store.root, root);
  await reopened.load();
  expect((await reopened.forkConversation(three.id)).title).toBe("Notes (4)");
  expect((await reopened.forkConversation(tempFork.id)).title).toBe("Notes (2)");
  const numbered = await reopened.create();
  numbered.title = "Plan (7)";
  expect((await reopened.forkConversation(numbered.id)).title).toBe("Plan (8)");
  const long = await reopened.create(root);
  long.title = "x".repeat(200);
  expect((await reopened.forkConversation(long.id)).title).toBe("x".repeat(196) + " (1)");
  expect((await reopened.forkConversation(long.id)).title).toBe("x".repeat(196) + " (2)");
});

it("persists both drop directions in one project and inserts new forks below their source", async () => {
  const root = await directory();
  const store = new ConversationStore(join(root, "state"), root);
  await store.load();
  const draft = await store.create(root);
  const one = await store.forkConversation(draft.id);
  const two = await store.forkConversation(draft.id);
  const hidden = await store.forkConversation(draft.id);
  const three = await store.forkConversation(draft.id);
  await store.setArchived(hidden.id, true);
  const visible = (value: ConversationStore) => sidebarOrder(value.savedConversations.filter((thread) => !thread.archived && thread.workspace === draft.workspace)).map((thread) => thread.id);
  expect(visible(store)).toEqual([three.id, two.id, one.id]);
  await store.moveConversation(one.id, three.id, "before");
  expect(visible(store)).toEqual([one.id, three.id, two.id]);
  await store.moveConversation(three.id, two.id, "after");
  expect(visible(store)).toEqual([one.id, two.id, three.id]);
  const fork = await store.forkConversation(two.id);
  three.updatedAt = Date.now() + 60_000;
  await store.save();
  const reopened = new ConversationStore(store.root, root);
  await reopened.load();
  expect(visible(reopened)).toEqual([one.id, two.id, fork.id, three.id]);
  await reopened.setArchived(hidden.id, false);
  expect(visible(reopened)).toContain(hidden.id);
  await expect(reopened.moveConversation(one.id, (await reopened.create()).id, "after")).rejects.toThrow("same project");
  await expect(reopened.moveConversation(one.id, (await reopened.create(await directory())).id, "before")).rejects.toThrow("same project");
  await reopened.setArchived(hidden.id, true);
  await expect(reopened.moveConversation(one.id, hidden.id, "after")).rejects.toThrow("visible conversations");
  expect(visible(reopened)).toEqual([one.id, two.id, fork.id, three.id]);
});

it("copies the complete saved context and visible logs into an independent temporary chat", async () => {
  const root = await directory();
  const store = new ConversationStore(join(root, "state"), root);
  await store.load();
  const source = await store.create();
  const run = randomUUID();
  source.runs.push(run);
  const sourceDir = store.directory(source.id);
  const runDir = store.runDirectory(source.id, run);
  await mkdir(runDir);
  const header = { type: "session", version: 3, id: randomUUID(), timestamp: new Date().toISOString(), cwd: source.workspace };
  const entry = JSON.stringify({ type: "compaction", id: "a", parentId: null, summary: "summary".repeat(25_000) });
  const session = `${JSON.stringify(header)}\n${entry}\n`;
  await writeFile(join(sourceDir, "session.jsonl"), session);
  await writeFile(join(runDir, "events.jsonl"), JSON.stringify({ seq: 1, ts: 1, type: "text", delta: "hello" }) + "\n");
  await writeFile(join(runDir, "inbox.jsonl"), "source input");
  await writeFile(join(source.workspace, "notes.txt"), "local artifact");
  const fork = await store.forkConversation(source.id);
  expect(fork).toMatchObject({ temporary: true, forkedFrom: { id: source.id, runCount: 1 }, runs: [run] });
  expect(fork.workspace).not.toBe(source.workspace);
  expect(await readdir(fork.workspace)).toEqual([]);
  const forkFile = join(store.directory(fork.id), "session.jsonl");
  const [first, ...body] = (await readFile(forkFile, "utf8")).split("\n");
  expect(JSON.parse(first!)).toMatchObject({ id: fork.id, cwd: fork.workspace, version: 3, parentSession: join(sourceDir, "session.jsonl") });
  expect(body).toEqual([entry, ""]);
  expect(await readFile(join(sourceDir, "session.jsonl"), "utf8")).toBe(session);
  expect(await readdir(store.runDirectory(fork.id, run))).toEqual(["events.jsonl"]);
  expect(await store.history(fork.id)).toEqual(await store.history(source.id));
  await store.deleteConversation(source.id);
  expect(await readFile(forkFile, "utf8")).toContain(entry);
  expect(await readdir(fork.workspace)).toEqual([]);
});

it("recovers incomplete forks and never publishes a partially copied conversation", async () => {
  const root = await directory();
  const store = new ConversationStore(join(root, "state"), root);
  await store.load();
  const source = await store.create();
  source.runs.push(randomUUID());
  await store.save();
  await expect(store.forkConversation(source.id)).rejects.toThrow("saved model context is missing");
  expect((await readdir(store.root)).sort()).toEqual([source.id, "index.json"].sort());
  const abandoned = randomUUID();
  await mkdir(store.directory(abandoned));
  await writeFile(join(store.root, `.forking-${abandoned}`), "");
  await writeFile(join(store.root, `.forking-${source.id}`), "");
  const reopened = new ConversationStore(store.root, root);
  await reopened.load();
  expect((await readdir(store.root)).sort()).toEqual([source.id, "index.json"].sort());
});

it("forks the visible history of a turn interrupted before a transcript existed", async () => {
  const root = await directory();
  const store = new ConversationStore(join(root, "state"), root);
  await store.load();
  const source = await store.create();
  const run = randomUUID();
  source.runs.push(run);
  const runDirectory = store.runDirectory(source.id, run);
  await mkdir(runDirectory);
  await writeFile(join(runDirectory, "events.jsonl"), JSON.stringify({ seq: 1, ts: 1, type: "run_end", status: "interrupted", turns: 0, costUsd: 0, durationMs: 0 }) + "\n");
  const fork = await store.forkConversation(source.id);
  expect(await store.history(fork.id)).toEqual(await store.history(source.id));
  await expect(access(join(store.directory(fork.id), "session.jsonl"))).rejects.toMatchObject({ code: "ENOENT" });
});

it("persists a conversation without putting credentials in its index", async () => {
  const root = await directory();
  const store = new ConversationStore(join(root, "state"));
  await store.load();
  const created = await store.create(root);
  const reopened = new ConversationStore(store.root);
  await reopened.load();
  expect(reopened.get(created.id).workspace).toBe(created.workspace);
  expect(await readFile(join(store.root, "index.json"), "utf8")).not.toContain("apiKey");
  expect(() => checkedId("../../secret")).toThrow();
});
it("registers a project across restarts without allocating a conversation", async () => {
  const root = await directory();
  const store = new ConversationStore(join(root, "state"));
  await store.load();
  await expect(store.newConversation(root)).rejects.toThrow("Open this project");
  const results = await Promise.all(Array.from({ length: 8 }, () => store.openProject(root)));
  const first = results[0]!;
  expect(results.every((item) => item.workspace === first.workspace && item.latest === null)).toBe(true);
  expect(await readdir(store.root)).toEqual(["projects.json"]);
  const reopened = new ConversationStore(store.root);
  await reopened.load();
  expect(reopened.projects).toEqual([first.workspace]);
  expect(reopened.conversations).toEqual([]);
  expect((await reopened.openProject(root)).latest).toBeNull();
});
it("opens the latest started conversation and preserves older empty folders on disk", async () => {
  const root = await directory();
  const store = new ConversationStore(join(root, "state"));
  await store.load();
  const { workspace } = await store.openProject(root);
  const used = await store.newConversation(workspace);
  used.runs.push(randomUUID());
  const empty = await store.create(workspace);
  const other = await store.create(await directory());
  other.runs.push(randomUUID());
  expect((await store.openProject(root)).latest?.id).toBe(used.id);
  expect(store.savedConversations.map((thread) => thread.id)).not.toContain(empty.id);
  await expect(access(store.directory(empty.id))).resolves.toBeUndefined();
  await store.setArchived(used.id, true);
  expect((await store.openProject(root)).latest).toBeNull();
});
it("groups existing conversations by their saved folder without modifying their history", async () => {
  const root = await directory();
  const store = new ConversationStore(join(root, "state"));
  await store.load();
  const first = await store.create(root);
  const history = await readFile(join(store.root, "index.json"), "utf8");
  const reopened = new ConversationStore(store.root);
  await reopened.load();
  expect(reopened.projects).toEqual([first.workspace]);
  expect(await readFile(join(store.root, "index.json"), "utf8")).toBe(history);
  const registry = join(store.root, "projects.json");
  await expect(readFile(registry)).rejects.toMatchObject({ code: "ENOENT" });
  const another = await directory();
  const opened = await reopened.openProject(another);
  expect(JSON.parse(await readFile(registry, "utf8"))).toEqual([opened.workspace]);
  expect(reopened.projects).toEqual([opened.workspace, first.workspace]);
});
it("archives, restores and deletes a thread while retaining the project and sibling threads", async () => {
  const root = await directory();
  const store = new ConversationStore(join(root, "state"));
  await store.load();
  const { workspace } = await store.openProject(root);
  const first = await store.newConversation(workspace);
  await writeFile(join(store.directory(first.id), "session.jsonl"), "saved thread");
  const source = join(root, "source.txt");
  await writeFile(source, "project file");
  await store.setArchived(first.id, true);
  const sibling = await store.newConversation(workspace);
  expect(sibling.id).not.toBe(first.id);
  const reopened = new ConversationStore(store.root);
  await reopened.load();
  expect(reopened.get(first.id).archived).toBe(true);
  expect(await readFile(join(reopened.directory(first.id), "session.jsonl"), "utf8")).toBe("saved thread");
  await reopened.setArchived(first.id, false);
  expect(reopened.get(first.id).archived).toBe(false);
  await reopened.deleteConversation(first.id);
  await expect(access(reopened.directory(first.id))).rejects.toMatchObject({ code: "ENOENT" });
  expect(await readFile(source, "utf8")).toBe("project file");
  expect(reopened.get(sibling.id).id).toBe(sibling.id);
  await reopened.deleteConversation(sibling.id);
  await reopened.load();
  expect(reopened.projects).toEqual([first.workspace]);
  expect(reopened.conversations).toEqual([]);
});
it("recovers an interrupted delete on either side of the index commit", async () => {
  const root = await directory();
  const store = new ConversationStore(join(root, "state"));
  await store.load();
  const thread = await store.create(root);
  const staged = join(store.root, `.deleting-${thread.id}`);
  await rename(store.directory(thread.id), staged);
  await store.load();
  await expect(access(store.directory(thread.id))).resolves.toBeUndefined();
  await rename(store.directory(thread.id), staged);
  await writeFile(join(store.root, "index.json"), "[]");
  await store.load();
  await expect(access(staged)).rejects.toMatchObject({ code: "ENOENT" });
  await expect(store.deleteConversation("../source")).rejects.toThrow();
});
it("refuses traversal, absolute paths, directories, and links outside a workspace", async () => {
  const root = await directory(); const outside = await directory();
  await writeFile(join(outside, "secret.txt"), "private");
  await symlink(join(outside, "secret.txt"), join(root, "shortcut.txt"));
  await expect(workspaceFile(root, "shortcut.txt")).rejects.toThrow("inside this workspace");
  await expect(workspaceFile(root, join(outside, "secret.txt"))).rejects.toThrow();
  await expect(workspaceFile(root, "../secret.txt")).rejects.toThrow();
  await expect(workspaceFile(root, ".")).rejects.toThrow();
});
it("previews HTML as inert text and refuses oversized files", async () => {
  const root = await directory(); const store = new ConversationStore(join(root, "state"));
  await store.load(); const conversation = await store.create(root);
  await writeFile(join(root, "page.html"), "<script>globalThis.secret = true</script>");
  expect((await store.preview(conversation.id, "page.html")).text).toContain("<script>");
  await writeFile(join(root, "large.txt"), "a".repeat(512 * 1024 + 1));
  await expect(store.preview(conversation.id, "large.txt")).rejects.toThrow("too large");
});
it("preserves all conversations when index saves overlap", async () => {
  const root = await directory(); const store = new ConversationStore(join(root, "state"));
  await store.load();
  const created = await Promise.all(Array.from({ length: 10 }, () => store.create(root)));
  const reopened = new ConversationStore(store.root); await reopened.load();
  expect(reopened.conversations.map((item) => item.id).sort()).toEqual(created.map((item) => item.id).sort());
});
it("bounds total history bytes while preserving recent turns and ordered gaps", async () => {
  const root = await directory(); const store = new ConversationStore(join(root, "state"));
  await store.load(); const conversation = await store.create(root);
  for (let index = 0; index < 3; index += 1) {
    const id = randomUUID(); conversation.runs.push(id);
    const path = store.runDirectory(conversation.id, id); await mkdir(path);
    await writeFile(join(path, "events.jsonl"), `${JSON.stringify({ seq: 1, ts: index, type: "text", delta: "x".repeat(12 * 1024 * 1024) })}\n`);
  }
  const history = await store.history(conversation.id);
  expect(history.map((turn) => turn.id)).toEqual(conversation.runs);
  expect(history.map((turn) => turn.index)).toEqual([0, 1, 2]);
  expect(history[0]?.loadError).toContain("display limit");
  expect(history.map((turn) => turn.events.length)).toEqual([0, 1, 1]);
  expect(history.slice(1).every((turn) => !turn.loadError)).toBe(true);
});
it("bounds event counts even when many small events fit the byte limit", async () => {
  const root = await directory(); const store = new ConversationStore(join(root, "state"));
  await store.load(); const conversation = await store.create(root);
  for (let index = 0; index < 3; index += 1) {
    const id = randomUUID(); conversation.runs.push(id);
    const path = store.runDirectory(conversation.id, id); await mkdir(path);
    await writeFile(join(path, "events.jsonl"), Array.from({ length: 10_000 }, (_, seq) => JSON.stringify({ seq, ts: 1, type: "text", delta: "x" })).join("\n"));
  }
  const history = await store.history(conversation.id);
  expect(history[0]?.loadError).toContain("display limit");
  expect(history.map((turn) => turn.events.length)).toEqual([0, 10_000, 10_000]);
});
it("keeps smaller older turns when a turn exceeds the remaining event budget", async () => {
  const root = await directory(); const store = new ConversationStore(join(root, "state"));
  await store.load(); const conversation = await store.create(root);
  for (const count of [1, 20_001, 500]) {
    const id = randomUUID(); conversation.runs.push(id);
    const path = store.runDirectory(conversation.id, id); await mkdir(path);
    await writeFile(join(path, "events.jsonl"), Array.from({ length: count }, (_, seq) => JSON.stringify({ seq, ts: 1, type: "text", delta: "x" })).join("\n"));
  }
  const history = await store.history(conversation.id);
  expect(history.map((turn) => turn.events.length)).toEqual([1, 0, 500]);
  expect(history[1]?.loadError).toContain("display limit");
  expect(history[0]?.loadError).toBeUndefined();
});
it.each([5, 100])("reads short chunks until EOF or capacity %s", async (capacity) => {
  const source = Buffer.from("complete file contents");
  let position = 0;
  const file = { read: async (buffer: Buffer, offset: number, length: number) => {
    const bytesRead = source.copy(buffer, offset, position, Math.min(position + 3, position + length));
    position += bytesRead;
    return { bytesRead };
  } };
  expect(await readBytes(file, capacity)).toEqual(source.subarray(0, capacity));
  expect(position).toBe(Math.min(capacity, source.length));
});

it("preserves project-free chat history across temp cleanup, and deletes only its working files", async () => {
  const root = await directory();
  const store = new ConversationStore(join(root, "state"), root);
  await store.load();
  const [first, second] = await Promise.all([store.newConversation(), store.newConversation()]);
  expect(first.temporary).toBe(true);
  expect(first.workspace).not.toBe(second.workspace);
  expect(store.projects).toEqual([]);
  await writeFile(join(first.workspace, "note.txt"), "first");
  await writeFile(join(second.workspace, "note.txt"), "second");
  await writeFile(join(store.directory(first.id), "session.jsonl"), "thread history");
  await store.setArchived(first.id, true);
  const reopened = new ConversationStore(store.root, root);
  await reopened.load();
  expect(reopened.projects).toEqual([]);
  expect(reopened.get(first.id).archived).toBe(true);
  expect(await readFile(join(await reopened.workingDirectory(first.id), "note.txt"), "utf8")).toBe("first");
  await reopened.setArchived(first.id, false);
  await rm(first.workspace, { recursive: true });
  expect(await reopened.workingDirectory(first.id)).toBe(first.workspace);
  await expect(access(join(first.workspace, "note.txt"))).rejects.toMatchObject({ code: "ENOENT" });
  expect(await readFile(join(reopened.directory(first.id), "session.jsonl"), "utf8")).toBe("thread history");
  await reopened.deleteConversation(first.id);
  await expect(access(first.workspace)).rejects.toMatchObject({ code: "ENOENT" });
  await expect(access(reopened.directory(first.id))).rejects.toMatchObject({ code: "ENOENT" });
  expect(await readFile(join(second.workspace, "note.txt"), "utf8")).toBe("second");
});

it("rejects redirected temporary folders and finishes staged cleanup without following symlinks", async () => {
  const root = await directory();
  const store = new ConversationStore(join(root, "state"), root);
  await store.load();
  const thread = await store.newConversation();
  const project = join(root, "project");
  await mkdir(project);
  await writeFile(join(project, "keep.txt"), "keep");
  await rm(thread.workspace, { recursive: true });
  await symlink(project, thread.workspace);
  await expect(store.workingDirectory(thread.id)).rejects.toThrow("private directory");
  const staged = join(store.root, `.deleting-${thread.id}`);
  await rename(store.directory(thread.id), staged);
  await writeFile(join(store.root, "index.json"), "[]");
  await store.load();
  await expect(access(staged)).rejects.toMatchObject({ code: "ENOENT" });
  await expect(access(thread.workspace)).rejects.toMatchObject({ code: "ENOENT" });
  expect(await readFile(join(project, "keep.txt"), "utf8")).toBe("keep");
});

it("points a private chat at a project folder and back, keeping it across a reload", async () => {
  const root = await directory();
  await mkdir(join(root, "project"));
  const project = await realpath(join(root, "project"));
  const store = new ConversationStore(join(root, "state"), root);
  await store.load();
  const chat = await store.create();
  const scratch = await store.workingDirectory(chat.id);
  await store.setWorkspace(chat.id, project);
  expect(await store.workingDirectory(chat.id)).toBe(project);
  const reopened = new ConversationStore(store.root, root);
  await reopened.load();
  expect(reopened.get(chat.id)).toMatchObject({ workspace: project });
  expect(reopened.get(chat.id).temporary).toBeUndefined();
  await reopened.setWorkspace(chat.id, null);
  expect(await reopened.workingDirectory(chat.id)).toBe(scratch);
  await expect(reopened.setWorkspace(chat.id, join(root, "missing"))).rejects.toThrow();
});

it("reloads a chat that uses two accounts of the same connector", async () => {
  const root = await directory();
  const store = new ConversationStore(join(root, "state"), root);
  await store.load();
  const chat = await store.create();
  await store.setConnectors(chat.id, [{ id: "github", connectionId: "11111111-1111-4111-8111-111111111111" }, { id: "github", connectionId: "22222222-2222-4222-8222-222222222222" }]);
  const reopened = new ConversationStore(store.root, root);
  await reopened.load();
  expect(reopened.get(chat.id).connectors).toHaveLength(2);
});
