import { randomUUID } from "node:crypto";
import { access, mkdir, mkdtemp, readFile, rename, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, expect, it } from "vitest";
import { checkedId, ConversationStore, readBytes, workspaceFile } from "./storage.js";

const temporary: string[] = [];
afterEach(async () => { await Promise.all(temporary.splice(0).map((path) => rm(path, { recursive: true, force: true }))); });
async function directory() { const path = await mkdtemp(join(tmpdir(), "exp-desktop-storage-")); temporary.push(path); return path; }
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
it("reuses an empty project conversation across repeated clicks and restarts", async () => {
  const root = await directory();
  const store = new ConversationStore(join(root, "state"));
  await store.load();
  await expect(store.newConversation(root)).rejects.toThrow("Open this project");
  const [first, again] = await Promise.all([store.openProject(root), store.openProject(root)]);
  expect(again.id).toBe(first.id);
  expect((await store.newConversation(first.workspace)).id).toBe(first.id);
  first.runs.push(randomUUID());
  const second = await store.newConversation(first.workspace);
  expect(second.id).not.toBe(first.id);
  expect((await store.openProject(root)).id).toBe(second.id);
  const reopened = new ConversationStore(store.root);
  await reopened.load();
  expect(reopened.projects).toEqual([first.workspace]);
  expect((await reopened.newConversation(first.workspace)).id).toBe(second.id);
  expect(reopened.conversations.map((item) => item.id)).toEqual([second.id, first.id]);
});
it("creates just one empty conversation for concurrent project clicks", async () => {
  const root = await directory();
  const store = new ConversationStore(join(root, "state"));
  await store.load();
  const used = await store.openProject(root);
  used.runs.push(randomUUID());
  const results = await Promise.all(Array.from({ length: 8 }, () => store.newConversation(used.workspace)));
  expect(new Set(results.map((thread) => thread.id)).size).toBe(1);
  expect(store.conversations).toHaveLength(2);
});
it("prefers the selected draft and skips other projects, archived chats, and pending sends", async () => {
  const root = await directory();
  const store = new ConversationStore(join(root, "state"));
  await store.load();
  const first = await store.openProject(root);
  const other = await store.openProject(await directory());
  const duplicate = await store.create(first.workspace);
  expect((await store.newConversation(first.workspace, { selectedId: first.id })).id).toBe(first.id);
  expect((await store.newConversation(first.workspace, { selectedId: other.id })).id).toBe(duplicate.id);
  await store.setArchived(duplicate.id, true);
  expect((await store.newConversation(first.workspace)).id).toBe(first.id);
  const next = await store.newConversation(first.workspace, { sendingId: first.id });
  expect([first.id, duplicate.id, other.id]).not.toContain(next.id);
  expect(next.workspace).toBe(first.workspace);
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
  const first = await store.openProject(root);
  await writeFile(join(store.directory(first.id), "session.jsonl"), "saved thread");
  const source = join(root, "source.txt");
  await writeFile(source, "project file");
  await store.setArchived(first.id, true);
  const sibling = await store.openProject(root);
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
  const thread = await store.openProject(root);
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
