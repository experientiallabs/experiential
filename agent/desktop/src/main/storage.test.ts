import { mkdtemp, readFile, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, expect, it } from "vitest";
import { checkedId, ConversationStore, workspaceFile } from "./storage.js";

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
