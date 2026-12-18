import { mkdir, mkdtemp, readFile, rm, stat, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, expect, it } from "vitest";
import { emptyMeta } from "../../../crew-chat-branches.js";
import { ConversationMetaStore } from "./meta.js";

const ID = "11111111-2222-4333-8444-555555555555";
let root: string;
beforeEach(async () => { root = join(await mkdtemp(join(tmpdir(), "crew-meta-")), "conversations"); });
afterEach(async () => { await rm(join(root, ".."), { recursive: true, force: true }); });

it("starts empty and refuses an unsafe id", async () => {
  const store = new ConversationMetaStore(root);
  expect(await store.read(ID)).toEqual({ version: 1, meta: emptyMeta(), session: {} });
  expect(() => store.pathOf("../escape")).toThrow();
});

it("persists a change, readable only by the user, and reloads it", async () => {
  const store = new ConversationMetaStore(root);
  const value = await store.change(ID, (saved) => {
    saved.meta.active = "run-a";
    saved.session["run-a"] = { base: null, leaf: "e1" };
    return 7;
  });
  expect(value).toBe(7);
  expect((await stat(store.pathOf(ID))).mode & 0o777).toBe(0o600);
  expect((await stat(root)).mode & 0o777).toBe(0o700);
  const fresh = new ConversationMetaStore(root);
  expect(await fresh.read(ID)).toEqual({ version: 1, meta: { ...emptyMeta(), active: "run-a" }, session: { "run-a": { base: null, leaf: "e1" } } });
});

it("serializes changes of one conversation", async () => {
  const store = new ConversationMetaStore(root);
  const order: number[] = [];
  const add = (n: number, wait: number) => store.change(ID, async (saved) => {
    await new Promise((resolve) => setTimeout(resolve, wait));
    order.push(n);
    saved.meta.reactions[`k${n}`] = [String((saved.meta.reactions.k0 ?? []).length + n)];
  });
  await Promise.all([add(0, 30), add(1, 0), add(2, 10)]);
  expect(order).toEqual([0, 1, 2]);
  expect(Object.keys((await store.read(ID)).meta.reactions)).toEqual(["k0", "k1", "k2"]);
});

it("keeps the saved record when a change throws, and later changes still run", async () => {
  const store = new ConversationMetaStore(root);
  await store.change(ID, (saved) => { saved.meta.pinned = { runId: "r", side: "bot" }; });
  await expect(store.change(ID, (saved) => { saved.meta.pinned = null; throw new Error("no"); })).rejects.toThrow("no");
  expect((await store.read(ID)).meta.pinned).toEqual({ runId: "r", side: "bot" });
  await store.change(ID, (saved) => { saved.meta.lastSeen = "r"; });
  expect((await store.read(ID)).meta).toMatchObject({ pinned: { runId: "r", side: "bot" }, lastSeen: "r" });
});

it("hands out copies, never the cached record", async () => {
  const store = new ConversationMetaStore(root);
  const read = await store.read(ID);
  read.meta.active = "mutated";
  expect((await store.read(ID)).meta.active).toBeNull();
});

it("starts empty from a damaged file, and fills fields an older file lacks", async () => {
  await mkdir(root, { recursive: true });
  const store = new ConversationMetaStore(root);
  await writeFile(store.pathOf(ID), "{not json");
  expect(await store.read(ID)).toEqual({ version: 1, meta: emptyMeta(), session: {} });
  const other = "21111111-2222-4333-8444-555555555555";
  await writeFile(store.pathOf(other), JSON.stringify({ version: 1, meta: { active: "x" }, session: {} }));
  expect((await store.read(other)).meta).toEqual({ ...emptyMeta(), active: "x" });
  const wrong = "31111111-2222-4333-8444-555555555555";
  await writeFile(store.pathOf(wrong), JSON.stringify({ version: 2, meta: { active: "x" }, session: {} }));
  expect((await store.read(wrong)).meta).toEqual(emptyMeta());
});

it("rereads the file after forget", async () => {
  const store = new ConversationMetaStore(root);
  await store.change(ID, (saved) => { saved.meta.active = "a"; });
  const file = JSON.parse(await readFile(store.pathOf(ID), "utf8")) as { meta: { active: string } };
  file.meta.active = "b";
  await writeFile(store.pathOf(ID), JSON.stringify(file));
  expect((await store.read(ID)).meta.active).toBe("a");
  store.forget(ID);
  expect((await store.read(ID)).meta.active).toBe("b");
});
