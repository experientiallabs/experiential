import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, expect, it } from "vitest";
import { forgetIn, forgettable, normalFact, wasRemoved, wholeWord } from "./memory-forget.js";
import { shorten } from "./memory-entries.js";
import { MemoryStore, type MemoryOwner } from "./memory-store.js";

let root = "";
beforeEach(async () => { root = await mkdtemp(join(tmpdir(), "memory-forget-")); });
afterEach(async () => { await rm(root, { recursive: true, force: true }); });

it("matches whole words of any script, never part of a word or a heading", () => {
  expect(wholeWord("- 2026-12-01 · Acme pays net 30", "acme")).toBe(true);
  expect(wholeWord("Acmeville is a town", "Acme")).toBe(false);
  expect(wholeWord("Café Noir opens late", "café noir")).toBe(true);
  expect(forgettable("# Acme\n- Acme pays net 30\n- Bluebird ships Friday\n", "Acme")).toEqual(["- Acme pays net 30"]);
});

it("compares removed facts without punctuation, case or the noticed mark", () => {
  expect(normalFact("Is vegetarian (noticed)")).toBe("is vegetarian");
  expect(wasRemoved(["is vegetarian"], "Is vegetarian.")).toBe(true);
  expect(wasRemoved(["is vegetarian"], "Is vegan")).toBe(false);
});

it("forgets in each file as its own journaled change and skips a file with too many matches", async () => {
  const store = new MemoryStore(root);
  const bot: MemoryOwner = { kind: "bot", id: "nova" };
  await store.update(bot, "topics/clients.md", { who: "You", source: "panel" }, () => "# Clients\n- Acme pays net 30\n- Zed pays on receipt\n");
  await store.update(bot, "archive.md", { who: "You", source: "panel" }, () => Array.from({ length: 6 }, (_, index) => `- Acme note ${index}`).join("\n"));
  const result = await forgetIn(store, [{ owner: bot, path: "topics/clients.md", label: "topic clients" }, { owner: bot, path: "archive.md", label: "the archive" }], "Acme", { who: "Nova", source: "chat" });
  expect(result.hits.map((hit) => [hit.label, hit.removed])).toEqual([["topic clients", ["- Acme pays net 30"]]]);
  expect(result.tooMany).toEqual(["the archive"]);
  expect((await store.read(bot, "topics/clients.md")).text).toBe("# Clients\n- Zed pays on receipt\n");
  expect((await store.journal(bot))[0]!.removed).toBe(1);
});

it("journals an edit made outside the app once, and Undo takes it back", async () => {
  const store = new MemoryStore(root);
  const bot: MemoryOwner = { kind: "bot", id: "nova" };
  await store.update(bot, "MEMORY.md", { who: "You", source: "panel" }, () => "- 2026-12-01 · Likes tea\n");
  expect(await store.noticeOutside(bot, ["MEMORY.md"])).toBe(0);
  await writeFile(store.path(bot, "MEMORY.md"), "- 2026-12-01 · Likes coffee\n");
  expect(await store.noticeOutside(bot, ["MEMORY.md", "log/2026-12-01.md"])).toBe(1);
  expect(await store.noticeOutside(bot, ["MEMORY.md"])).toBe(0);
  const row = (await store.journal(bot))[0]!;
  expect(row.source).toBe("outside");
  expect(await store.undo(bot, row.id, "You")).toEqual({ ok: true, path: "MEMORY.md" });
  expect((await store.read(bot, "MEMORY.md")).text).toBe("- 2026-12-01 · Likes tea\n");
});

it("shortens at a word and never splits a surrogate pair", () => {
  expect(shorten("Bluebird ships on Friday afternoon", 20)).toBe("Bluebird ships on…");
  expect(shorten("😀😀😀😀", 3)).toBe("😀😀…");
  expect(shorten("short", 10)).toBe("short");
});
