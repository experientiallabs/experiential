import { mkdir, mkdtemp, rm, stat, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, it } from "vitest";
import type { CrewBot } from "../../../shared.js";
import { browserKey, checkName, extensionOf, migrateExtension, ProfileStore } from "./profiles.js";

it("reads a bot's browser setting: off and its own profile unless chosen", () => {
  expect(extensionOf(undefined)).toEqual({ enabled: false, profile: "own" });
  expect(extensionOf({ extensions: { "bot-browser": { enabled: true, profile: "temporary" } } } as unknown as CrewBot)).toEqual({ enabled: true, profile: "temporary" });
  expect(migrateExtension({ enabled: "yes", profile: "elsewhere" })).toEqual({ enabled: false, profile: "own" });
  expect(migrateExtension(null)).toBeUndefined();
  expect(browserKey("b1", "own", [])).toBe("bot-b1");
  expect(browserKey("b1", "temporary", [])).toBe("tmp-b1");
  expect(browserKey("b1", "chrome", [])).toBeNull();
  expect(browserKey("b1", "p-0123456789ab", [])).toBe("bot-b1");
  expect(browserKey("b1", "p-0123456789ab", [{ id: "p-0123456789ab", name: "Work", createdAt: 0 }])).toBe("p-0123456789ab");
  expect(() => browserKey("../x", "own", [])).toThrow();
  expect(() => checkName(" ")).toThrow(/Name the profile/);
  expect(() => checkName("x".repeat(41))).toThrow(/40 characters/);
});

it("keeps shared profiles, the sites each browser visited, and erases a removed profile's folder", async () => {
  const root = await mkdtemp(join(tmpdir(), "bb-profiles-"));
  try {
    let saved: unknown = null;
    const store = new ProfileStore(root, async () => saved as never, async (value) => { saved = value; });
    await store.load();
    const work = await store.create("Work");
    await expect(store.create("work")).rejects.toThrow(/Another profile/);
    await store.rename(work.id, "Office");
    expect(store.find(work.id)?.name).toBe("Office");
    store.visited(work.id, "github.com");
    expect([...store.sitesVisited(work.id)]).toEqual(["github.com"]);
    const folder = store.folder(work.id);
    await mkdir(folder, { recursive: true });
    await writeFile(join(folder, "Cookies"), "x");
    await store.remove(work.id);
    await expect(stat(folder)).rejects.toThrow();
    expect(store.list()).toEqual([]);
    expect(store.folder("tmp-b1")).toBe(join(root, "temporary", "tmp-b1"));
    expect(() => store.folder("../../etc")).toThrow();
    const again = new ProfileStore(root, async () => saved as never, async () => {});
    await again.load();
    expect(again.list()).toEqual([]);
  } finally { await rm(root, { recursive: true, force: true }); }
});
