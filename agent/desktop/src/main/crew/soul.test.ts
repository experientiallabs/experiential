import { mkdtemp, readFile, rm, stat, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { randomUUID } from "node:crypto";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { CrewBot } from "../../shared.js";
import { CrewSoulStore, MAX_HISTORY, MAX_UNDOABLE, STALE_REVISION, promptSections } from "./soul.js";

let root: string;
let store: CrewSoulStore;
let reveal: ReturnType<typeof vi.fn<(path: string) => void>>;

function bot(personality: string, id = "11111111-2222-4333-8444-555555555555"): CrewBot {
  return { id, name: "Ada", role: "Researcher", personality, model: "m", color: "green", avatar: { kind: "initial" }, pinned: false, hidden: false,
    unread: false, paused: false, archivedAt: null, conversationId: randomUUID(), threads: [], folders: [], threadMeta: {}, createdAt: 0, extensions: {},
    settings: { reasoningEffort: null, fallbackModels: [], threadLimit: null, replyStyle: "default", approval: { level: "ask", allowlist: [] }, folder: { kind: "private" },
      checkWork: { enabled: false, checker: "model", model: null }, keepWarm: "default" } };
}

beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), "crew-soul-"));
  reveal = vi.fn<(path: string) => void>();
  store = new CrewSoulStore(root, { reveal });
});
afterEach(() => rm(root, { recursive: true, force: true }));

describe("SOUL.md mirror", () => {
  it("writes the instructions owner-only and reports no conflict", async () => {
    const ada = bot("Be precise.");
    await store.written(ada);
    expect(await readFile(store.path(ada.id), "utf8")).toBe("Be precise.\n");
    expect((await stat(store.path(ada.id))).mode & 0o777).toBe(0o600);
    expect((await store.check(ada)).conflict).toBeNull();
  });

  it("refuses ids that are not bot ids", () => {
    expect(() => store.path("../escape")).toThrow();
  });

  it("recreates a missing file", async () => {
    const ada = bot("Hello.");
    expect((await store.check(ada)).conflict).toBeNull();
    expect(await readFile(store.path(ada.id), "utf8")).toBe("Hello.\n");
  });

  it("ignores line endings and trailing newlines an editor adds", async () => {
    const ada = bot("One.\nTwo.");
    await store.written(ada);
    await writeFile(store.path(ada.id), "One.\r\nTwo.\r\n\r\n");
    expect((await store.check(ada)).conflict).toBeNull();
  });

  it("reports an outside edit as a conflict", async () => {
    const ada = bot("Saved.");
    await store.written(ada);
    await writeFile(store.path(ada.id), "Edited outside.\n");
    expect((await store.check(ada)).conflict).toBe("Edited outside.");
  });

  it("catches up when the saved instructions moved on and the file holds the app's last write", async () => {
    await store.written(bot("Old."));
    const ada = bot("New.");
    expect((await store.check(ada)).conflict).toBeNull();
    expect(await readFile(store.path(ada.id), "utf8")).toBe("New.\n");
  });

  it("remembers the last write across restarts", async () => {
    await store.written(bot("Old."));
    const again = new CrewSoulStore(root, { reveal });
    expect((await again.check(bot("New."))).conflict).toBeNull();
  });

  it("resolves with the file or the saved version, refusing a stale revision", async () => {
    const ada = bot("Saved.");
    await store.written(ada);
    await writeFile(store.path(ada.id), "From file.\n");
    const { revision } = await store.check(ada);
    await expect(store.resolve(bot("Changed."), "file", revision)).rejects.toThrow(STALE_REVISION);
    expect((await store.resolve(ada, "file", revision)).personality).toBe("From file.");
    const kept = await store.resolve(ada, "saved", revision);
    expect(kept.personality).toBeUndefined();
    expect(kept.soul.conflict).toBeNull();
    expect(await readFile(store.path(ada.id), "utf8")).toBe("Saved.\n");
  });

  it("refuses a file over the size limit", async () => {
    const ada = bot("Saved.");
    await store.written(ada);
    await writeFile(store.path(ada.id), "x".repeat(24_001));
    const { revision } = await store.check(ada);
    await expect(store.resolve(ada, "file", revision)).rejects.toThrow(/24,000 bytes/);
  });

  it("reveals the file through the host", () => {
    const ada = bot("x");
    store.reveal(ada.id);
    expect(reveal).toHaveBeenCalledWith(store.path(ada.id));
  });

  it("deletes the bot's folder", async () => {
    const ada = bot("x");
    await store.written(ada);
    await store.record(ada.id, { field: "profile", summary: "Renamed" });
    await store.removed(ada.id);
    await expect(stat(join(root, "bots", ada.id))).rejects.toThrow();
  });
});

describe("history", () => {
  it("keeps who made a change and through what", async () => {
    const ada = bot("x");
    await store.record(ada.id, { field: "instructions", summary: "Edited", before: "old", by: "bot-2", via: "tool" });
    await store.record(ada.id, { field: "model", summary: "Model" });
    const [model, instructions] = await store.history(ada.id);
    expect(instructions).toMatchObject({ by: "bot-2", via: "tool", undoable: true });
    expect(model).not.toHaveProperty("by");
  });
  it("keeps changes newest first, at most MAX_HISTORY", async () => {
    const ada = bot("x");
    for (let index = 0; index < MAX_HISTORY + 5; index += 1) await store.record(ada.id, { field: "model", summary: `Change ${index}` });
    const list = await store.history(ada.id);
    expect(list).toHaveLength(MAX_HISTORY);
    expect(list[0]!.summary).toBe(`Change ${MAX_HISTORY + 4}`);
    expect(list.every((change) => !change.undoable)).toBe(true);
  });

  it("lets only the latest instruction changes be undone, and never sends their text", async () => {
    const ada = bot("v7");
    for (let index = 0; index < 7; index += 1) await store.record(ada.id, { field: "instructions", summary: `Edit ${index}`, before: `v${index}` });
    const list = await store.history(ada.id);
    expect(list.filter((change) => change.undoable)).toHaveLength(MAX_UNDOABLE);
    expect(list.slice(0, MAX_UNDOABLE).every((change) => change.undoable)).toBe(true);
    expect(JSON.stringify(list)).not.toContain("before");
    const { revision } = await store.check(ada);
    expect(await store.undo(ada, list[0]!.id, revision)).toEqual({ field: "instructions", before: "v6" });
    expect(await store.undo(ada, list[4]!.id, revision)).toEqual({ field: "instructions", before: "v2" });
    await expect(store.undo(ada, list[5]!.id, revision)).rejects.toThrow(/can't be undone/);
  });

  it("refuses an undo after the instructions changed", async () => {
    const ada = bot("Now.");
    await store.record(ada.id, { field: "instructions", summary: "Edit", before: "Then." });
    const [change] = await store.history(ada.id);
    const { revision } = await store.check(ada);
    await expect(store.undo(bot("Later."), change!.id, revision)).rejects.toThrow(STALE_REVISION);
  });
});

describe("promptSections", () => {
  it("lists non-empty sections in order", () => {
    const sections = promptSections({ bot: bot("  Be kind. "), rules: "", replyStyle: "Be brief.", app: "You are Ada.", features: [{ label: "Voice", text: "Speak." }, { label: "Empty", text: " " }] });
    expect(sections).toEqual([
      { label: "App", text: "You are Ada." },
      { label: "Standing instructions", text: "Be kind." },
      { label: "Reply style", text: "Be brief." },
      { label: "Voice", text: "Speak." },
    ]);
  });
});
