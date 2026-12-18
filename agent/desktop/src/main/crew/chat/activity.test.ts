import { mkdir, mkdtemp, readdir, readFile, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import type { RunListener } from "../../service.js";
import { activityPart, insideFolder, SnapshotStore } from "./activity.js";

let base: string;
let work: string;
let store: SnapshotStore;
const write = (path: string, content = "") => ({ tool: "write", arguments: { path, content } });
const edit = (path: string) => ({ tool: "edit", arguments: { path, edits: [] } });
beforeEach(async () => {
  base = await mkdtemp(join(tmpdir(), "crew-activity-"));
  work = join(base, "work");
  await mkdir(work);
  store = new SnapshotStore(join(base, "snapshots"));
});
afterEach(async () => { await rm(base, { recursive: true, force: true }); });

describe("insideFolder", () => {
  it("keeps paths inside the folder and refuses the rest", async () => {
    expect((await insideFolder(work, "a/b.txt"))?.rel).toBe("a/b.txt");
    expect((await insideFolder(work, "@notes.md"))?.rel).toBe("notes.md");
    expect(await insideFolder(work, "../escape.txt")).toBeNull();
    expect(await insideFolder(work, "/etc/hosts")).toBeNull();
    expect(await insideFolder(work, ".")).toBeNull();
  });
  it("follows a symlink out of the folder and refuses it", async () => {
    await mkdir(join(base, "elsewhere"));
    await symlink(join(base, "elsewhere"), join(work, "link"));
    expect(await insideFolder(work, "link/file.txt")).toBeNull();
  });
});

describe("SnapshotStore", () => {
  it("keeps the first copy of an edited file and a new file, then puts back and redoes", async () => {
    await writeFile(join(work, "notes.md"), "before");
    await store.record("c1", "r1", work, edit("notes.md"));
    await writeFile(join(work, "notes.md"), "after one");
    await store.record("c1", "r1", work, write("notes.md"));
    await writeFile(join(work, "notes.md"), "after two");
    await store.record("c1", "r1", work, write("fresh/new.txt"));
    await mkdir(join(work, "fresh"));
    await writeFile(join(work, "fresh/new.txt"), "made");
    await store.record("c1", "r1", work, { tool: "bash", arguments: { command: "rm -rf build" } });

    const changes = await store.changes("c1", "r1", work);
    expect(changes).toMatchObject({ state: "changed", commands: ["rm -rf build"] });
    expect(changes.files).toEqual([
      { path: "notes.md", existed: true, bytes: 6, changed: true },
      { path: "fresh/new.txt", existed: false, bytes: 0, changed: true },
    ]);

    expect(await store.putBack("c1", "r1", work)).toEqual({ restored: ["notes.md"], deleted: ["fresh/new.txt"], skipped: [] });
    expect(await readFile(join(work, "notes.md"), "utf8")).toBe("before");
    await expect(readFile(join(work, "fresh/new.txt"))).rejects.toMatchObject({ code: "ENOENT" });
    expect((await store.changes("c1", "r1", work)).state).toBe("put-back");
    await expect(store.putBack("c1", "r1", work)).rejects.toThrow(/already put back/);

    expect(await store.redo("c1", "r1", work)).toEqual({ restored: ["notes.md", "fresh/new.txt"], deleted: [], skipped: [] });
    expect(await readFile(join(work, "notes.md"), "utf8")).toBe("after two");
    expect(await readFile(join(work, "fresh/new.txt"), "utf8")).toBe("made");
    expect((await store.changes("c1", "r1", work)).state).toBe("changed");
    await expect(store.redo("c1", "r1", work)).rejects.toThrow(/nothing to bring back/);
  });
  it("reports a declined write as unchanged", async () => {
    await writeFile(join(work, "same.txt"), "x");
    await store.record("c1", "r1", work, write("same.txt"));
    const changes = await store.changes("c1", "r1", work);
    expect(changes.state).toBe("none");
    expect(changes.files[0]?.changed).toBe(false);
  });
  it("refuses a path outside the folder and never touches it", async () => {
    await writeFile(join(base, "outside.txt"), "keep");
    await store.record("c1", "r1", work, write("../outside.txt"));
    await writeFile(join(base, "outside.txt"), "changed");
    const changes = await store.changes("c1", "r1", work);
    expect(changes.files).toEqual([{ path: "../outside.txt", existed: true, bytes: 0, changed: true, gap: "outside" }]);
    expect(await store.putBack("c1", "r1", work)).toEqual({ restored: [], deleted: [], skipped: [{ path: "../outside.txt", reason: "Outside the chat's folder." }] });
    expect(await readFile(join(base, "outside.txt"), "utf8")).toBe("changed");
  });
  it("skips a file over the per-file cap and stops at the per-run cap", async () => {
    const small = new SnapshotStore(join(base, "small"), { file: 10, run: 15 });
    await writeFile(join(work, "big.txt"), "x".repeat(11));
    await writeFile(join(work, "a.txt"), "x".repeat(8));
    await writeFile(join(work, "b.txt"), "x".repeat(8));
    for (const path of ["big.txt", "a.txt", "b.txt"]) await small.record("c1", "r1", work, write(path));
    const files = (await small.changes("c1", "r1", work)).files;
    expect(files.map((file) => [file.path, file.gap])).toEqual([["big.txt", "too-large"], ["a.txt", undefined], ["b.txt", "run-limit"]]);
  });
  it("keeps one copy when the same file is recorded twice at once", async () => {
    await writeFile(join(work, "x.txt"), "one");
    await Promise.all([store.record("c1", "r1", work, write("x.txt")), store.record("c1", "r1", work, edit("x.txt"))]);
    expect((await store.changes("c1", "r1", work)).files).toHaveLength(1);
  });
  it("refuses ids that are not plain names", async () => {
    await expect(store.changes("../c", "r1", work)).rejects.toThrow(/Unknown turn/);
  });
  it("prunes runs older than 30 days", async () => {
    let now = Date.now() - 40 * 24 * 60 * 60 * 1000;
    const aging = new SnapshotStore(join(base, "aging"), undefined, () => now);
    await writeFile(join(work, "x.txt"), "x");
    await aging.record("old", "r1", work, write("x.txt"));
    now = Date.now();
    await aging.record("new", "r1", work, write("x.txt"));
    await aging.prune();
    expect(await readdir(join(base, "aging"))).toEqual(["new"]);
  });
});

describe("activityPart", () => {
  it("takes copies from the service hook and refuses to put back while the chat works", async () => {
    let listener: RunListener | undefined;
    let working = false;
    const part = activityPart({ root: join(base, "part"), workingDirectory: async () => work, listen: (next) => { listener = next; }, isWorking: () => working });
    await part.onReady?.({} as never);
    await writeFile(join(work, "doc.md"), "v1");
    await listener!.beforeTool!("c1", "r1", { provider: "local", account: work, tool: "write", arguments: { path: "doc.md", content: "v2" } });
    await listener!.beforeTool!("c1", "r1", { provider: "local", account: work, tool: "read", arguments: { path: "other.md" } });
    await writeFile(join(work, "doc.md"), "v2");
    const ctx = {} as never;
    expect(await part.handlers.turnChanges!(ctx, "c1", "r1")).toMatchObject({ state: "changed", files: [{ path: "doc.md" }] });
    working = true;
    await expect(part.handlers.putBack!(ctx, "c1", "r1")).rejects.toThrow(/Wait for the chat/);
    working = false;
    await part.handlers.putBack!(ctx, "c1", "r1");
    expect(await readFile(join(work, "doc.md"), "utf8")).toBe("v1");
    await part.handlers.redoChanges!(ctx, "c1", "r1");
    expect(await readFile(join(work, "doc.md"), "utf8")).toBe("v2");
    listener!.deleted?.("c1");
    await expect.poll(() => readdir(join(base, "part")).catch(() => [])).toEqual([]);
  });
});
