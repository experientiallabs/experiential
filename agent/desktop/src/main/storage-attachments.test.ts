import { mkdir, mkdtemp, readdir, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, expect, it } from "vitest";
import { removeAttachments } from "./storage.js";

let root: string;
beforeEach(async () => { root = await mkdtemp(join(tmpdir(), "attach-rm-")); });
afterEach(async () => { await rm(root, { recursive: true, force: true }); });

it("removes a deleted conversation's attachment copies and nothing else", async () => {
  await mkdir(join(root, "attachments"), { recursive: true });
  await mkdir(join(root, ".crew", "attachments"), { recursive: true });
  await writeFile(join(root, "attachments", "a.txt"), "a");
  await writeFile(join(root, "attachments", "kept.txt"), "k");
  await writeFile(join(root, ".crew", "attachments", "b.txt"), "b");
  await writeFile(join(root, "notes.md"), "mine");
  await writeFile(join(root, "outside.txt"), "x");
  await symlink(join(root, "outside.txt"), join(root, "attachments", "link.txt"));
  await removeAttachments(root, ["attachments/a.txt", ".crew/attachments/b.txt", "notes.md", "attachments/../notes.md", "attachments/link.txt"]);
  expect((await readdir(join(root, "attachments"))).sort()).toEqual(["kept.txt", "link.txt"]);
  expect(await readdir(join(root, ".crew", "attachments"))).toEqual([]);
  expect((await readdir(root)).sort()).toEqual([".crew", "attachments", "notes.md", "outside.txt"]);
});
