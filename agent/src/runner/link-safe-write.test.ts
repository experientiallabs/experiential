import { lstat, mkdtemp, readFile, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, expect, it } from "vitest";
import { danglingTarget, linkSafeWriteTool } from "./link-safe-write.js";

let root: string;
beforeEach(async () => { root = await mkdtemp(join(tmpdir(), "link-write-")); });
afterEach(async () => { await rm(root, { recursive: true, force: true }); });
const run = (args: Record<string, unknown>) => linkSafeWriteTool(root).execute("call", args as never, undefined, undefined, { cwd: root } as never);

it("refuses to write through a broken link, naming it, and replaces it when asked", async () => {
  await symlink(join(root, "gone", "target.md"), join(root, "notes.md"));
  expect(await danglingTarget(join(root, "notes.md"))).toBe(join(root, "gone", "target.md"));
  await expect(run({ path: "notes.md", content: "hi" })).rejects.toThrow(`notes.md is a link to ${join(root, "gone", "target.md")}, which does not exist`);
  await run({ path: "notes.md", content: "hi", replace_link: true });
  expect((await lstat(join(root, "notes.md"))).isSymbolicLink()).toBe(false);
  expect(await readFile(join(root, "notes.md"), "utf8")).toBe("hi");
});

it("writes through a link to a file that exists, and plain paths as before", async () => {
  await writeFile(join(root, "real.md"), "old");
  await symlink(join(root, "real.md"), join(root, "alias.md"));
  await run({ path: "alias.md", content: "new" });
  expect(await readFile(join(root, "real.md"), "utf8")).toBe("new");
  await run({ path: "sub/plain.md", content: "x" });
  expect(await readFile(join(root, "sub", "plain.md"), "utf8")).toBe("x");
  expect(await danglingTarget(join(root, "missing.md"))).toBeNull();
});
