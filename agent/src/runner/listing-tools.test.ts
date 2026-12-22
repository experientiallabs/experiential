import { chmod, mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, expect, it } from "vitest";
import { listingTools, nodeFindOperations, onPath } from "./listing-tools.js";

let root: string;
beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), "listing-tools-"));
  await mkdir(join(root, "notes", "deep"), { recursive: true });
  await mkdir(join(root, "node_modules", "x"), { recursive: true });
  await writeFile(join(root, "hello.md"), "hi");
  await writeFile(join(root, "notes", "deep", "plan.md"), "plan");
  await writeFile(join(root, "node_modules", "x", "skip.md"), "no");
});
afterEach(async () => { await rm(root, { recursive: true, force: true }); });

it("finds by file name at any depth without fd, skipping node_modules, up to the limit", async () => {
  const found = await nodeFindOperations.glob("*.md", root, { ignore: [], limit: 10 });
  expect(found.map((path) => path.slice(root.length + 1)).sort()).toEqual(["hello.md", "notes/deep/plan.md"]);
  expect(await nodeFindOperations.glob("*.md", root, { ignore: [], limit: 1 })).toHaveLength(1);
  expect(await nodeFindOperations.glob("notes/*/plan.md", root, { ignore: [], limit: 10 })).toEqual([join(root, "notes", "deep", "plan.md")]);
});

it("offers ls and find always and grep only where ripgrep is on the PATH", async () => {
  expect(listingTools(root, false).map((tool) => tool.name)).toEqual(["ls", "find"]);
  expect(listingTools(root, true).map((tool) => tool.name)).toEqual(["ls", "find", "grep"]);
  const bin = join(root, "bin");
  await mkdir(bin);
  await writeFile(join(bin, "rg"), "#!/bin/sh\n");
  expect(onPath("rg", bin)).toBe(false);
  await chmod(join(bin, "rg"), 0o755);
  expect(onPath("rg", `/nowhere:${bin}`)).toBe(true);
  const ls = listingTools(root, false)[0]!;
  const result = await ls.execute("call", { path: "." }, undefined, undefined, { cwd: root } as never);
  expect(JSON.stringify(result.content)).toContain("hello.md");
});
