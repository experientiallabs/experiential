import { mkdtemp, readdir, readFile, stat } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, it } from "vitest";
import { addLauncher, launcherFile, rememberSize, removeLauncher, savedSize, SIZE_LIMIT } from "./local-app-launchers.js";

it("keeps the newest window sizes and refuses one a window cannot take", () => {
  let sizes = {};
  for (let index = 0; index < SIZE_LIMIT + 3; index += 1) sizes = rememberSize(sizes, `app-${index}`, { width: 900, height: 600 });
  expect(Object.keys(sizes)).toHaveLength(SIZE_LIMIT);
  expect(savedSize(sizes, "app-0")).toBeNull();
  expect(savedSize(sizes, `app-${SIZE_LIMIT + 2}`)).toEqual({ width: 900, height: 600 });
  expect(savedSize({ a: { width: 10, height: 600 } }, "a")).toBeNull();
});

it("a launcher opens the app's link on macOS and Linux, and Remove deletes it", async () => {
  expect(launcherFile("darwin", { id: "a1", name: "Budget: board" })).toMatchObject({ name: "Budget board.webloc", content: expect.stringContaining("<string>exp-crew://app/a1</string>") });
  expect(launcherFile("linux", { id: "a1", name: "Budget board" })!.content).toContain("URL=exp-crew://app/a1");
  expect(launcherFile("win32", { id: "a1", name: "x" })).toBeNull();
  const desktop = await mkdtemp(join(tmpdir(), "desk-"));
  const path = await addLauncher(desktop, "linux", { id: "a1", name: "Budget board" });
  expect((await stat(path)).mode & 0o111).not.toBe(0);
  expect(await readFile(path, "utf8")).toContain("Type=Link");
  await removeLauncher(path);
  expect(await readdir(desktop)).toEqual([]);
});
