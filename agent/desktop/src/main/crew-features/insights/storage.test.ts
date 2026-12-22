import { describe, expect, it } from "vitest";
import { folderSize, isLow, readStorage, type StorageFs } from "./storage.js";

const GB = 1024 ** 3;
function fakeFs(files: Record<string, number>, disk = { bavail: 50, blocks: 100, bsize: GB }): StorageFs {
  const dirs = new Set<string>(["/data"]);
  for (const path of Object.keys(files)) {
    const parts = path.split("/");
    for (let end = 2; end < parts.length; end += 1) dirs.add(parts.slice(0, end).join("/"));
  }
  const all = [...Object.keys(files), ...dirs];
  return {
    statfs: async () => disk,
    lstat: async (path) => {
      if (path in files) return { isDirectory: () => false, isFile: () => true, size: files[path]! };
      if (dirs.has(path)) return { isDirectory: () => true, isFile: () => false, size: 0 };
      throw new Error("missing");
    },
    readdir: async (path) => [...new Set(all.filter((entry) => entry.startsWith(`${path}/`)).map((entry) => entry.slice(path.length + 1).split("/")[0]!))],
  };
}

describe("the storage check", () => {
  it("counts low below 2 GB free or below 5% of the disk", () => {
    expect(isLow(1.9 * GB, 100 * GB)).toBe(true);
    expect(isLow(4 * GB, 100 * GB)).toBe(true);
    expect(isLow(6 * GB, 100 * GB)).toBe(false);
    // A big disk with plenty left is not almost full, whatever its share.
    expect(isLow(96 * GB, 2000 * GB)).toBe(false);
    expect(isLow(19 * GB, 2000 * GB)).toBe(true);
  });
  it("adds up the data folder and stops at its entry limit", async () => {
    const fs = fakeFs({ "/data/a.json": 10, "/data/crew/b.json": 20, "/data/crew/x/c.bin": 30 });
    expect(await folderSize("/data", fs)).toEqual({ bytes: 60, partial: false });
    expect((await folderSize("/data", fs, 2)).partial).toBe(true);
  });
  it("reports the disk, or the free space an override names", async () => {
    const fs = fakeFs({ "/data/a.json": 10 });
    expect(await readStorage("/data", fs)).toEqual({ freeBytes: 50 * GB, totalBytes: 100 * GB, dataBytes: 10, partial: false, low: false });
    expect((await readStorage("/data", fs, 1_000_000)).low).toBe(true);
  });
});
