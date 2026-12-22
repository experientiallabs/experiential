import { execFileSync } from "node:child_process";
import { mkdir, mkdtemp, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { ATTACHMENT_LIMITS, describeIn, kindOf, resolveInside } from "./attachments.js";

let root: string;
let outside: string;
beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), "crew-attach-"));
  outside = await mkdtemp(join(tmpdir(), "crew-outside-"));
  await mkdir(join(root, "out", "frames"), { recursive: true });
  await writeFile(join(root, "out", "chart.png"), "png");
  await writeFile(join(root, "out", "clip.mp4"), "mp4");
  await writeFile(join(root, "notes.md"), "# Notes\n");
  await writeFile(join(root, ".secret"), "no");
  await writeFile(join(outside, "private.txt"), "no");
  await symlink(join(outside, "private.txt"), join(root, "escape.txt"));
  for (let index = 0; index < ATTACHMENT_LIMITS.entries + 2; index += 1) await writeFile(join(root, "out", "frames", `f${String(index).padStart(2, "0")}.png`), "x");
});
afterEach(async () => { await rm(root, { recursive: true, force: true }); await rm(outside, { recursive: true, force: true }); });

describe("attachments", () => {
  it("names kinds by extension", () => {
    expect([kindOf("a.PNG"), kindOf("b.webm"), kindOf("c.mp3"), kindOf("d.pdf")]).toEqual(["image", "video", "audio", "file"]);
  });

  it("resolves only inside the chat's folder, never hidden files or a symlink out", async () => {
    expect(await resolveInside(root, "./notes.md")).toMatchObject({ path: "notes.md" });
    expect(await resolveInside(root, join(root, "out", "chart.png"))).toMatchObject({ path: "out/chart.png" });
    expect(await resolveInside(root, "../x")).toBeNull();
    expect(await resolveInside(root, join(outside, "private.txt"))).toBeNull();
    expect(await resolveInside(root, "escape.txt")).toBeNull();
    expect(await resolveInside(root, ".secret")).toBeNull();
    expect(await resolveInside(root, "missing.md")).toBeNull();
  });

  it("refuses a link even to a file inside the folder, a linked folder on the way, and a special file", async () => {
    await symlink(join(root, "notes.md"), join(root, "alias.md"));
    await symlink(join(root, "out"), join(root, "linked"));
    execFileSync("mkfifo", [join(root, "pipe")]);
    expect(await resolveInside(root, "alias.md")).toBeNull();
    expect(await resolveInside(root, "linked/chart.png")).toBeNull();
    expect(await resolveInside(root, "pipe")).toBeNull();
    expect(await resolveInside(root, "out")).toMatchObject({ path: "out" });
  });

  it("describes files once each, and a folder's first entries", async () => {
    const found = await describeIn(root, ["out/chart.png", "notes.md", "out/chart.png", "missing.md", 7, "out/clip.mp4", "out/frames/"]);
    expect(found.map((entry) => [entry.path, entry.kind])).toEqual([["out/chart.png", "image"], ["notes.md", "file"], ["out/clip.mp4", "video"], ["out/frames", "folder"]]);
    const folder = found.at(-1)!;
    expect(folder.entries).toHaveLength(ATTACHMENT_LIMITS.entries);
    expect(folder.entries?.[0]).toBe("f00.png");
    expect(folder.more).toBe(true);
    expect(found[1]?.size).toBe(8);
  });
});
