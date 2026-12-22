import { execFileSync } from "node:child_process";
import { mkdir, mkdtemp, readdir, readFile, rm, stat, symlink, utimes, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { ATTACHMENT_BYTES, AttachmentStaging, mimeTypeOf, safeName } from "./attachments.js";

let base: string;
let staging: AttachmentStaging;
let workspace: string;
beforeEach(async () => {
  base = await mkdtemp(join(tmpdir(), "crew-attach-"));
  staging = new AttachmentStaging(join(base, "staging"));
  workspace = join(base, "workspace");
  await mkdir(workspace);
});
afterEach(async () => { await rm(base, { recursive: true, force: true }); });
const bytes = (text: string) => new Uint8Array(Buffer.from(text));

describe("safeName", () => {
  it("keeps a plain name and its extension", () => {
    expect(safeName("report.pdf")).toBe("report.pdf");
    expect(safeName("/home/me/notes.md")).toBe("notes.md");
    expect(safeName("C:\\Users\\me\\data.csv")).toBe("data.csv");
  });
  it("replaces characters some platforms refuse and strips leading dots", () => {
    expect(safeName('a<b>c:d"e|f?g*h.txt')).toBe("a_b_c_d_e_f_g_h.txt");
    expect(safeName("..hidden")).toBe("hidden");
    expect(safeName("tab\there\u200b.txt")).toBe("tab_here_.txt");
  });
  it("falls back to file and keeps the end of a long name", () => {
    expect(safeName("")).toBe("file");
    expect(safeName(undefined)).toBe("file");
    expect(safeName("...")).toBe("file");
    const long = safeName(`${"x".repeat(200)}.png`);
    expect(long).toHaveLength(120);
    expect(long.endsWith(".png")).toBe(true);
  });
  it("sniffs the type from the extension", () => {
    expect(mimeTypeOf("A.PNG")).toBe("image/png");
    expect(mimeTypeOf("x.unknown")).toBe("application/octet-stream");
  });
});

describe("staging", () => {
  it("stages bytes privately, with a thumbnail for an image", async () => {
    const text = await staging.stageBytes("note.txt", bytes("hello"));
    expect(text).toMatchObject({ name: "note.txt", bytes: 5, mimeType: "text/plain" });
    expect(text.thumbnail).toBeUndefined();
    expect((await stat(join(base, "staging", text.id))).mode & 0o777).toBe(0o700);
    expect((await stat(join(base, "staging", text.id, "note.txt"))).mode & 0o777).toBe(0o600);
    const image = await staging.stageBytes("pic.png", bytes("png"));
    expect(image.thumbnail).toBe(`data:image/png;base64,${Buffer.from("png").toString("base64")}`);
  });

  it("refuses something that is not bytes, and a file over 25 MB", async () => {
    await expect(staging.stageBytes("a.txt", "text")).rejects.toThrow(/Couldn't read/);
    await expect(staging.stageBytes("big.bin", new Uint8Array(ATTACHMENT_BYTES + 1))).rejects.toThrow(/larger than 25 MB/);
    await expect(staging.stageBytes("edge.bin", new Uint8Array(ATTACHMENT_BYTES))).resolves.toMatchObject({ bytes: ATTACHMENT_BYTES });
  });

  it("stages a paste as a text file it can read back, then discards it", async () => {
    const ref = await staging.stagePaste("one\ntwo\nthree");
    expect(ref).toMatchObject({ lines: 3, mimeType: "text/plain" });
    expect(ref.name).toMatch(/^pasted-\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2}\.txt$/);
    expect(await staging.readText(ref.id)).toBe("one\ntwo\nthree");
    await staging.discard(ref.id);
    await expect(staging.readText(ref.id)).rejects.toThrow(/no longer available/);
    await expect(staging.stagePaste("   ")).rejects.toThrow(/Nothing to attach/);
  });

  it("refuses an unknown or malformed staging id", async () => {
    await expect(staging.readText("11111111-2222-4333-8444-555555555555")).rejects.toThrow(/no longer available/);
    await expect(staging.readText("../../etc")).rejects.toThrow(/no longer available/);
    await expect(staging.discard("../x")).rejects.toThrow(/no longer available/);
    await expect(staging.deliver([{ id: "11111111-2222-4333-8444-555555555555", name: "x", bytes: 1, mimeType: "text/plain" }], workspace, false)).rejects.toThrow(/no longer available/);
  });

  it("stages a path from disk", async () => {
    const path = join(base, "source.md");
    await writeFile(path, "# hi");
    expect(await staging.stagePath(path)).toMatchObject({ name: "source.md", bytes: 4, mimeType: "text/markdown" });
    await expect(staging.stagePath(base)).rejects.toThrow(/is not a regular file/);
  });

  it("refuses a link and a special file, and still stages the regular files picked with them", async () => {
    const plain = join(base, "plain.txt");
    await writeFile(plain, "ok");
    await symlink(plain, join(base, "alias.txt"));
    execFileSync("mkfifo", [join(base, "pipe")]);
    await expect(staging.stagePath(join(base, "alias.txt"))).rejects.toThrow(/link to another file/);
    await expect(staging.stagePath(join(base, "pipe"))).rejects.toThrow(/not a regular file/);
    const { attached, refused } = await staging.stagePaths([join(base, "alias.txt"), join(base, "pipe"), plain]);
    expect(attached.map((ref) => ref.name)).toEqual(["plain.txt"]);
    expect(refused).toEqual(["alias.txt", "pipe"]);
  });
});

describe("deliver", () => {
  it("copies into attachments/ and renames on a clash", async () => {
    await mkdir(join(workspace, "attachments"));
    await writeFile(join(workspace, "attachments", "a.txt"), "existing");
    const one = await staging.stageBytes("a.txt", bytes("one"));
    const two = await staging.stageBytes("a.txt", bytes("two"));
    const paths = await staging.deliver([one, two], workspace, false);
    expect(paths).toEqual([join("attachments", "a 2.txt"), join("attachments", "a 3.txt")]);
    expect(await readFile(join(workspace, "attachments", "a.txt"), "utf8")).toBe("existing");
    expect(await readFile(join(workspace, paths[0]!), "utf8")).toBe("one");
    expect(await readFile(join(workspace, paths[1]!), "utf8")).toBe("two");
    // The staged copies stay until the caller discards them.
    expect(await staging.readText(one.id)).toBe("one");
  });

  it("copies into .crew/attachments for a project folder", async () => {
    const ref = await staging.stageBytes("data.csv", bytes("a,b"));
    expect(await staging.deliver([ref], workspace, true)).toEqual([join(".crew", "attachments", "data.csv")]);
    expect(await readdir(join(workspace, ".crew", "attachments"))).toEqual(["data.csv"]);
  });

  it("refuses more than 20 files", async () => {
    const ref = await staging.stageBytes("a.txt", bytes("x"));
    await expect(staging.deliver(Array.from({ length: 21 }, () => ref), workspace, false)).rejects.toThrow(/at most 20 files/);
    await expect(readdir(join(workspace, "attachments"))).rejects.toMatchObject({ code: "ENOENT" });
  });
});

it("sweeps staged files older than a day and keeps fresh ones", async () => {
  const old = await staging.stageBytes("old.txt", bytes("o"));
  const fresh = await staging.stageBytes("fresh.txt", bytes("f"));
  await mkdir(join(base, "staging", "not-a-stage"));
  const twoDaysAgo = new Date(Date.now() - 2 * 24 * 60 * 60 * 1000);
  await utimes(join(base, "staging", old.id), twoDaysAgo, twoDaysAgo);
  await utimes(join(base, "staging", "not-a-stage"), twoDaysAgo, twoDaysAgo);
  await staging.sweep();
  expect((await readdir(join(base, "staging"))).sort()).toEqual([fresh.id, "not-a-stage"].sort());
  await new AttachmentStaging(join(base, "missing")).sweep();
});
