import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { localMediaFileOperations, resolveSaveAs, saveOutput, saveWorkingOrOutput, slugFromPrompt, sniffMime, workspacePath } from "./files.js";

export const PNG = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 1, 2, 3]);
export const MP3 = new Uint8Array([0x49, 0x44, 0x33, 4, 0, 0, 0, 0]);
export const MP4 = new Uint8Array([0, 0, 0, 0x18, 0x66, 0x74, 0x79, 0x70, 0x69, 0x73, 0x6f, 0x6d]);

describe("media files", () => {
  it("sniffs the types the tools produce", () => {
    expect(sniffMime(PNG)).toEqual({ mime: "image/png", ext: "png" });
    expect(sniffMime(MP3)).toEqual({ mime: "audio/mpeg", ext: "mp3" });
    expect(sniffMime(MP4)).toEqual({ mime: "video/mp4", ext: "mp4" });
    expect(sniffMime(new TextEncoder().encode("<svg"))).toBeNull();
  });

  it("names files from prompts", () => {
    expect(slugFromPrompt("Draw me a red fox, in the snow!", "image")).toBe("red-fox-in-snow");
    expect(slugFromPrompt("!!!", "image")).toBe("image");
  });

  it("keeps inputs inside the working directory", () => {
    expect(workspacePath("/w", "uploads/a.png")).toEqual({ absolute: "/w/uploads/a.png", relative: "uploads/a.png" });
    expect(workspacePath("/w", "/w/b.png")?.relative).toBe("b.png");
    expect(workspacePath("/w", "../etc/passwd")).toBeUndefined();
    expect(workspacePath("/w", "/etc/passwd")).toBeUndefined();
  });

  it("saves under generated/ without overwriting", async () => {
    const cwd = await mkdtemp(join(tmpdir(), "exp-code-media-"));
    try {
      expect(await saveOutput(localMediaFileOperations, cwd, "fox", "png", PNG)).toBe("generated/fox.png");
      expect(await saveOutput(localMediaFileOperations, cwd, "fox", "png", PNG)).toBe("generated/fox-2.png");
      expect(new Uint8Array(await readFile(join(cwd, "generated/fox-2.png")))).toEqual(PNG);
      // Saves running at once never share a name.
      const names = await Promise.all([1, 2, 3, 4].map(() => saveOutput(localMediaFileOperations, cwd, "owl", "png", PNG)));
      expect(new Set(names).size).toBe(4);
      expect(await localMediaFileOperations.readFile(join(cwd, "generated/fox.png"), 100)).toEqual(PNG);
      await expect(localMediaFileOperations.readFile(join(cwd, "generated/fox.png"), 4)).rejects.toThrow(/larger than/);
    } finally {
      await rm(cwd, { recursive: true, force: true });
    }
  });

  it("checks save_as before anything is spent and never overwrites", async () => {
    const cwd = await mkdtemp(join(tmpdir(), "exp-code-media-"));
    try {
      await writeFile(join(cwd, "taken.png"), PNG);
      await writeFile(join(cwd, "empty.png"), new Uint8Array());
      const files = localMediaFileOperations;
      await expect(resolveSaveAs(files, cwd, "../out.png", ["png"])).rejects.toThrow(/outside the working directory/);
      await expect(resolveSaveAs(files, cwd, "out.txt", ["png", "jpg"])).rejects.toThrow(/must end in .png, .jpg/);
      await expect(resolveSaveAs(files, cwd, "taken.png", ["png"])).rejects.toThrow(/already exists/);
      await expect(resolveSaveAs(files, cwd, "empty.png", ["png"])).rejects.toThrow(/already exists/);
      const target = await resolveSaveAs(files, cwd, "work/Step.JPEG", ["jpg", "jpeg"]);
      expect(target).toMatchObject({ relative: "work/Step.JPEG", ext: "jpeg" });
      expect(await saveWorkingOrOutput(files, cwd, target, "jpg", "step", PNG)).toEqual({ path: "work/Step.JPEG", working: true, note: "" });
      // Taken meanwhile, or another type than its extension: the paid result lands in generated/.
      expect((await saveWorkingOrOutput(files, cwd, target, "jpg", "step", PNG)).path).toBe("generated/step.jpg");
      const png = await resolveSaveAs(files, cwd, "b.png", ["png"]);
      expect(await saveWorkingOrOutput(files, cwd, png, "webp", "b", PNG)).toMatchObject({ path: "generated/b.webp", working: false, note: expect.stringMatching(/produced a .webp file/) });
    } finally {
      await rm(cwd, { recursive: true, force: true });
    }
  });
});
