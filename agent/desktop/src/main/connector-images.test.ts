import { mkdtemp, readFile, rm, writeFile, mkdir } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { modelImages, saveToolImages } from "./connector-images.js";

const PIXEL = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8DwHwAFBQIAX8jx0gAAAABJRU5ErkJggg==";
let root: string | null = null;
afterEach(async () => { if (root) await rm(root, { recursive: true, force: true }); root = null; });

describe("a connector's pictures in the chat", () => {
  it("saves pictures by their bytes into generated/ and lists them as media; skips what is not a picture", async () => {
    root = await mkdtemp(join(tmpdir(), "connector-images-"));
    const media = await saveToolImages(root, "fixture-picture", [
      { data: PIXEL, mimeType: "image/jpeg" },
      { data: Buffer.from("<svg/>").toString("base64"), mimeType: "image/png" },
      { data: PIXEL, mimeType: "image/png" },
    ], "Fixture", 1_000);
    expect(media).toEqual([
      { kind: "image", path: "generated/fixture-picture-rs.png", mimeType: "image/png", bytes: 70, model: "Fixture" },
      { kind: "image", path: "generated/fixture-picture-rs-3.png", mimeType: "image/png", bytes: 70, model: "Fixture" },
    ]);
    expect((await readFile(join(root, media[0]!.path))).toString("base64")).toBe(PIXEL);
  });

  it("types the pictures for the model by their bytes and drops what is not a picture", () => {
    expect(modelImages([
      { data: PIXEL, mimeType: "image/jpeg" },
      { data: Buffer.from("<svg/>").toString("base64"), mimeType: "image/png" },
      { data: PIXEL, mimeType: "application/octet-stream" },
    ])).toEqual([{ data: PIXEL, mimeType: "image/png" }, { data: PIXEL, mimeType: "image/png" }]);
  });

  it("never replaces a file already there", async () => {
    root = await mkdtemp(join(tmpdir(), "connector-images-"));
    await mkdir(join(root, "generated"));
    await writeFile(join(root, "generated/x-rs.png"), "mine");
    expect(await saveToolImages(root, "x", [{ data: PIXEL, mimeType: "image/png" }], "X", 1_000)).toEqual([]);
    expect(await readFile(join(root, "generated/x-rs.png"), "utf8")).toBe("mine");
  });
});
