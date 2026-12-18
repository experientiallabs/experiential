import { describe, expect, it } from "vitest";
import { encodePng, gradient } from "./png.test.js";
import { decodePng } from "./png.js";
import { pictureSize, sheetLayout, sheetPrompt, sliceSheet } from "./sprite.js";

describe("sprite sheets", () => {
  it("picks grids with square cells and few empty ones", () => {
    expect(sheetLayout(6)).toEqual({ size: "1536x1024", columns: 3, rows: 2, frames: 6 });
    expect(sheetLayout(4)).toEqual({ size: "1024x1024", columns: 2, rows: 2, frames: 4 });
    expect(sheetLayout(16)).toEqual({ size: "1024x1024", columns: 4, rows: 4, frames: 16 });
    expect(sheetLayout(6, "1024x1536")).toMatchObject({ size: "1024x1536", columns: 2, rows: 3 });
    expect(sheetPrompt("a cat", sheetLayout(5))).toMatch(/grid of 3 columns by 2 rows.*first 5 cells.*No borders.*last 1 cell plain/s);
  });

  it("slices the frames in reading order", () => {
    const sheet = decodePng(encodePng(30, 20, gradient(30, 20)));
    const frames = sliceSheet(sheet, { size: "1536x1024", columns: 3, rows: 2, frames: 5 });
    expect(frames).toHaveLength(5);
    expect(frames[4]).toMatchObject({ width: 10, height: 10 });
    // The fifth frame starts at column 1, row 1: pixel (10, 10) of the sheet.
    expect([...frames[4]!.rgba.subarray(0, 4)]).toEqual([...sheet.rgba.subarray((10 * 30 + 10) * 4, (10 * 30 + 10) * 4 + 4)]);
  });

  it("reads picture sizes from PNG, JPEG and WebP headers", () => {
    expect(pictureSize(encodePng(12, 34, gradient(12, 34)))).toEqual({ width: 12, height: 34 });
    const jpeg = new Uint8Array([0xff, 0xd8, 0xff, 0xe0, 0, 4, 0, 0, 0xff, 0xc0, 0, 11, 8, 0, 34, 0, 12, 3, 0, 0, 0]);
    expect(pictureSize(jpeg)).toEqual({ width: 12, height: 34 });
    const webp = new Uint8Array(30);
    webp.set(new TextEncoder().encode("RIFF"), 0);
    webp.set(new TextEncoder().encode("WEBPVP8X"), 8);
    webp.set([11, 0, 0, 33, 0, 0], 24);
    expect(pictureSize(webp)).toEqual({ width: 12, height: 34 });
    expect(pictureSize(new Uint8Array([1, 2, 3]))).toBeNull();
  });
});
