/**
 * Animated GIFs from an image model: the model draws ONE sprite sheet (a grid of equally sized
 * cells holding consecutive frames), and the tool slices the grid and encodes the frames as a
 * looping GIF. Also the pixel size of the pictures the tools read (PNG, JPEG, WebP headers), which
 * edit_image uses to check that a markup mask matches its picture.
 */

import type { RgbaImage } from "./png.js";

export const GIF_FRAMES = { min: 2, max: 16, default: 6 } as const;
export const GIF_FRAME_MS = { min: 20, max: 2000, default: 120 } as const;

/** Sheet sizes the image models take, with their pixel dimensions. */
const SHEET_SIZES: Record<string, { width: number; height: number }> = {
  "1024x1024": { width: 1024, height: 1024 },
  "1536x1024": { width: 1536, height: 1024 },
  "1024x1536": { width: 1024, height: 1536 }
};

export interface SheetLayout {
  size: string;
  columns: number;
  rows: number;
  frames: number;
}

/**
 * The grid for `frames` frames: the fewest empty cells, then the squarest cells, on the given
 * sheet size or (when none is fixed) the best of the three the models take.
 */
export function sheetLayout(frames: number, size?: string): SheetLayout {
  const sizes = size !== undefined && SHEET_SIZES[size] !== undefined ? [size] : Object.keys(SHEET_SIZES);
  let best: (SheetLayout & { score: number }) | undefined;
  for (const candidate of sizes) {
    const { width, height } = SHEET_SIZES[candidate]!;
    for (let columns = 1; columns <= frames; columns += 1) {
      const rows = Math.ceil(frames / columns);
      if ((rows - 1) * columns >= frames) continue;
      const empty = rows * columns - frames;
      const score = empty * 0.3 + Math.abs(Math.log(width / columns / (height / rows)));
      if (best === undefined || score < best.score) best = { size: candidate, columns, rows, frames, score };
    }
  }
  const { score: _score, ...layout } = best!;
  return layout;
}

/** The prompt that asks for a sprite sheet of the user's subject. */
export function sheetPrompt(prompt: string, layout: SheetLayout): string {
  const empty = layout.columns * layout.rows - layout.frames;
  return [
    `A sprite sheet: one image divided into a grid of ${layout.columns} columns by ${layout.rows} rows of equally sized cells.`,
    `The first ${layout.frames} cells, read left to right and top to bottom, are ${layout.frames} consecutive frames of one short looping animation of: ${prompt}`,
    "Every frame shows the same subject with the same framing, scale, camera and background; only the motion changes a little from one frame to the next, and the last frame leads back into the first.",
    `Each frame fills its cell exactly. No borders, gutters, grid lines, labels or numbers.${empty > 0 ? ` Leave the last ${empty} cell${empty === 1 ? "" : "s"} plain and empty.` : ""}`
  ].join(" ");
}

/** Cut a decoded sheet into its frames (the cell size rounds down; a sliver at the edge is dropped). */
export function sliceSheet(sheet: RgbaImage, layout: SheetLayout): RgbaImage[] {
  const width = Math.floor(sheet.width / layout.columns);
  const height = Math.floor(sheet.height / layout.rows);
  if (width < 8 || height < 8) throw new Error(`The sheet (${sheet.width}x${sheet.height}) is too small for ${layout.columns}x${layout.rows} frames.`);
  const frames: RgbaImage[] = [];
  for (let index = 0; index < layout.frames; index += 1) {
    const left = (index % layout.columns) * width;
    const top = Math.floor(index / layout.columns) * height;
    const rgba = new Uint8Array(width * height * 4);
    for (let y = 0; y < height; y += 1) {
      const from = ((top + y) * sheet.width + left) * 4;
      rgba.set(sheet.rgba.subarray(from, from + width * 4), y * width * 4);
    }
    frames.push({ width, height, rgba });
  }
  return frames;
}

/** The pixel size of a PNG, JPEG or WebP picture from its header, or null when unreadable. */
export function pictureSize(bytes: Uint8Array): { width: number; height: number } | null {
  const at = (index: number) => bytes[index] ?? 0;
  const be16 = (index: number) => (at(index) << 8) | at(index + 1);
  const le16 = (index: number) => at(index) | (at(index + 1) << 8);
  const ascii = (start: number, text: string) => [...text].every((char, index) => at(start + index) === char.charCodeAt(0));
  if (at(0) === 0x89 && ascii(1, "PNG") && ascii(12, "IHDR")) {
    const u32 = (index: number) => ((at(index) << 24) | (at(index + 1) << 16) | (at(index + 2) << 8) | at(index + 3)) >>> 0;
    return { width: u32(16), height: u32(20) };
  }
  if (at(0) === 0xff && at(1) === 0xd8) {
    let offset = 2;
    while (offset + 9 < bytes.length) {
      if (at(offset) !== 0xff) return null;
      const marker = at(offset + 1);
      if (marker === 0xff) {
        offset += 1;
        continue;
      }
      // Start-of-frame markers (C0 to CF except DHT C4, JPG C8, DAC CC) carry the size.
      if (marker >= 0xc0 && marker <= 0xcf && marker !== 0xc4 && marker !== 0xc8 && marker !== 0xcc) {
        return { height: be16(offset + 5), width: be16(offset + 7) };
      }
      offset += 2 + be16(offset + 2);
    }
    return null;
  }
  if (ascii(0, "RIFF") && ascii(8, "WEBP")) {
    if (ascii(12, "VP8 ")) return { width: le16(26) & 0x3fff, height: le16(28) & 0x3fff };
    if (ascii(12, "VP8L")) {
      const bits = at(21) | (at(22) << 8) | (at(23) << 16) | (at(24) << 24);
      return { width: (bits & 0x3fff) + 1, height: ((bits >>> 14) & 0x3fff) + 1 };
    }
    if (ascii(12, "VP8X")) {
      return { width: (at(24) | (at(25) << 8) | (at(26) << 16)) + 1, height: (at(27) | (at(28) << 8) | (at(29) << 16)) + 1 };
    }
  }
  return null;
}
