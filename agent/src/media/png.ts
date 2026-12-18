/**
 * A small PNG reader in pure TypeScript: the IHDR header (size, color type) of any PNG, and the
 * pixels of a non-interlaced 8-bit RGB or RGBA one, unfiltered into RGBA. It is what the GIF path
 * needs to slice a model's sprite sheet and what edit_image needs to check a markup mask; it
 * refuses every other layout by name rather than guessing.
 */

import { inflateSync } from "node:zlib";

/** A PNG this reader cannot use, with a message safe to show the model. */
export class PngError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "PngError";
  }
}

export interface PngHeader {
  width: number;
  height: number;
  bitDepth: number;
  /** 0 gray, 2 RGB, 3 palette, 4 gray with alpha, 6 RGBA. */
  colorType: number;
  interlace: number;
}

/** A decoded picture: `rgba` holds width x height x 4 bytes, row by row. */
export interface RgbaImage {
  width: number;
  height: number;
  rgba: Uint8Array;
}

const SIGNATURE = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];
/** The largest picture decoded (a 2048 x 2048 sheet), so a hostile header cannot ask for gigabytes. */
export const MAX_PNG_PIXELS = 2048 * 2048;

const u32 = (bytes: Uint8Array, at: number) => ((bytes[at]! << 24) | (bytes[at + 1]! << 16) | (bytes[at + 2]! << 8) | bytes[at + 3]!) >>> 0;

/** Whether the bytes start with the PNG signature. */
export const isPng = (bytes: Uint8Array) => bytes.length >= 8 && SIGNATURE.every((value, index) => bytes[index] === value);

/** The IHDR of a PNG (the first chunk), or a PngError. */
export function readPngHeader(bytes: Uint8Array): PngHeader {
  if (!isPng(bytes)) throw new PngError("This is not a PNG file.");
  if (bytes.length < 33 || String.fromCharCode(...bytes.subarray(12, 16)) !== "IHDR") throw new PngError("This PNG has no header.");
  const header = { width: u32(bytes, 16), height: u32(bytes, 20), bitDepth: bytes[24]!, colorType: bytes[25]!, interlace: bytes[28]! };
  if (header.width === 0 || header.height === 0) throw new PngError("This PNG is empty.");
  return header;
}

/** Whether a PNG's layout carries transparency (an alpha channel, or a tRNS chunk). */
export function pngHasAlpha(bytes: Uint8Array): boolean {
  const header = readPngHeader(bytes);
  if (header.colorType === 4 || header.colorType === 6) return true;
  for (const chunk of chunks(bytes)) {
    if (chunk.type === "tRNS") return true;
    if (chunk.type === "IDAT") return false;
  }
  return false;
}

function* chunks(bytes: Uint8Array): Generator<{ type: string; data: Uint8Array }> {
  let at = 8;
  while (at + 12 <= bytes.length) {
    const length = u32(bytes, at);
    const type = String.fromCharCode(...bytes.subarray(at + 4, at + 8));
    const end = at + 12 + length;
    if (end > bytes.length) throw new PngError("This PNG is truncated.");
    yield { type, data: bytes.subarray(at + 8, at + 8 + length) };
    if (type === "IEND") return;
    at = end;
  }
}

const paeth = (a: number, b: number, c: number) => {
  const p = a + b - c;
  const pa = Math.abs(p - a);
  const pb = Math.abs(p - b);
  const pc = Math.abs(p - c);
  return pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
};

/** Decode a non-interlaced 8-bit RGB or RGBA PNG into RGBA pixels. */
export function decodePng(bytes: Uint8Array): RgbaImage {
  const header = readPngHeader(bytes);
  if (header.bitDepth !== 8 || (header.colorType !== 2 && header.colorType !== 6)) {
    throw new PngError(`This PNG is ${header.bitDepth}-bit color type ${header.colorType}; only 8-bit RGB or RGBA pictures can be read.`);
  }
  if (header.interlace !== 0) throw new PngError("This PNG is interlaced; only non-interlaced pictures can be read.");
  if (header.width * header.height > MAX_PNG_PIXELS) throw new PngError(`This PNG is ${header.width}x${header.height}, larger than can be read.`);
  const parts: Uint8Array[] = [];
  for (const chunk of chunks(bytes)) if (chunk.type === "IDAT") parts.push(chunk.data);
  if (parts.length === 0) throw new PngError("This PNG has no image data.");
  let raw: Uint8Array;
  try {
    raw = new Uint8Array(inflateSync(Buffer.concat(parts)));
  } catch (error) {
    throw new PngError(`This PNG's image data is damaged: ${(error as Error).message}`);
  }
  const channels = header.colorType === 6 ? 4 : 3;
  const stride = header.width * channels;
  if (raw.length < (stride + 1) * header.height) throw new PngError("This PNG's image data is short.");
  const out = new Uint8Array(header.width * header.height * 4);
  let previous = new Uint8Array(stride);
  for (let y = 0; y < header.height; y += 1) {
    const start = y * (stride + 1);
    const filter = raw[start]!;
    const line = raw.slice(start + 1, start + 1 + stride);
    for (let x = 0; x < stride; x += 1) {
      const left = x >= channels ? line[x - channels]! : 0;
      const up = previous[x]!;
      const upLeft = x >= channels ? previous[x - channels]! : 0;
      switch (filter) {
        case 0:
          break;
        case 1:
          line[x] = (line[x]! + left) & 0xff;
          break;
        case 2:
          line[x] = (line[x]! + up) & 0xff;
          break;
        case 3:
          line[x] = (line[x]! + ((left + up) >> 1)) & 0xff;
          break;
        case 4:
          line[x] = (line[x]! + paeth(left, up, upLeft)) & 0xff;
          break;
        default:
          throw new PngError(`This PNG uses an unknown row filter (${filter}).`);
      }
    }
    for (let x = 0; x < header.width; x += 1) {
      const to = (y * header.width + x) * 4;
      const from = x * channels;
      out[to] = line[from]!;
      out[to + 1] = line[from + 1]!;
      out[to + 2] = line[from + 2]!;
      out[to + 3] = channels === 4 ? line[from + 3]! : 255;
    }
    previous = line;
  }
  return { width: header.width, height: header.height, rgba: out };
}
