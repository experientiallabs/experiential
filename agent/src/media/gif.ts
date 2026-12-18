/**
 * An animated GIF89a encoder in pure TypeScript: RGBA frames are reduced to one fixed palette
 * (6 red x 7 green x 6 blue levels, with a light ordered dither so gradients do not band), LZW
 * compressed, and written as a looping animation with the NETSCAPE2.0 block.
 */

import type { RgbaImage } from "./png.js";

const RED_LEVELS = 6;
const GREEN_LEVELS = 7;
const BLUE_LEVELS = 6;
/** The palette index fully transparent pixels take (after the 252 color cells). */
const TRANSPARENT_INDEX = RED_LEVELS * GREEN_LEVELS * BLUE_LEVELS;

/** The fixed palette: 252 color cells, then black padding to 256 entries. */
export function fixedPalette(): Uint8Array {
  const palette = new Uint8Array(256 * 3);
  let at = 0;
  for (let r = 0; r < RED_LEVELS; r += 1)
    for (let g = 0; g < GREEN_LEVELS; g += 1)
      for (let b = 0; b < BLUE_LEVELS; b += 1) {
        palette[at++] = Math.round((r * 255) / (RED_LEVELS - 1));
        palette[at++] = Math.round((g * 255) / (GREEN_LEVELS - 1));
        palette[at++] = Math.round((b * 255) / (BLUE_LEVELS - 1));
      }
  return palette;
}

const BAYER = [0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5];

const level = (value: number, levels: number, threshold: number) => {
  const scaled = (value * (levels - 1)) / 255 + threshold;
  return Math.min(levels - 1, Math.max(0, Math.floor(scaled)));
};

/** One frame's palette indices, and whether any pixel is transparent. */
export function quantize(image: RgbaImage): { indices: Uint8Array; transparent: boolean } {
  const indices = new Uint8Array(image.width * image.height);
  let transparent = false;
  for (let y = 0; y < image.height; y += 1) {
    for (let x = 0; x < image.width; x += 1) {
      const pixel = y * image.width + x;
      const at = pixel * 4;
      if (image.rgba[at + 3]! < 128) {
        indices[pixel] = TRANSPARENT_INDEX;
        transparent = true;
        continue;
      }
      const threshold = (BAYER[(y & 3) * 4 + (x & 3)]! + 0.5) / 16;
      const r = level(image.rgba[at]!, RED_LEVELS, threshold);
      const g = level(image.rgba[at + 1]!, GREEN_LEVELS, threshold);
      const b = level(image.rgba[at + 2]!, BLUE_LEVELS, threshold);
      indices[pixel] = (r * GREEN_LEVELS + g) * BLUE_LEVELS + b;
    }
  }
  return { indices, transparent };
}

/** GIF's variable-width LZW over 8-bit indices, packed least significant bit first. */
export function lzwEncode(indices: Uint8Array, minCodeSize = 8): Uint8Array {
  const clear = 1 << minCodeSize;
  const end = clear + 1;
  const out: number[] = [];
  let buffer = 0;
  let bits = 0;
  let codeSize = minCodeSize + 1;
  const emit = (code: number) => {
    buffer |= code << bits;
    bits += codeSize;
    while (bits >= 8) {
      out.push(buffer & 0xff);
      buffer >>>= 8;
      bits -= 8;
    }
  };
  let table = new Map<number, number>();
  let next = end + 1;
  emit(clear);
  if (indices.length === 0) {
    emit(end);
    if (bits > 0) out.push(buffer & 0xff);
    return new Uint8Array(out);
  }
  let prefix = indices[0]!;
  for (let i = 1; i < indices.length; i += 1) {
    const value = indices[i]!;
    const key = (prefix << 8) | value;
    const found = table.get(key);
    if (found !== undefined) {
      prefix = found;
      continue;
    }
    emit(prefix);
    if (next < 4096) {
      table.set(key, next);
      if (next === 1 << codeSize && codeSize < 12) codeSize += 1;
      next += 1;
    } else {
      emit(clear);
      table = new Map();
      next = end + 1;
      codeSize = minCodeSize + 1;
    }
    prefix = value;
  }
  emit(prefix);
  emit(end);
  if (bits > 0) out.push(buffer & 0xff);
  return new Uint8Array(out);
}

export interface GifOptions {
  /** How long each frame shows, in milliseconds (GIF stores hundredths of a second). */
  frameDurationMs: number;
  /** Loop count; 0 loops forever. */
  loops?: number;
}

/** Encode same-sized RGBA frames as an animated GIF89a. */
export function encodeGif(frames: RgbaImage[], options: GifOptions): Uint8Array {
  const first = frames[0];
  if (first === undefined) throw new Error("A GIF needs at least one frame.");
  if (frames.some((frame) => frame.width !== first.width || frame.height !== first.height)) throw new Error("Every GIF frame must be the same size.");
  const out: number[] = [];
  const ascii = (text: string) => out.push(...[...text].map((char) => char.charCodeAt(0)));
  const word = (value: number) => out.push(value & 0xff, (value >> 8) & 0xff);
  ascii("GIF89a");
  word(first.width);
  word(first.height);
  // A global color table of 256 entries (2^(7+1)), 8-bit color resolution.
  out.push(0xf7, 0, 0);
  out.push(...fixedPalette());
  // NETSCAPE2.0 application extension: loop.
  out.push(0x21, 0xff, 0x0b);
  ascii("NETSCAPE2.0");
  out.push(0x03, 0x01);
  word(options.loops ?? 0);
  out.push(0x00);
  const delay = Math.max(2, Math.round(options.frameDurationMs / 10));
  for (const frame of frames) {
    const { indices, transparent } = quantize(frame);
    // Graphic control: restore to background between transparent frames so they do not smear.
    out.push(0x21, 0xf9, 0x04, ((transparent ? 2 : 1) << 2) | (transparent ? 1 : 0));
    word(delay);
    out.push(transparent ? TRANSPARENT_INDEX : 0, 0x00);
    out.push(0x2c);
    word(0);
    word(0);
    word(frame.width);
    word(frame.height);
    out.push(0x00, 8);
    const data = lzwEncode(indices, 8);
    for (let at = 0; at < data.length; at += 255) {
      const block = data.subarray(at, at + 255);
      out.push(block.length, ...block);
    }
    out.push(0x00);
  }
  out.push(0x3b);
  return new Uint8Array(out);
}
