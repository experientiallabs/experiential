import { crc32, deflateSync } from "node:zlib";
import { describe, expect, it } from "vitest";
import { decodePng, isPng, PngError, pngHasAlpha, readPngHeader } from "./png.js";

const paeth = (a: number, b: number, c: number) => {
  const p = a + b - c;
  const [pa, pb, pc] = [Math.abs(p - a), Math.abs(p - b), Math.abs(p - c)];
  return pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
};

function chunk(type: string, data: Uint8Array): Buffer {
  const head = Buffer.alloc(8);
  head.writeUInt32BE(data.length, 0);
  head.write(type, 4, "ascii");
  const crc = Buffer.alloc(4);
  crc.writeUInt32BE(crc32(Buffer.concat([head.subarray(4), data])) >>> 0, 0);
  return Buffer.concat([head, data, crc]);
}

/**
 * A PNG of RGBA pixels (written as RGBA, or RGB when `alpha` is false), each row with a
 * different filter so the decoder's unfiltering is exercised.
 */
export function encodePng(width: number, height: number, rgba: Uint8Array, options: { alpha?: boolean; bitDepth?: number; colorType?: number; interlace?: number } = {}): Uint8Array {
  const alpha = options.alpha ?? true;
  const channels = alpha ? 4 : 3;
  const stride = width * channels;
  const raw = Buffer.alloc((stride + 1) * height);
  let previous = new Uint8Array(stride);
  for (let y = 0; y < height; y += 1) {
    const line = new Uint8Array(stride);
    for (let x = 0; x < width; x += 1) for (let c = 0; c < channels; c += 1) line[x * channels + c] = rgba[(y * width + x) * 4 + c]!;
    const filter = y % 5;
    raw[y * (stride + 1)] = filter;
    for (let i = 0; i < stride; i += 1) {
      const left = i >= channels ? line[i - channels]! : 0;
      const up = previous[i]!;
      const upLeft = i >= channels ? previous[i - channels]! : 0;
      const predictor = [0, left, up, (left + up) >> 1, paeth(left, up, upLeft)][filter]!;
      raw[y * (stride + 1) + 1 + i] = (line[i]! - predictor) & 0xff;
    }
    previous = line;
  }
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = options.bitDepth ?? 8;
  ihdr[9] = options.colorType ?? (alpha ? 6 : 2);
  ihdr[12] = options.interlace ?? 0;
  const signature = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
  return new Uint8Array(Buffer.concat([signature, chunk("IHDR", ihdr), chunk("IDAT", deflateSync(raw)), chunk("IEND", new Uint8Array())]));
}

/** A width x height picture whose pixels encode their own position. */
export function gradient(width: number, height: number, alpha = 255): Uint8Array {
  const rgba = new Uint8Array(width * height * 4);
  for (let y = 0; y < height; y += 1)
    for (let x = 0; x < width; x += 1) rgba.set([(x * 37) & 0xff, (y * 53) & 0xff, (x * y) & 0xff, alpha], (y * width + x) * 4);
  return rgba;
}

describe("png", () => {
  it("decodes RGBA and RGB pictures through every row filter", () => {
    const pixels = gradient(7, 11);
    expect(decodePng(encodePng(7, 11, pixels))).toEqual({ width: 7, height: 11, rgba: pixels });
    const rgb = decodePng(encodePng(7, 11, gradient(7, 11, 0), { alpha: false }));
    expect(rgb.rgba).toEqual(pixels);
  });

  it("reads headers and transparency, and refuses layouts it cannot read", () => {
    const png = encodePng(3, 2, gradient(3, 2));
    expect(isPng(png)).toBe(true);
    expect(readPngHeader(png)).toEqual({ width: 3, height: 2, bitDepth: 8, colorType: 6, interlace: 0 });
    expect(pngHasAlpha(png)).toBe(true);
    expect(pngHasAlpha(encodePng(3, 2, gradient(3, 2), { alpha: false }))).toBe(false);
    expect(() => decodePng(encodePng(3, 2, gradient(3, 2), { bitDepth: 16 }))).toThrow(/only 8-bit RGB or RGBA/);
    expect(() => decodePng(encodePng(3, 2, gradient(3, 2), { interlace: 1 }))).toThrow(/interlaced/);
    expect(() => readPngHeader(new Uint8Array([1, 2, 3]))).toThrow(PngError);
  });
});
