import { describe, expect, it } from "vitest";
import { encodeGif, fixedPalette, lzwEncode, quantize } from "./gif.js";
import { gradient } from "./png.test.js";

/** GIF LZW decoding, the reader's side, to round-trip the encoder. */
function lzwDecode(data: Uint8Array, minCodeSize: number): number[] {
  const clear = 1 << minCodeSize;
  const end = clear + 1;
  let codeSize = minCodeSize + 1;
  let table: number[][] = [];
  const reset = () => {
    table = Array.from({ length: clear }, (_, i) => [i]);
    table.push([], []);
    codeSize = minCodeSize + 1;
  };
  reset();
  const out: number[] = [];
  let bitPos = 0;
  let previous: number[] | undefined;
  for (;;) {
    let code = 0;
    for (let i = 0; i < codeSize; i += 1) {
      const bit = (data[(bitPos + i) >> 3]! >> ((bitPos + i) & 7)) & 1;
      code |= bit << i;
    }
    bitPos += codeSize;
    if (code === clear) {
      reset();
      previous = undefined;
      continue;
    }
    if (code === end) return out;
    let entry: number[];
    if (code < table.length) entry = table[code]!;
    else entry = [...previous!, previous![0]!];
    out.push(...entry);
    if (previous !== undefined) {
      table.push([...previous, entry[0]!]);
      if (table.length === 1 << codeSize && codeSize < 12) codeSize += 1;
    }
    previous = entry;
  }
}

/** The GIF's blocks: header, loop extension, and how many frames it holds. */
function readGif(bytes: Uint8Array) {
  const ascii = (start: number, length: number) => String.fromCharCode(...bytes.subarray(start, start + length));
  let at = 13 + 768;
  let loop: number | undefined;
  const frames: { delay: number; data: Uint8Array; width: number; height: number }[] = [];
  let delay = 0;
  while (bytes[at] !== 0x3b) {
    if (bytes[at] === 0x21) {
      const label = bytes[at + 1];
      if (label === 0xff && ascii(at + 3, 11) === "NETSCAPE2.0") loop = bytes[at + 16]! | (bytes[at + 17]! << 8);
      if (label === 0xf9) delay = bytes[at + 4]! | (bytes[at + 5]! << 8);
      at += 2;
      while (bytes[at] !== 0) at += bytes[at]! + 1;
      at += 1;
    } else if (bytes[at] === 0x2c) {
      const width = bytes[at + 5]! | (bytes[at + 6]! << 8);
      const height = bytes[at + 7]! | (bytes[at + 8]! << 8);
      at += 11;
      const parts: number[] = [];
      while (bytes[at] !== 0) {
        parts.push(...bytes.subarray(at + 1, at + 1 + bytes[at]!));
        at += bytes[at]! + 1;
      }
      at += 1;
      frames.push({ delay, data: new Uint8Array(parts), width, height });
    } else {
      throw new Error(`unexpected block ${bytes[at]} at ${at}`);
    }
  }
  return { header: ascii(0, 6), width: bytes[6]! | (bytes[7]! << 8), loop, frames };
}

describe("gif", () => {
  it("round-trips LZW, including past the 4,096-code table reset", () => {
    const small = new Uint8Array([1, 1, 1, 2, 1, 1, 1, 2, 3]);
    expect(lzwDecode(lzwEncode(small), 8)).toEqual([...small]);
    const noisy = new Uint8Array(40_000).map((_, i) => (i * 7919 + (i >> 3) * 31) % 251);
    expect(lzwDecode(lzwEncode(noisy), 8)).toEqual([...noisy]);
  });

  it("writes a looping GIF89a with every frame", () => {
    const frame = { width: 5, height: 4, rgba: gradient(5, 4) };
    const second = { width: 5, height: 4, rgba: gradient(5, 4, 0) };
    const gif = readGif(encodeGif([frame, second, frame], { frameDurationMs: 120 }));
    expect(gif.header).toBe("GIF89a");
    expect(gif.width).toBe(5);
    expect(gif.loop).toBe(0);
    expect(gif.frames).toHaveLength(3);
    expect(gif.frames[0]!.delay).toBe(12);
    expect(lzwDecode(gif.frames[0]!.data, 8)).toEqual([...quantize(frame).indices]);
    // A transparent frame keeps its pixels at the transparent index.
    expect(new Set(lzwDecode(gif.frames[1]!.data, 8))).toEqual(new Set([252]));
  });

  it("maps colors onto the fixed palette", () => {
    const palette = fixedPalette();
    const { indices } = quantize({ width: 2, height: 1, rgba: new Uint8Array([255, 255, 255, 255, 0, 0, 0, 255]) });
    expect([...palette.subarray(indices[0]! * 3, indices[0]! * 3 + 3)]).toEqual([255, 255, 255]);
    expect([...palette.subarray(indices[1]! * 3, indices[1]! * 3 + 3)]).toEqual([0, 0, 0]);
  });
});
