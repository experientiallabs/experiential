import { describe, expect, it } from "vitest";
import { audioSeconds } from "./audio-length.js";

function wav(seconds: number, rate = 16_000): Uint8Array {
  const count = Math.round(seconds * rate);
  const out = Buffer.alloc(44 + count * 2);
  out.write("RIFF", 0); out.writeUInt32LE(36 + count * 2, 4); out.write("WAVE", 8); out.write("fmt ", 12);
  out.writeUInt32LE(16, 16); out.writeUInt16LE(1, 20); out.writeUInt16LE(1, 22); out.writeUInt32LE(rate, 24); out.writeUInt32LE(rate * 2, 28);
  out.writeUInt16LE(2, 32); out.writeUInt16LE(16, 34); out.write("data", 36); out.writeUInt32LE(count * 2, 40);
  return new Uint8Array(out);
}
/** `frames` MPEG-1 layer III frames at 128 kbps, 44.1 kHz (417 bytes each, no padding). */
function mp3(frames: number): Uint8Array {
  const frame = Buffer.alloc(417); frame[0] = 0xff; frame[1] = 0xfb; frame[2] = 0x90; frame[3] = 0x64;
  return new Uint8Array(Buffer.concat(Array.from({ length: frames }, () => frame)));
}

describe("audioSeconds", () => {
  it("reads a WAV's length from its header", () => { expect(audioSeconds(wav(2.5))).toBe(2.5); });
  it("counts an MP3's frames", () => { expect(audioSeconds(mp3(100))).toBe(2.6); });
  it("skips an ID3 tag", () => {
    const tag = new Uint8Array([0x49, 0x44, 0x33, 4, 0, 0, 0, 0, 0, 10, ...new Array(10).fill(0)]);
    expect(audioSeconds(new Uint8Array([...tag, ...mp3(38)]))).toBe(1);
  });
  it("answers null for bytes it cannot read", () => { expect(audioSeconds(new Uint8Array([1, 2, 3, 4, 5]))).toBeNull(); });
});
