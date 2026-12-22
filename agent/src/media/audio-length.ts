/**
 * The length of a speech clip in seconds, read from its bytes: WAV from its header, MP3 by walking
 * its frames. Null when the format is neither or the bytes cannot be read.
 */
export function audioSeconds(bytes: Uint8Array): number | null {
  const ascii = (at: number, length: number) => String.fromCharCode(...bytes.subarray(at, at + length));
  if (bytes.length >= 44 && ascii(0, 4) === "RIFF" && ascii(8, 4) === "WAVE") return wavSeconds(bytes);
  return mp3Seconds(bytes);
}

function wavSeconds(bytes: Uint8Array): number | null {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let byteRate = 0;
  for (let at = 12; at + 8 <= bytes.length;) {
    const id = String.fromCharCode(...bytes.subarray(at, at + 4));
    const size = view.getUint32(at + 4, true);
    if (id === "fmt " && at + 16 <= bytes.length) byteRate = view.getUint32(at + 16, true);
    if (id === "data") return byteRate > 0 ? round(Math.min(size, bytes.length - at - 8) / byteRate) : null;
    at += 8 + size + (size % 2);
  }
  return null;
}

/** Bit rates (kbps) by MPEG version group and bitrate index, layer III. */
const BITRATES = { v1: [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320], v2: [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160] };
const RATES = { v1: [44100, 48000, 32000], v2: [22050, 24000, 16000], v25: [11025, 12000, 8000] };

function mp3Seconds(bytes: Uint8Array): number | null {
  let at = 0;
  // An ID3v2 tag before the audio: skip it (its size is four 7-bit bytes).
  if (bytes.length > 10 && bytes[0] === 0x49 && bytes[1] === 0x44 && bytes[2] === 0x33) at = 10 + ((bytes[6]! << 21) | (bytes[7]! << 14) | (bytes[8]! << 7) | bytes[9]!);
  let samples = 0, rate = 0, frames = 0;
  while (at + 4 <= bytes.length) {
    if (bytes[at] !== 0xff || (bytes[at + 1]! & 0xe0) !== 0xe0) { at += 1; continue; }
    const version = (bytes[at + 1]! >> 3) & 3, layer = (bytes[at + 1]! >> 1) & 3;
    const bitrateIndex = bytes[at + 2]! >> 4, rateIndex = (bytes[at + 2]! >> 2) & 3, padding = (bytes[at + 2]! >> 1) & 1;
    if (version === 1 || layer !== 1 || bitrateIndex === 0 || bitrateIndex === 15 || rateIndex === 3) { at += 1; continue; }
    const v1 = version === 3;
    const sampleRate = (v1 ? RATES.v1 : version === 2 ? RATES.v2 : RATES.v25)[rateIndex]!;
    const kbps = (v1 ? BITRATES.v1 : BITRATES.v2)[bitrateIndex]!;
    const perFrame = v1 ? 1152 : 576;
    const length = Math.floor((perFrame / 8) * kbps * 1000 / sampleRate) + padding;
    if (length < 4) { at += 1; continue; }
    samples += perFrame; rate = sampleRate; frames += 1;
    at += length;
  }
  return frames > 0 && rate > 0 ? round(samples / rate) : null;
}

const round = (seconds: number) => Math.round(seconds * 10) / 10;
