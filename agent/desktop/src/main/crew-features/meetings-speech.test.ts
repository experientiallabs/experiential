import { describe, expect, it } from "vitest";
import { audioSeconds, chooseSpeechModel, synthesizeSpeech } from "./meetings-speech.js";

const gateway = { baseUrl: "http://gw.test/v1", apiKey: "xpl_secret_key_123456" };

/** `count` MPEG-1 layer III frames at 128 kbps, 44.1 kHz (417 bytes each, 1152 samples). */
function mp3(count: number): Uint8Array {
  const frame = new Uint8Array(417);
  frame.set([0xff, 0xfb, 0x90, 0x00]);
  const out = new Uint8Array(417 * count);
  for (let n = 0; n < count; n += 1) out.set(frame, n * 417);
  return out;
}
function wav(seconds: number): Uint8Array {
  const rate = 8000;
  const data = rate * seconds;
  const bytes = new Uint8Array(44 + data);
  const view = new DataView(bytes.buffer);
  const put = (at: number, text: string) => [...text].forEach((char, n) => { bytes[at + n] = char.charCodeAt(0); });
  put(0, "RIFF"); view.setUint32(4, 36 + data, true); put(8, "WAVE");
  put(12, "fmt "); view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true); view.setUint32(24, rate, true); view.setUint32(28, rate, true);
  put(36, "data"); view.setUint32(40, data, true);
  return bytes;
}

describe("speech", () => {
  it("picks a speech model, never a transcription one", () => {
    expect(chooseSpeechModel({ data: [{ id: "whisper-1" }, { id: "gpt-4o-mini-tts" }, { id: "deepgram/aura-2" }] })).toBe("deepgram/aura-2");
    expect(chooseSpeechModel({ data: [{ id: "gpt-4o-transcribe" }, { id: "tts-1" }] })).toBe("tts-1");
    expect(chooseSpeechModel({ data: [{ id: "gpt-6" }] })).toBeNull();
  });

  it("measures MP3 and WAV lengths", () => {
    expect(audioSeconds(mp3(100))).toBeCloseTo((100 * 1152) / 44100, 5);
    expect(audioSeconds(wav(2))).toBe(2);
    expect(audioSeconds(new Uint8Array([1, 2, 3]))).toBeNull();
  });

  it("posts to /audio/speech with the listed model and fails in one line without the key", async () => {
    const calls: { url: string; init?: RequestInit }[] = [];
    const answers = [() => new Response(JSON.stringify({ data: [{ id: "deepgram/aura-2" }] })), () => new Response(mp3(3) as Uint8Array<ArrayBuffer>)];
    const fetcher = (async (url: string, init?: RequestInit) => { calls.push({ url, init }); return answers.shift()!(); }) as typeof fetch;
    const made = await synthesizeSpeech(gateway, " Hello there. ", { fetch: fetcher });
    expect(made.model).toBe("deepgram/aura-2");
    expect(made.bytes.length).toBe(417 * 3);
    expect(calls[1]!.url).toBe("http://gw.test/v1/audio/speech");
    expect(JSON.parse(String(calls[1]!.init!.body))).toEqual({ model: "deepgram/aura-2", input: "Hello there.", response_format: "mp3" });

    const failing = [() => new Response(JSON.stringify({ data: [{ id: "tts-1" }] })), () => new Response(JSON.stringify({ error: { message: `no ${gateway.apiKey}` } }), { status: 402 })];
    const refusing = (async () => failing.shift()!()) as typeof fetch;
    await expect(synthesizeSpeech(gateway, "Hi", { fetch: refusing })).rejects.toThrow("Speech failed (HTTP 402): no [redacted]");
    await expect(synthesizeSpeech(gateway, "  ")).rejects.toThrow("Give the words to speak.");
    await expect(synthesizeSpeech(null, "Hi")).rejects.toThrow("Sign in to make speech.");
  });
});
