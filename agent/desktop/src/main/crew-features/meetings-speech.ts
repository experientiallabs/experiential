import { problemLine } from "./meetings-transcribe.js";
import type { CrewGateway } from "./types.js";

/**
 * Text to speech through the signed-in gateway (`/v1/audio/speech`), for `generate_speech` and
 * `send_voice_note`. The model comes from `GET /v1/models`: speech families, best first.
 */

const PREFERRED: readonly RegExp[] = [/aura/i, /tts|speech/i];
export const SPEECH_MAX_CHARS = 4_000;

export function chooseSpeechModel(listing: unknown): string | null {
  const data = (listing as { data?: unknown } | null)?.data;
  if (!Array.isArray(data)) return null;
  const ids = data.map((entry) => (entry as { id?: unknown } | null)?.id).filter((id): id is string => typeof id === "string" && id !== "");
  for (const family of PREFERRED) {
    const found = ids.find((id) => family.test(id) && !/transcri|whisper/i.test(id));
    if (found) return found;
  }
  return null;
}

const MPEG1_L3 = [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320];
const MPEG2_L3 = [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160];
const RATES: Record<number, number[]> = { 3: [44100, 48000, 32000], 2: [22050, 24000, 16000], 0: [11025, 12000, 8000] };

/** Seconds of audio in an MP3 (layer III frames) or a PCM WAV, or null when it is neither. */
export function audioSeconds(bytes: Uint8Array): number | null {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const text = (at: number, length: number) => String.fromCharCode(...bytes.subarray(at, at + length));
  if (bytes.length >= 44 && text(0, 4) === "RIFF" && text(8, 4) === "WAVE") {
    let byteRate = 0;
    for (let at = 12; at + 8 <= bytes.length;) {
      const id = text(at, 4);
      const size = view.getUint32(at + 4, true);
      if (id === "fmt ") byteRate = view.getUint32(at + 16, true);
      if (id === "data") return byteRate ? Math.min(size, bytes.length - at - 8) / byteRate : null;
      at += 8 + size + (size % 2);
    }
    return null;
  }
  let at = 0;
  if (text(0, 3) === "ID3" && bytes.length > 10) at = 10 + (((bytes[6]! & 0x7f) << 21) | ((bytes[7]! & 0x7f) << 14) | ((bytes[8]! & 0x7f) << 7) | (bytes[9]! & 0x7f));
  let total = 0;
  let frames = 0;
  while (at + 4 <= bytes.length) {
    if (bytes[at] !== 0xff || (bytes[at + 1]! & 0xe0) !== 0xe0) { at += 1; continue; }
    const version = (bytes[at + 1]! >> 3) & 3;
    const layer = (bytes[at + 1]! >> 1) & 3;
    const bitrateIndex = bytes[at + 2]! >> 4;
    const rateIndex = (bytes[at + 2]! >> 2) & 3;
    const padding = (bytes[at + 2]! >> 1) & 1;
    const rate = RATES[version]?.[rateIndex];
    const kbps = (version === 3 ? MPEG1_L3 : MPEG2_L3)[bitrateIndex];
    if (version === 1 || layer !== 1 || !rate || !kbps) { at += 1; continue; }
    const samples = version === 3 ? 1152 : 576;
    const length = Math.floor((samples / 8) * kbps * 1000 / rate) + padding;
    total += samples / rate;
    frames += 1;
    at += length;
  }
  return frames ? total : null;
}

/** Speaks `text` with the best speech model of the listing; answers MP3 bytes and the model used. */
export async function synthesizeSpeech(gateway: CrewGateway | null, text: string, options: { fetch?: typeof fetch; signal?: AbortSignal } = {}): Promise<{ bytes: Uint8Array; model: string }> {
  if (!gateway) throw new Error("Sign in to make speech.");
  const input = text.trim();
  if (!input) throw new Error("Give the words to speak.");
  if (input.length > SPEECH_MAX_CHARS) throw new Error(`Speech is limited to ${SPEECH_MAX_CHARS.toLocaleString("en-US")} characters at a time.`);
  const fetcher = options.fetch ?? fetch;
  const base = gateway.baseUrl.replace(/\/+$/, "");
  const headers = { authorization: `Bearer ${gateway.apiKey}` };
  const signal = (ms: number) => options.signal ? AbortSignal.any([options.signal, AbortSignal.timeout(ms)]) : AbortSignal.timeout(ms);
  const fail = (error: unknown): never => {
    throw new Error((error as Error).name === "TimeoutError" ? "Speech failed: the gateway took too long to answer." : "Speech failed: could not reach the gateway.");
  };
  const listing = await fetcher(`${base}/models`, { headers, signal: signal(15_000) }).catch(fail);
  const listingText = await listing.text();
  if (listing.status !== 200) throw new Error(problemLine(gateway, listing.status, listingText).replace("Transcription", "Speech"));
  let parsed: unknown = null;
  try { parsed = JSON.parse(listingText); } catch { /* no models */ }
  const model = chooseSpeechModel(parsed);
  if (!model) throw new Error("No speech model is available on your account.");
  const answer = await fetcher(`${base}/audio/speech`, {
    method: "POST", headers: { ...headers, "content-type": "application/json" }, signal: signal(120_000),
    body: JSON.stringify({ model, input, response_format: "mp3" }),
  }).catch(fail);
  if (answer.status !== 200) throw new Error(problemLine(gateway, answer.status, await answer.text()).replace("Transcription", "Speech"));
  const bytes = new Uint8Array(await answer.arrayBuffer());
  if (!bytes.length) throw new Error("Speech failed: the model returned no audio.");
  return { bytes, model };
}
