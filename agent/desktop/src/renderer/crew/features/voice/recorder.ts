import { MAX_RECORDING_BYTES } from "../../../../crew-media.js";
import { problemText, voiceApi } from "./api.js";
import { openMicrophone } from "./microphone.js";
import { t } from "../../locales/use-locale.js";

/** The sample rate recordings are sent at: plenty for speech, a quarter of the bytes of 44.1 kHz. */
const RATE = 16_000;
/** A frame's loudness above this is speech (root mean square of samples in -1..1). */
export const SPEECH_LEVEL = 0.015;
/** Frames in a row above the level before speech counts as started. */
const START_FRAMES = 3;
/** Audio kept before speech starts, so the first syllable is not cut. */
const LEAD_SECONDS = 0.4;

export interface RecorderEvents {
  /** Loudness of the latest frame, 0 to 1, for a meter. */
  level?(level: number): void;
  /** Speech started (voice activity). */
  speech?(): void;
  /** Quiet lasted `pause` seconds after speech: the turn is over. */
  silence?(): void;
  /** The microphone stopped by itself (unplugged, or access taken away) while recording. */
  lost?(): void;
}

/** Why a microphone could not start, in words the user can act on. */
export async function microphoneProblem(error: unknown): Promise<string> {
  const name = (error as Error).name;
  if (name === "NotAllowedError" || name === "SecurityError") {
    const status = await voiceApi.microphone().catch(() => "unknown");
    return status === "denied" || status === "restricted"
      ? t("voice.mic.needsAccess")
      : t("voice.mic.allow");
  }
  if (name === "NotFoundError") return t("voice.mic.none");
  return t("voice.mic.failed", { problem: problemText(error) });
}

/**
 * One microphone capture: 16 kHz mono PCM collected in memory, with a loudness meter and
 * voice-activity detection (speech start, then a pause that ends the turn). `take()` returns the
 * audio since the last take as a WAV file, trimmed to the speech plus a short lead.
 */
export class Recorder {
  private stream: MediaStream | null = null;
  private context: AudioContext | null = null;
  private processor: ScriptProcessorNode | null = null;
  private chunks: Float32Array[] = [];
  private length = 0;
  private loud = 0;
  private quietSince = 0;
  private speechAt = -1;
  private muted = false;
  /** Seconds of quiet after speech that end a turn; 0 turns detection off (dictation). */
  pause = 0;
  /** The longest turn before it is cut and sent, in seconds. */
  maxSeconds = 300;

  constructor(private readonly events: RecorderEvents = {}) {}

  /** Asks for the microphone (macOS prompts the first time) and starts listening. */
  async start(): Promise<void> {
    if (!(await voiceApi.requestMicrophone())) {
      const error = new Error("Microphone access was not granted.");
      error.name = "NotAllowedError";
      throw error;
    }
    this.stream = await openMicrophone({ channelCount: 1, echoCancellation: true, noiseSuppression: true });
    for (const track of this.stream.getAudioTracks()) track.addEventListener("ended", () => { if (this.stream) this.events.lost?.(); }, { once: true });
    this.context = new AudioContext();
    const source = this.context.createMediaStreamSource(this.stream);
    this.processor = this.context.createScriptProcessor(4096, 1, 1);
    const ratio = this.context.sampleRate / RATE;
    this.processor.onaudioprocess = (event) => {
      const input = event.inputBuffer.getChannelData(0);
      let sum = 0;
      for (const sample of input) sum += sample * sample;
      const level = Math.sqrt(sum / input.length);
      this.events.level?.(this.muted ? 0 : Math.min(1, level * 8));
      if (this.muted) return;
      const frame = new Float32Array(Math.floor(input.length / ratio));
      for (let index = 0; index < frame.length; index += 1) frame[index] = input[Math.floor(index * ratio)] ?? 0;
      this.chunks.push(frame);
      this.length += frame.length;
      this.detect(level);
      if (this.length / RATE > this.maxSeconds) this.events.silence?.();
    };
    source.connect(this.processor);
    this.processor.connect(this.context.destination);
  }

  private detect(level: number) {
    if (this.pause <= 0) return;
    const now = this.length / RATE;
    if (level > SPEECH_LEVEL) {
      this.loud += 1;
      this.quietSince = now;
      if (this.speechAt < 0 && this.loud >= START_FRAMES) { this.speechAt = Math.max(0, now - LEAD_SECONDS - 0.8); this.events.speech?.(); }
    } else {
      this.loud = 0;
      if (this.speechAt >= 0 && now - this.quietSince >= this.pause) this.events.silence?.();
    }
  }

  /** Whether speech was heard since the last take. */
  heard(): boolean { return this.speechAt >= 0 || this.pause <= 0; }
  /** Stops hearing without releasing the microphone (the bot is speaking, or the call is muted). */
  setMuted(muted: boolean) { this.muted = muted; if (muted) this.reset(); }
  isMuted() { return this.muted; }
  reset() { this.chunks = []; this.length = 0; this.loud = 0; this.speechAt = -1; this.quietSince = 0; }

  /** The audio so far as a WAV file, then starts a fresh take. */
  take(): Uint8Array | null {
    const from = Math.floor(Math.max(0, this.speechAt) * RATE);
    const samples = new Float32Array(this.length);
    let offset = 0;
    for (const chunk of this.chunks) { samples.set(chunk, offset); offset += chunk.length; }
    this.reset();
    const speech = samples.subarray(from);
    if (speech.length < RATE / 4) return null;
    const wav = encodeWav(speech);
    return wav.byteLength > MAX_RECORDING_BYTES ? wav.subarray(0, MAX_RECORDING_BYTES) : wav;
  }

  stop(): void {
    this.processor?.disconnect();
    this.processor = null;
    for (const track of this.stream?.getTracks() ?? []) track.stop();
    this.stream = null;
    void this.context?.close().catch(() => {});
    this.context = null;
    this.reset();
  }
}

/** 16-bit PCM WAV at 16 kHz mono. */
export function encodeWav(samples: Float32Array): Uint8Array {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  const ascii = (at: number, text: string) => { for (let index = 0; index < text.length; index += 1) view.setUint8(at + index, text.charCodeAt(index)); };
  ascii(0, "RIFF"); view.setUint32(4, 36 + samples.length * 2, true); ascii(8, "WAVE");
  ascii(12, "fmt "); view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, RATE, true); view.setUint32(28, RATE * 2, true); view.setUint16(32, 2, true); view.setUint16(34, 16, true);
  ascii(36, "data"); view.setUint32(40, samples.length * 2, true);
  for (let index = 0; index < samples.length; index += 1) {
    const sample = Math.max(-1, Math.min(1, samples[index]!));
    view.setInt16(44 + index * 2, sample < 0 ? sample * 0x8000 : sample * 0x7fff, true);
  }
  return new Uint8Array(buffer);
}
