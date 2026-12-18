import { redactSecrets } from "./knowledge-io.js";
import type { CrewGateway } from "./types.js";

/**
 * Meeting audio to timestamped text, through the signed-in gateway only: the model comes from
 * `GET /v1/models` (speech recognition families, best first), never a fixed id or a vendor key.
 */

/** One speaker turn (or one segment when the model does not tell speakers apart). */
export interface TranscriptLine { atMs: number; speaker?: string; text: string }
export interface Transcription { model: string; lines: TranscriptLine[]; speakers: string[]; durationMs: number }
/** A piece of one recording: standalone audio that starts `offsetMs` after the recording began. */
export interface AudioPiece { bytes: Uint8Array; offsetMs: number; name: string; mimeType: string }

/** Families that take `/audio/transcriptions`, best first; they only order what the listing has. */
const PREFERRED: readonly RegExp[] = [/deepgram|nova|flux/i, /whisper|transcribe/i];
const LISTING_TIMEOUT_MS = 15_000;
const TRANSCRIBE_TIMEOUT_MS = 10 * 60_000;

/** The best transcription model a `GET /v1/models` body lists, or null. */
export function chooseTranscriptionModel(listing: unknown): string | null {
  const data = (listing as { data?: unknown } | null)?.data;
  if (!Array.isArray(data)) return null;
  const ids = data.map((entry) => (entry as { id?: unknown } | null)?.id).filter((id): id is string => typeof id === "string" && id !== "");
  for (const family of PREFERRED) {
    const found = ids.find((id) => family.test(id));
    if (found) return found;
  }
  return null;
}

/** One line for any failure: no key, no body dump, no secrets. */
export function problemLine(gateway: CrewGateway, status: number | null, raw: string): string {
  let detail = raw;
  try {
    const parsed = JSON.parse(raw) as { error?: { message?: unknown } | string; message?: unknown };
    const message = typeof parsed.error === "string" ? parsed.error : parsed.error?.message ?? parsed.message;
    if (typeof message === "string") detail = message;
  } catch { /* not JSON: keep the text */ }
  detail = redactSecrets(detail.split(gateway.apiKey).join("[redacted]")).replace(/\s+/g, " ").trim().slice(0, 200);
  const head = status === null ? "Transcription failed" : `Transcription failed (HTTP ${status})`;
  return detail ? `${head}: ${detail}` : `${head}.`;
}

function timed(signal: AbortSignal | undefined, ms: number): AbortSignal {
  const timeout = AbortSignal.timeout(ms);
  return signal ? AbortSignal.any([signal, timeout]) : timeout;
}

async function call(gateway: CrewGateway, fetcher: typeof fetch, path: string, init: RequestInit, ms: number, signal?: AbortSignal): Promise<{ status: number; text: string }> {
  try {
    const response = await fetcher(`${gateway.baseUrl.replace(/\/+$/, "")}${path}`, {
      ...init, headers: { authorization: `Bearer ${gateway.apiKey}`, ...(init.headers as Record<string, string> | undefined) }, signal: timed(signal, ms),
    });
    return { status: response.status, text: await response.text() };
  } catch (error) {
    if (signal?.aborted) throw new Error("Transcription was cancelled.");
    const name = (error as Error).name;
    throw new Error(name === "TimeoutError" ? "Transcription failed: the gateway took too long to answer." : "Transcription failed: could not reach the gateway.");
  }
}

/** The transcription model this key can call, from the live listing. */
export async function pickTranscriptionModel(gateway: CrewGateway, fetcher: typeof fetch = fetch, signal?: AbortSignal): Promise<string> {
  const answer = await call(gateway, fetcher, "/models", { method: "GET" }, LISTING_TIMEOUT_MS, signal);
  if (answer.status !== 200) throw new Error(problemLine(gateway, answer.status, answer.text));
  let listing: unknown;
  try { listing = JSON.parse(answer.text); } catch { listing = null; }
  const model = chooseTranscriptionModel(listing);
  if (!model) throw new Error("No speech recognition model is available on your account.");
  return model;
}

const seconds = (value: unknown): number | null => typeof value === "number" && Number.isFinite(value) && value >= 0 ? value : null;
function speakerName(value: unknown): string | undefined {
  if (typeof value === "number" && Number.isInteger(value) && value >= 0) return `Speaker ${value + 1}`;
  if (typeof value === "string" && value.trim()) return /^\d+$/.test(value.trim()) ? `Speaker ${Number(value.trim()) + 1}` : value.trim().slice(0, 40);
  return undefined;
}

/**
 * Reads a verbose answer (Deepgram-style `utterances`, OpenAI-style `segments`) or a plain `{text}`
 * into lines. Consecutive pieces of one speaker merge into one turn.
 */
export function parseTranscription(body: unknown, offsetMs = 0): { lines: TranscriptLine[]; durationMs: number } {
  const object = (body ?? {}) as { utterances?: unknown; segments?: unknown; text?: unknown; duration?: unknown };
  const pieces = Array.isArray(object.utterances) ? object.utterances : Array.isArray(object.segments) ? object.segments : null;
  const lines: TranscriptLine[] = [];
  let end = (seconds(object.duration) ?? 0) * 1000;
  if (pieces) {
    for (const raw of pieces) {
      const piece = (raw ?? {}) as { start?: unknown; end?: unknown; text?: unknown; transcript?: unknown; speaker?: unknown };
      const text = (typeof piece.transcript === "string" ? piece.transcript : typeof piece.text === "string" ? piece.text : "").replace(/\s+/g, " ").trim();
      if (!text) continue;
      const atMs = offsetMs + Math.round((seconds(piece.start) ?? 0) * 1000);
      end = Math.max(end, (seconds(piece.end) ?? 0) * 1000);
      const speaker = speakerName(piece.speaker);
      const last = lines.at(-1);
      if (last && speaker !== undefined && last.speaker === speaker) last.text = `${last.text} ${text}`;
      else lines.push(speaker === undefined ? { atMs, text } : { atMs, speaker, text });
    }
  }
  if (!lines.length && typeof object.text === "string" && object.text.trim()) {
    for (const sentence of object.text.trim().split(/\n+/).map((line) => line.trim()).filter(Boolean)) lines.push({ atMs: offsetMs, text: sentence });
  }
  return { lines, durationMs: Math.round(end) };
}

async function transcribePiece(gateway: CrewGateway, fetcher: typeof fetch, model: string, piece: AudioPiece, signal?: AbortSignal): Promise<{ lines: TranscriptLine[]; durationMs: number }> {
  const send = (format: "verbose_json" | "json") => {
    const form = new FormData();
    form.append("file", new Blob([piece.bytes as Uint8Array<ArrayBuffer>], { type: piece.mimeType }), piece.name);
    form.append("model", model);
    form.append("response_format", format);
    if (format === "verbose_json") {
      form.append("timestamp_granularities[]", "segment");
      form.append("diarize", "true");
    }
    return call(gateway, fetcher, "/audio/transcriptions", { method: "POST", body: form }, TRANSCRIBE_TIMEOUT_MS, signal);
  };
  let answer = await send("verbose_json");
  // A model that only answers plain JSON refuses the verbose format: ask again for the text alone.
  if (answer.status === 400 || answer.status === 422) answer = await send("json");
  if (answer.status !== 200) throw new Error(problemLine(gateway, answer.status, answer.text));
  let body: unknown;
  try { body = JSON.parse(answer.text); } catch { body = { text: answer.text }; }
  return parseTranscription(body, piece.offsetMs);
}

/** Transcribes a recording (one or more pieces, in order) with one model. */
export async function transcribeAudio(gateway: CrewGateway | null, pieces: AudioPiece[], options: { fetch?: typeof fetch; signal?: AbortSignal } = {}): Promise<Transcription> {
  if (!gateway) throw new Error("Sign in to transcribe meetings.");
  if (!pieces.length) throw new Error("The recording is empty.");
  const fetcher = options.fetch ?? fetch;
  const model = await pickTranscriptionModel(gateway, fetcher, options.signal);
  const lines: TranscriptLine[] = [];
  let durationMs = 0;
  for (const piece of pieces) {
    const part = await transcribePiece(gateway, fetcher, model, piece, options.signal);
    lines.push(...part.lines);
    durationMs = Math.max(durationMs, piece.offsetMs + part.durationMs);
  }
  const speakers = [...new Set(lines.flatMap((line) => line.speaker ? [line.speaker] : []))];
  return { model, lines, speakers, durationMs };
}

/** `m:ss`, or `h:mm:ss` from an hour. */
export function clock(ms: number): string {
  const total = Math.max(0, Math.round(ms / 1000));
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = String(total % 60).padStart(2, "0");
  return h ? `${h}:${String(m).padStart(2, "0")}:${s}` : `${m}:${s}`;
}

/** One line per speaker turn with its time from the start: `[1:05] Speaker 2: text`. */
export function formatTranscript(lines: readonly TranscriptLine[]): string {
  return lines.map((line) => `[${clock(line.atMs)}] ${line.speaker ? `${line.speaker}: ` : ""}${line.text}`).join("\n");
}
