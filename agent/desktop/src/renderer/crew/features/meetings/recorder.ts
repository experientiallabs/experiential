import type { EndReason } from "../../../../main/crew-features/meetings-store.js";
import { meetingsApi, meetingsPage, message } from "./state.js";
import { t } from "../../locales/use-locale.js";
import { openMicrophone } from "../voice/microphone.js";

/**
 * Records this Mac's microphone for a meeting. The audio is cut into standalone pieces at natural
 * pauses (each piece is a complete file the gateway can transcribe on its own), and the recording
 * stops by itself after a long silence or at the length limit. When it stops, the pieces go to the
 * host, which transcribes them and saves the note.
 */

export const PIECE_MIN_MS = 4 * 60_000;
export const PIECE_MAX_MS = 10 * 60_000;
export const PAUSE_MS = 700;
export const SILENCE_STOP_MS = 15 * 60_000;
export const MAX_RECORDING_MS = 4 * 60 * 60_000;
/** Below this level (RMS of the waveform, 0..1) the room counts as quiet. */
export const QUIET_LEVEL = 0.012;
const TICK_MS = 250;
const MIC_WAIT_MS = 10_000;

export type RecorderPhase = "idle" | "starting" | "recording" | "saving";
export type StopReason = Exclude<EndReason, "imported">;

export interface RecorderSnapshot {
  phase: RecorderPhase;
  startedAt: number | null;
  elapsedMs: number;
  /** 0..1, for the level meter. */
  level: number;
  /** One line when the last recording could not start or be saved. */
  problem: string | null;
  /** A recording whose transcription failed can be sent again. */
  canRetry: boolean;
  /** How the last recording ended. */
  ended: { reason: StopReason; noteId: string } | null;
  /** The chat the recording was started from (its card shows there), or null from Meeting notes. */
  origin: string | null;
}

/** What the recorder does after a tick. Pure, so the cutting rules are testable. */
export function nextStep(at: { pieceMs: number; quietMs: number; totalMs: number }): "continue" | "cut" | StopReason {
  if (at.totalMs >= MAX_RECORDING_MS) return "max-length";
  if (at.quietMs >= SILENCE_STOP_MS) return "silence";
  if (at.pieceMs >= PIECE_MAX_MS || (at.pieceMs >= PIECE_MIN_MS && at.quietMs >= PAUSE_MS)) return "cut";
  return "continue";
}

/** The locale key of what each way of ending says. */
export const END_TEXT: Record<StopReason, string> = {
  stopped: "voice.meetings.ended.stopped",
  silence: "voice.meetings.ended.silence",
  "max-length": "voice.meetings.ended.maxLength",
};

const MIME_TYPES = ["audio/webm;codecs=opus", "audio/ogg;codecs=opus", "audio/mp4"];
const IDLE: RecorderSnapshot = { phase: "idle", startedAt: null, elapsedMs: 0, level: 0, problem: null, canRetry: false, ended: null, origin: null };

interface Piece { bytes: Uint8Array; offsetMs: number; mimeType: string }

class MeetingRecorder {
  private snap: RecorderSnapshot = IDLE;
  private readonly listeners = new Set<() => void>();
  private stream: MediaStream | null = null;
  private audio: AudioContext | null = null;
  private analyser: AnalyserNode | null = null;
  private media: MediaRecorder | null = null;
  private timer: ReturnType<typeof setInterval> | null = null;
  private pieces: Promise<Piece>[] = [];
  private pieceStart = 0;
  private quietMs = 0;
  private mimeType = "";
  private failed: { pieces: Piece[]; reason: StopReason; startedAt: number } | null = null;

  get = () => this.snap;
  subscribe = (listener: () => void) => { this.listeners.add(listener); return () => { this.listeners.delete(listener); }; };
  private set(next: Partial<RecorderSnapshot>) {
    this.snap = { ...this.snap, ...next };
    this.listeners.forEach((listener) => listener());
  }

  dismiss() { this.set({ problem: null, ended: null, canRetry: false, origin: null }); this.failed = null; }

  /** Starts recording; `origin` is the chat it was started from, where its card shows its states. */
  async start(origin: string | null = null): Promise<void> {
    if (this.snap.phase !== "idle") return;
    this.failed = null;
    this.set({ ...IDLE, phase: "starting", origin });
    try {
      const asking = openMicrophone({ echoCancellation: true, noiseSuppression: true });
      // A permission request that never settles counts as denied; a late grant is released at once.
      let settled = false;
      let timer: ReturnType<typeof setTimeout> | undefined;
      const timeout = new Promise<never>((_, reject) => { timer = setTimeout(() => {
        if (settled) return;
        reject(new Error("timeout"));
        void asking.then((late) => late.getTracks().forEach((track) => track.stop()), () => {});
      }, MIC_WAIT_MS); });
      try { this.stream = await Promise.race([asking, timeout]); } finally { settled = true; clearTimeout(timer); }
    } catch {
      this.set({ ...IDLE, problem: t("voice.meetings.micDenied"), origin });
      return;
    }
    this.mimeType = MIME_TYPES.find((type) => MediaRecorder.isTypeSupported(type)) ?? "";
    try {
      this.audio = new AudioContext();
      this.analyser = this.audio.createAnalyser();
      this.analyser.fftSize = 1024;
      this.audio.createMediaStreamSource(this.stream).connect(this.analyser);
    } catch {
      this.analyser = null; // No level meter or pause detection; pieces are cut at the maximum length.
    }
    const startedAt = Date.now();
    this.pieces = [];
    this.quietMs = 0;
    this.beginPiece(startedAt);
    this.set({ phase: "recording", startedAt, elapsedMs: 0 });
    void meetingsApi.setRecording(startedAt).catch(() => {});
    this.timer = setInterval(() => this.tick(), TICK_MS);
  }

  private beginPiece(now: number) {
    const media = new MediaRecorder(this.stream!, this.mimeType ? { mimeType: this.mimeType } : undefined);
    const chunks: Blob[] = [];
    const offsetMs = now - (this.snap.startedAt ?? now);
    media.addEventListener("dataavailable", (event) => { if (event.data.size) chunks.push(event.data); });
    this.pieces.push(new Promise<Piece>((resolve) => {
      media.addEventListener("stop", () => {
        const blob = new Blob(chunks, { type: media.mimeType || this.mimeType || "audio/webm" });
        void blob.arrayBuffer().then((buffer) => resolve({ bytes: new Uint8Array(buffer), offsetMs, mimeType: blob.type }));
      }, { once: true });
    }));
    media.start();
    this.media = media;
    this.pieceStart = now;
  }

  private level(): number {
    if (!this.analyser) return 0;
    const samples = new Float32Array(this.analyser.fftSize);
    this.analyser.getFloatTimeDomainData(samples);
    let sum = 0;
    for (const sample of samples) sum += sample * sample;
    return Math.sqrt(sum / samples.length);
  }

  private tick() {
    const now = Date.now();
    const level = this.level();
    this.quietMs = this.analyser && level < QUIET_LEVEL ? this.quietMs + TICK_MS : 0;
    const startedAt = this.snap.startedAt ?? now;
    const step = nextStep({ pieceMs: now - this.pieceStart, quietMs: this.analyser ? this.quietMs : 0, totalMs: now - startedAt });
    this.set({ elapsedMs: now - startedAt, level: Math.min(1, level * 8) });
    if (step === "cut") {
      this.media?.stop();
      this.beginPiece(now);
    } else if (step !== "continue") {
      void this.stop(step);
    }
  }

  async stop(reason: StopReason = "stopped"): Promise<void> {
    if (this.snap.phase !== "recording") return;
    if (this.timer) clearInterval(this.timer);
    this.timer = null;
    this.media?.stop();
    this.stream?.getTracks().forEach((track) => track.stop());
    void this.audio?.close().catch(() => {});
    this.stream = null; this.audio = null; this.analyser = null; this.media = null;
    const startedAt = this.snap.startedAt ?? Date.now();
    this.set({ phase: "saving", level: 0 });
    void meetingsApi.setRecording(null).catch(() => {});
    const pieces = (await Promise.all(this.pieces)).filter((piece) => piece.bytes.byteLength > 0);
    this.pieces = [];
    await this.save(pieces, reason, startedAt);
  }

  /** Sends a recording whose transcription failed again. */
  async retry(): Promise<void> {
    const failed = this.failed;
    if (!failed || this.snap.phase !== "idle") return;
    this.set({ phase: "saving", problem: null, canRetry: false });
    await this.save(failed.pieces, failed.reason, failed.startedAt);
  }

  private async save(pieces: Piece[], reason: StopReason, startedAt: number) {
    const origin = this.snap.origin;
    if (!pieces.length) {
      this.set({ ...IDLE, problem: t("voice.meetings.nothingRecorded"), origin });
      return;
    }
    try {
      const noteId = await meetingsApi.importRecording({ pieces, endReason: reason, startedAt });
      this.failed = null;
      this.set({ ...IDLE, ended: { reason, noteId }, origin });
      // From a chat, the chat's card offers the note; from Meeting notes, the note opens.
      if (!origin) meetingsPage.open(noteId);
    } catch (error) {
      this.failed = { pieces, reason, startedAt };
      this.set({ ...IDLE, problem: message(error), canRetry: true, origin });
    }
  }
}

/** The window's one recorder. */
export const recorder = new MeetingRecorder();
