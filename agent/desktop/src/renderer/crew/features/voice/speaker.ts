import { useSyncExternalStore } from "react";
import { redactSecrets, speakable, utterances } from "../../../../crew-media.js";
import { blobUrl, problemText, voiceApi } from "./api.js";
import { mark } from "./probe.js";
import { t } from "../../locales/use-locale.js";

export type SpeakerState = "idle" | "preparing" | "speaking" | "paused";
/** `failed` names the reading the last problem belongs to. */
export interface SpeakerSnapshot { key: string | null; state: SpeakerState; problem: string | null; failed: string | null }

/** Utterances rendered ahead of the one playing, so the next starts without a gap. */
const PREFETCH = 3;

interface Reading {
  key: string;
  parts: string[];
  next: number;
  pending: Map<number, Promise<string>>;
  requests: string[];
  done: () => void;
  stopped: boolean;
  /** More parts may still come (a reply read while it streams). */
  open?: boolean;
  /** Playback reached the last part while more may come: the next part resumes it. */
  waiting?: boolean;
  /** Starts playback again once a part arrives. */
  resume?: () => void;
}

/** A reading that grows while the text streams: `add` the text so far, `end` when it is complete. */
export interface StreamingReading { add(markdown: string): void; end(markdown: string): void }
/** The text up to the last finished block (a paragraph, or a line of a list), and the rest still coming. */
export function finishedBlocks(markdown: string): string {
  const cut = markdown.lastIndexOf("\n\n");
  return cut < 0 ? "" : markdown.slice(0, cut);
}

/**
 * The one voice of the app: read aloud, voice notes, calls and clips share it, so starting one
 * sound stops the other. A reading is split into utterances (a short first one, so the first
 * sound comes quickly), rendered a few ahead through the gateway, and played in order.
 */
class Speaker {
  private snapshot: SpeakerSnapshot = { key: null, state: "idle", problem: null, failed: null };
  private listeners = new Set<() => void>();
  private audio: HTMLAudioElement | null = null;
  private reading: Reading | null = null;
  private counter = 0;

  subscribe = (listener: () => void) => { this.listeners.add(listener); return () => this.listeners.delete(listener); };
  get = () => this.snapshot;
  private set(next: Partial<SpeakerSnapshot>) {
    this.snapshot = { ...this.snapshot, ...next };
    for (const listener of this.listeners) listener();
  }
  /** The playing element, for tests and the call's level meter. */
  element(): HTMLAudioElement | null { return this.audio; }

  /**
   * Reads `markdown` aloud in a bot's voice at `rate`. Resolves when it finished or was stopped.
   * Another sound playing stops first.
   */
  speak(key: string, markdown: string, options: { botId?: string; voice?: string; rate: number; raw?: boolean }): Promise<void> {
    const said = options.raw ? markdown : speakable(markdown);
    const parts = utterances(redactSecrets(said));
    if (parts.length === 0) { this.stop(); return Promise.resolve(); }
    return this.read(key, parts, options, false);
  }

  /**
   * Reads a reply while it streams: each finished block is spoken as soon as it arrives, the rest
   * when the reply ends. Starting another sound stops it like any reading.
   */
  stream(key: string, options: { botId?: string; voice?: string; rate: number }): StreamingReading {
    let spoken = "";
    let reading: Reading | null = null;
    const push = (text: string, last: boolean) => {
      const fresh = text.slice(spoken.length);
      spoken = text;
      const parts = fresh.trim() ? utterances(redactSecrets(speakable(fresh))) : [];
      if (!reading) {
        if (!parts.length && last) return;
        if (!parts.length) return;
        void this.read(key, parts, options, !last);
        reading = this.reading;
        return;
      }
      if (reading.stopped) return;
      reading.parts.push(...parts);
      if (last) reading.open = false;
      if (reading.waiting && (parts.length || last)) { reading.waiting = false; reading.resume?.(); }
    };
    return {
      add: (markdown) => { const done = finishedBlocks(markdown); if (done.length > spoken.length) push(done, false); },
      end: (markdown) => push(markdown, true),
    };
  }

  private read(key: string, parts: string[], options: { botId?: string; voice?: string; rate: number }, open: boolean): Promise<void> {
    this.stop();
    pauseOtherMedia(null);
    return new Promise<void>((resolve) => {
      const reading: Reading = { key, parts, next: 0, pending: new Map(), requests: [], done: resolve, stopped: false, open };
      this.reading = reading;
      this.set({ key, state: "preparing", problem: null, failed: null });
      const render = (index: number) => {
        if (index >= parts.length || reading.pending.has(index)) return;
        const requestId = `speak-${++this.counter}`;
        reading.requests.push(requestId);
        const job = voiceApi.speak({ text: parts[index]!, ...(options.botId ? { botId: options.botId } : {}), ...(options.voice ? { voice: options.voice } : {}), requestId })
          .then(({ audio, mimeType }) => blobUrl(audio, mimeType));
        job.catch(() => {});
        reading.pending.set(index, job);
      };
      const play = async () => {
        if (reading.stopped || this.reading !== reading) return;
        if (reading.next >= parts.length) {
          if (reading.open) { reading.waiting = true; return; }
          this.finish(reading); return;
        }
        for (let index = reading.next; index < reading.next + PREFETCH; index += 1) render(index);
        let url: string;
        try { url = await reading.pending.get(reading.next)!; }
        catch (error) {
          if (!reading.stopped) { this.set({ problem: problemText(error), failed: key }); this.finish(reading); }
          return;
        }
        if (reading.stopped || this.reading !== reading) { URL.revokeObjectURL(url); return; }
        reading.pending.delete(reading.next);
        reading.next += 1;
        const audio = this.audio ??= Object.assign(document.body.appendChild(document.createElement("audio")), { hidden: true });
        audio.dataset.crewSpeaker = "";
        audio.src = url;
        audio.playbackRate = options.rate;
        audio.onended = () => { URL.revokeObjectURL(url); void play(); };
        audio.onerror = () => { URL.revokeObjectURL(url); if (!reading.stopped) { this.set({ problem: t("voice.speak.cannotPlay"), failed: key }); this.finish(reading); } };
        this.set({ state: "speaking" });
        if (reading.next === 1) mark("first-audio", key);
        try { await audio.play(); }
        catch (error) {
          // Interrupted by stop() is not an error.
          if (!reading.stopped && (error as Error).name !== "AbortError") { this.set({ problem: t("voice.speak.cannotPlay"), failed: key }); this.finish(reading); }
        }
      };
      reading.resume = () => void play();
      void play();
    });
  }

  private finish(reading: Reading) {
    if (this.reading !== reading) return;
    reading.stopped = true;
    for (const id of reading.requests) void voiceApi.cancel(id).catch(() => {});
    for (const job of reading.pending.values()) void job.then((url) => URL.revokeObjectURL(url), () => {});
    this.reading = null;
    this.set({ key: null, state: "idle" });
    reading.done();
  }
  pause() { if (this.reading && this.audio && this.snapshot.state === "speaking") { this.audio.pause(); this.set({ state: "paused" }); } }
  resume() { if (this.reading && this.audio && this.snapshot.state === "paused") { void this.audio.play(); this.set({ state: "speaking" }); } }
  stop() {
    this.audio?.pause();
    if (this.reading) this.finish(this.reading);
  }
  speaking(): boolean { return this.snapshot.state !== "idle"; }
  clearProblem() { this.set({ problem: null, failed: null }); }
}

export const speaker = new Speaker();
export function useSpeaker(): SpeakerSnapshot { return useSyncExternalStore(speaker.subscribe, speaker.get); }

/** Pauses every clip and note except `keep`; the speaker stops too when `keep` is another element. */
export function pauseOtherMedia(keep: HTMLMediaElement | null): void {
  for (const element of document.querySelectorAll<HTMLMediaElement>("audio, video")) {
    if (element !== keep && !element.paused && !("crewSpeaker" in element.dataset)) element.pause();
  }
}

// One sound at a time: a clip or note starting stops read aloud and every other clip.
if (typeof document !== "undefined") {
  document.addEventListener("play", (event) => {
    const target = event.target as HTMLMediaElement;
    if ("crewSpeaker" in target.dataset) return;
    speaker.stop();
    pauseOtherMedia(target);
  }, true);
}
