/**
 * The run's append-only event log (events.jsonl).
 *
 * Every event is appended to the file synchronously before any listener (the HTTP push) sees it,
 * so the file is always the complete record. Seqs continue from the highest seq already in the
 * file, so a restarted runner or a later run of the same id never reuses one. Assistant text and
 * thinking deltas are coalesced and flushed at most every 100 ms. A flush holds back a short tail that
 * could be the start of a credential (per stream, text and thinking apart) until the next delta or the
 * end of the stream, so a credential split across two flushes is still redacted as a whole.
 */

import { appendFileSync, existsSync, readFileSync } from "node:fs";
import { parseRunEvent, type RunEvent, type RunEventBody } from "./protocol.js";
import { scrubSecrets, streamSafeLength } from "./secret-scrub.js";

/** A copy of a JSON value with every string, object keys included, scrubbed of credential-shaped text. */
function scrubbedValues(value: unknown): unknown {
  if (typeof value === "string") return scrubSecrets(value).text;
  if (Array.isArray(value)) return value.map(scrubbedValues);
  if (value && typeof value === "object") return Object.fromEntries(Object.entries(value).map(([key, entry]) => [scrubSecrets(key).text, scrubbedValues(entry)]));
  return value;
}

export const TEXT_FLUSH_MS = 100;

/** Every parseable event already in a log file, in file order. */
export function readEventLog(path: string): RunEvent[] {
  if (!existsSync(path)) return [];
  return readFileSync(path, "utf8")
    .split("\n")
    .map(parseRunEvent)
    .filter((event): event is RunEvent => event !== null);
}

/**
 * The events of the latest run in a log: everything from the last run_start on, and whether that
 * run reached run_end.
 */
export function currentRun(events: RunEvent[]): { events: RunEvent[]; started: boolean; ended: boolean } {
  let start = -1;
  for (let index = events.length - 1; index >= 0; index -= 1) {
    if (events[index]!.type === "run_start") {
      start = index;
      break;
    }
  }
  if (start < 0) return { events: [], started: false, ended: false };
  const run = events.slice(start);
  return { events: run, started: true, ended: run.some((event) => event.type === "run_end") };
}

export class EventLog {
  private seqValue: number;
  private pendingText: { type: "text" | "thinking"; delta: string } | null = null;
  private flushTimer: ReturnType<typeof setTimeout> | null = null;
  /** Streamed text held back from the last flush of each stream, not yet written. */
  private readonly held: Record<"text" | "thinking", string> = { text: "", thinking: "" };
  private readonly listeners: ((event: RunEvent) => void)[] = [];

  constructor(
    private readonly path: string,
    private readonly now: () => number = Date.now,
    existing: RunEvent[] = readEventLog(path)
  ) {
    this.seqValue = existing.reduce((max, event) => Math.max(max, event.seq), 0);
  }

  /** The last seq written. */
  get seq(): number {
    return this.seqValue;
  }

  /** Observe events after they are in the file. */
  onWritten(listener: (event: RunEvent) => void): void {
    this.listeners.push(listener);
  }

  /** Emit one event; text and thinking deltas are coalesced, everything else is written now. */
  emit(body: RunEventBody): void {
    if (body.type === "text" || body.type === "thinking") {
      if (this.pendingText !== null && this.pendingText.type !== body.type) this.flushPending(false);
      this.pendingText = this.pendingText === null ? { type: body.type, delta: body.delta } : { type: body.type, delta: this.pendingText.delta + body.delta };
      if (this.flushTimer === null) this.flushTimer = setTimeout(() => this.flushPending(false), TEXT_FLUSH_MS);
      return;
    }
    this.flushText();
    this.write(body);
  }

  /** Write all coalesced and held text now: the streams have ended (another event follows, or the run is over). */
  flushText(): void {
    const ending = this.pendingText?.type;
    for (const type of ["text", "thinking"] as const) if (type !== ending) this.flushStream(type, "", true);
    this.flushPending(true);
  }

  /** Write the coalesced delta; unless the stream ended, hold back a tail that could start a credential. */
  private flushPending(final: boolean): void {
    if (this.flushTimer !== null) {
      clearTimeout(this.flushTimer);
      this.flushTimer = null;
    }
    const pending = this.pendingText;
    this.pendingText = null;
    if (pending !== null) this.flushStream(pending.type, pending.delta, final);
  }

  private flushStream(type: "text" | "thinking", delta: string, final: boolean): void {
    const text = this.held[type] + delta;
    const cut = final ? text.length : streamSafeLength(text);
    this.held[type] = text.slice(cut);
    if (cut > 0) this.write({ type, delta: text.slice(0, cut) });
  }

  private write(body: RunEventBody): void {
    this.seqValue += 1;
    // Credential-shaped text never lands in the log on disk or reaches the screen. Each string is
    // scrubbed before encoding, so a token at the start of a line is caught and the line stays valid JSON.
    const event = scrubbedValues({ seq: this.seqValue, ts: this.now(), ...body }) as RunEvent;
    const line = JSON.stringify(event);
    appendFileSync(this.path, `${line}\n`);
    for (const listener of this.listeners) {
      try {
        listener(event);
      } catch {
        // A listener (the push) must never break the log.
      }
    }
  }
}
