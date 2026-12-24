/**
 * A cloud agent run's event stream (`GET .../runs/{runId}/events`, Server-Sent Events). Every frame
 * carries `id: <seq>`; the edge closes a connection about every 100 s while the turn works, and the
 * stream closes after `run_end`. This reconnects with `?after=<last seq>` (and `Last-Event-ID`)
 * until `run_end`, so nothing is lost or repeated; `: ping` comments are ignored.
 */

import { CloudAgentsError, parseRunEvent, type CloudRunEvent } from "./cloud-agents-types.js";

export interface SseMessage { id: string | null; event: string | null; data: string }

/**
 * Splits an SSE byte stream's text into messages. Feed it chunks; it returns the complete messages
 * and keeps a partial one for the next chunk. `retry` lines update `retryMs`.
 */
export function parseSse(): { push(chunk: string): SseMessage[]; retryMs: number | null } {
  let buffer = "";
  let id: string | null = null;
  let event: string | null = null;
  let data: string[] = [];
  // A chunk that ended on CR: a LF opening the next chunk is the same line break (CRLF split across chunks).
  let pendingCr = false;
  const state = {
    retryMs: null as number | null,
    push(chunk: string): SseMessage[] {
      buffer += pendingCr && chunk.startsWith("\n") ? chunk.slice(1) : chunk;
      if (chunk !== "") pendingCr = false;
      const out: SseMessage[] = [];
      let newline: number;
      while ((newline = buffer.search(/\r\n|\r|\n/)) !== -1) {
        const line = buffer.slice(0, newline);
        const crlf = buffer.startsWith("\r\n", newline);
        if (!crlf && buffer[newline] === "\r" && newline === buffer.length - 1) pendingCr = true;
        buffer = buffer.slice(newline + (crlf ? 2 : 1));
        if (line === "") {
          if (data.length > 0) out.push({ id, event, data: data.join("\n") });
          data = []; event = null;
          continue;
        }
        if (line.startsWith(":")) continue;
        const colon = line.indexOf(":");
        const field = colon === -1 ? line : line.slice(0, colon);
        const value = colon === -1 ? "" : line.slice(colon + 1).replace(/^ /, "");
        if (field === "data") data.push(value);
        else if (field === "id") id = value;
        else if (field === "event") event = value;
        else if (field === "retry" && /^\d+$/.test(value)) state.retryMs = Number(value);
      }
      return out;
    },
  };
  return state;
}

export interface StreamRunOptions {
  url: string;
  headers: Record<string, string>;
  fetch?: typeof globalThis.fetch;
  /** Resume after this seq (0 or absent: from the start). */
  after?: number;
  signal?: AbortSignal;
  /** Called with each new event in seq order; an event at or below the last seq seen is dropped. */
  onEvent(event: CloudRunEvent): void;
  /** Called when the connection closed early and the stream is reconnecting (the edge's ~100 s bound). */
  onReconnect?(after: number, attempt: number): void;
  /** Refusal parser for a non-2xx answer. */
  refusal?(status: number, raw: string): CloudAgentsError;
  /** Waits between reconnects after a failure (doubles to `maxBackoffMs`). Tests shorten them. */
  backoffMs?: number;
  maxBackoffMs?: number;
  /** Gives up after this many consecutive failed connections (a clean early close never counts). */
  maxFailures?: number;
}

const sleep = (ms: number, signal?: AbortSignal) => new Promise<void>((resolve, reject) => {
  if (signal?.aborted) { reject(new CloudAgentsError("The stream was cancelled.", 0, "cancelled")); return; }
  const timer = setTimeout(() => { signal?.removeEventListener("abort", onAbort); resolve(); }, ms);
  const onAbort = () => { clearTimeout(timer); reject(new CloudAgentsError("The stream was cancelled.", 0, "cancelled")); };
  signal?.addEventListener("abort", onAbort, { once: true });
});

/** Streams until `run_end`. Resolves after it; rejects on a refusal (404 run_not_found...), too many failures, or abort. */
export async function streamRunEvents(options: StreamRunOptions): Promise<void> {
  const fetchImpl = options.fetch ?? globalThis.fetch;
  let last = options.after ?? 0;
  let failures = 0;
  let reconnects = 0;
  let backoff = options.backoffMs ?? 1000;
  const maxBackoff = options.maxBackoffMs ?? 15_000;
  const maxFailures = options.maxFailures ?? 8;
  for (;;) {
    if (options.signal?.aborted) throw new CloudAgentsError("The stream was cancelled.", 0, "cancelled");
    const url = new URL(options.url);
    if (last > 0) url.searchParams.set("after", String(last));
    let ended = false;
    let progressed = false;
    let retryMs: number | null = null;
    try {
      const response = await fetchImpl(url, {
        signal: options.signal,
        headers: { ...options.headers, accept: "text/event-stream", ...last > 0 ? { "last-event-id": String(last) } : {} },
      });
      if (!response.ok) {
        const raw = await response.text();
        const error = options.refusal?.(response.status, raw) ?? new CloudAgentsError(`The event stream answered ${response.status}.`, response.status);
        // 5xx and 429 are worth another try; any other refusal is final.
        if (response.status < 500 && response.status !== 429) throw error;
        throw Object.assign(error, { retryable: true });
      }
      if (!response.body) throw Object.assign(new CloudAgentsError("The event stream had no body.", response.status), { retryable: true });
      const parser = parseSse();
      const decoder = new TextDecoder();
      const reader = response.body.getReader();
      try {
        for (;;) {
          const { done, value } = await reader.read();
          if (done) break;
          for (const message of parser.push(decoder.decode(value, { stream: true }))) {
            let json: unknown;
            try { json = JSON.parse(message.data); } catch { continue; }
            const event = parseRunEvent(json);
            if (event === null || event.seq <= last) continue;
            last = event.seq;
            progressed = true;
            options.onEvent(event);
            if (event.type === "run_end") ended = true;
          }
          if (ended) break;
        }
      } finally {
        retryMs = parser.retryMs;
        await reader.cancel().catch(() => {});
      }
    } catch (error) {
      if (options.signal?.aborted) throw new CloudAgentsError("The stream was cancelled.", 0, "cancelled");
      const retryable = !(error instanceof CloudAgentsError) || (error as CloudAgentsError & { retryable?: boolean }).retryable === true;
      if (!retryable) throw error;
      failures += progressed ? 0 : 1;
      if (failures >= maxFailures) throw error instanceof CloudAgentsError ? error : new CloudAgentsError(`The event stream kept failing: ${(error as Error).message}`, 0, "offline");
      reconnects += 1;
      options.onReconnect?.(last, reconnects);
      await sleep(backoff, options.signal);
      backoff = Math.min(backoff * 2, maxBackoff);
      continue;
    }
    if (ended) return;
    // Closed without run_end: the edge's bound, or the platform settled the turn. Reconnect at once
    // (the server's `retry` when it is short), from the last seq.
    failures = progressed ? 0 : failures + 1;
    if (failures >= maxFailures) throw new CloudAgentsError("The event stream closed again and again without the turn's end.", 0, "stream_closed");
    if (progressed) backoff = options.backoffMs ?? 1000;
    reconnects += 1;
    options.onReconnect?.(last, reconnects);
    await sleep(progressed ? Math.min(retryMs ?? 0, 1000) : backoff, options.signal);
    if (!progressed) backoff = Math.min(backoff * 2, maxBackoff);
  }
}
