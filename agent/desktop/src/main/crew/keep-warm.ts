import type { RunEvent } from "../../shared.js";

/** An idle conversation's cache is refreshed this long after its last request (provider caches last about an hour). */
export const WARM_AFTER_MS = 50 * 60_000;
/** Only prompts at least this big are worth keeping warm. */
export const WARM_MIN_TOKENS = 20_000;
/** A conversation idle longer than this is let go. */
export const WARM_HORIZON_MS = 4 * 60 * 60_000;
const CHECK_MS = 5 * 60_000;

export interface KeepWarmHost {
  keepsWarm(conversationId: string): boolean;
  isWorking(conversationId: string): boolean;
  warm(conversationId: string): Promise<void>;
  now?(): number;
}

interface Entry { lastActivity: number; lastWarm: number; promptTokens: number }

/**
 * Keeps the prompt cache of idle conversations with a big context warm: one hidden one-token request
 * fifty minutes after the last request, repeated until the conversation has been idle four hours.
 */
export class CrewKeepWarm {
  private readonly entries = new Map<string, Entry>();
  private timer: ReturnType<typeof setInterval> | null = null;
  private readonly warming = new Set<string>();
  constructor(private readonly host: KeepWarmHost) {}
  private now(): number { return this.host.now?.() ?? Date.now(); }

  start(intervalMs = CHECK_MS): void {
    this.timer ??= setInterval(() => void this.check(), intervalMs);
    this.timer.unref?.();
  }
  close(): void { if (this.timer) clearInterval(this.timer); this.timer = null; }

  /** A real run's events: its model turns tell how big the prompt is. */
  events(conversationId: string, events: readonly RunEvent[]): void {
    for (const event of events) {
      if (event.type !== "turn") continue;
      const entry = this.entries.get(conversationId) ?? { lastActivity: 0, lastWarm: 0, promptTokens: 0 };
      entry.promptTokens = event.inputTokens;
      entry.lastActivity = this.now();
      entry.lastWarm = entry.lastActivity;
      this.entries.set(conversationId, entry);
    }
  }
  forget(conversationId: string): void { this.entries.delete(conversationId); }

  async check(): Promise<void> {
    const now = this.now();
    for (const [conversationId, entry] of this.entries) {
      if (now - entry.lastActivity > WARM_HORIZON_MS) { this.entries.delete(conversationId); continue; }
      if (entry.promptTokens < WARM_MIN_TOKENS || now - entry.lastWarm < WARM_AFTER_MS || this.warming.has(conversationId)) continue;
      if (!this.host.keepsWarm(conversationId) || this.host.isWorking(conversationId)) continue;
      this.warming.add(conversationId);
      entry.lastWarm = now;
      try { await this.host.warm(conversationId); } catch { /* The next check tries again. */ } finally { this.warming.delete(conversationId); }
    }
  }
}
