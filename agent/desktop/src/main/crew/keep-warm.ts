import type { RunEvent } from "../../shared.js";

/** An idle conversation's cache is refreshed this long after its last request (provider caches last about an hour). */
export const WARM_AFTER_MS = 50 * 60_000;
/** Only prompts at least this big are worth keeping warm. */
export const WARM_MIN_TOKENS = 20_000;
/** A conversation idle longer than this is let go. */
export const WARM_HORIZON_MS = 4 * 60 * 60_000;
const CHECK_MS = 5 * 60_000;
/** RJ-014 warm summary: a long chat idle this long (its cache still warm) is compacted ahead of its next message. */
export const SUMMARY_IDLE_MS = 3 * 60_000;
/** Past this the cache has gone cold, so the summary is no longer worth making now. */
export const SUMMARY_GIVE_UP_MS = 50 * 60_000;
/** How full the model's context must be before a warm summary; and the size used when the window is unknown. */
export const SUMMARY_FILL = 0.6;
export const SUMMARY_MIN_TOKENS = 120_000;
/** The warm-summary pass runs this often, so it catches the three-minute mark. */
export const SUMMARY_CHECK_MS = 60_000;

export interface KeepWarmHost {
  keepsWarm(conversationId: string): boolean;
  isWorking(conversationId: string): boolean;
  warm(conversationId: string): Promise<void>;
  /** The context window of the conversation's model, when the catalog knows it. */
  contextWindow?(conversationId: string): number | undefined;
  /** RJ-014: P1's compaction (the chat's Compact action), so the conversation's next message starts from a summary. */
  summarize?(conversationId: string): Promise<void>;
  now?(): number;
}

interface Entry { lastActivity: number; lastWarm: number; promptTokens: number; summarized?: boolean }

/**
 * Keeps the prompt cache of idle conversations with a big context warm: one hidden one-token request
 * fifty minutes after the last request, repeated until the conversation has been idle four hours.
 */
export class CrewKeepWarm {
  private readonly entries = new Map<string, Entry>();
  private timer: ReturnType<typeof setInterval> | null = null;
  private summaryTimer: ReturnType<typeof setInterval> | null = null;
  private readonly warming = new Set<string>();
  constructor(private readonly host: KeepWarmHost) {}
  private now(): number { return this.host.now?.() ?? Date.now(); }

  start(intervalMs = CHECK_MS): void {
    this.timer ??= setInterval(() => void this.check(), intervalMs);
    this.timer.unref?.();
    this.summaryTimer ??= setInterval(() => void this.summarize(), SUMMARY_CHECK_MS);
    this.summaryTimer.unref?.();
  }
  close(): void {
    if (this.timer) clearInterval(this.timer);
    if (this.summaryTimer) clearInterval(this.summaryTimer);
    this.timer = null; this.summaryTimer = null;
  }

  /** A real run's events: its model turns tell how big the prompt is. */
  events(conversationId: string, events: readonly RunEvent[]): void {
    for (const event of events) {
      if (event.type !== "turn") continue;
      const entry = this.entries.get(conversationId) ?? { lastActivity: 0, lastWarm: 0, promptTokens: 0 };
      entry.promptTokens = event.inputTokens;
      entry.lastActivity = this.now();
      entry.lastWarm = entry.lastActivity;
      entry.summarized = false;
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

  /** Tokens a conversation's prompt must reach before it is summarized while warm. */
  private summaryThreshold(conversationId: string): number {
    const window = this.host.contextWindow?.(conversationId);
    return Math.max(WARM_MIN_TOKENS, window ? Math.floor(window * SUMMARY_FILL) : SUMMARY_MIN_TOKENS);
  }

  /**
   * RJ-014: a long chat idle three minutes (under fifty, so its cache is warm) is compacted once
   * through the chat's own compaction, so its next message does not overflow mid-turn. Follows the
   * same keep-warm choice; a summarized conversation is no longer kept warm (its next turn starts
   * from the summary).
   */
  async summarize(): Promise<void> {
    const summarize = this.host.summarize;
    if (!summarize) return;
    const now = this.now();
    for (const [conversationId, entry] of this.entries) {
      const idle = now - entry.lastActivity;
      if (entry.summarized || idle < SUMMARY_IDLE_MS || idle > SUMMARY_GIVE_UP_MS || this.warming.has(conversationId)) continue;
      if (entry.promptTokens < this.summaryThreshold(conversationId)) continue;
      if (!this.host.keepsWarm(conversationId) || this.host.isWorking(conversationId)) continue;
      entry.summarized = true;
      this.warming.add(conversationId);
      try {
        await summarize.call(this.host, conversationId);
        this.entries.delete(conversationId);
      } catch { /* Left for the next message; tried again only after new activity. */ } finally { this.warming.delete(conversationId); }
    }
  }
}
