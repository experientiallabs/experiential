import type { RunEvent } from "../../shared.js";

/** A turn with a tool running may stay silent this long: a build or a test suite can take a while. */
export const TOOL_SILENT_MINUTES = 120;
/** How often the watchdog looks. */
export const WATCH_INTERVAL_MS = 60_000;

export interface WatchdogHost {
  /** Minutes without progress before a turn stops: a conversation's own limit, else its channel's, else the silent turn limit. */
  limitMinutes(conversationId: string): number;
  /** The conversation waits for the user (a tool approval): its clock does not run. */
  waitingForUser(conversationId: string): boolean;
  /** Stops a turn that made no progress for `minutes`. */
  stop(conversationId: string, minutes: number): Promise<void>;
  /** Tells the user a turn was stopped. */
  stopped(conversationId: string, minutes: number): void;
  now?(): number;
}

interface Watch { lastProgress: number; tools: Set<string>; stopping: boolean }

/**
 * Stops turns that make no progress. Progress is any content the run writes (text, reasoning,
 * tool activity, a finished model turn); the clock pauses while the user is asked for something;
 * a running tool may be silent for up to two hours.
 */
export class CrewWatchdog {
  private readonly watches = new Map<string, Watch>();
  private timer: ReturnType<typeof setInterval> | null = null;
  constructor(private readonly host: WatchdogHost) {}
  private now(): number { return this.host.now?.() ?? Date.now(); }

  start(intervalMs = WATCH_INTERVAL_MS): void {
    this.timer ??= setInterval(() => void this.check(), intervalMs);
    this.timer.unref?.();
  }
  close(): void { if (this.timer) clearInterval(this.timer); this.timer = null; }

  started(conversationId: string): void {
    this.watches.set(conversationId, { lastProgress: this.now(), tools: new Set(), stopping: false });
  }
  events(conversationId: string, events: readonly RunEvent[]): void {
    const watch = this.watches.get(conversationId);
    if (!watch) return;
    for (const event of events) {
      if (event.type === "tool_start") watch.tools.add(event.id);
      else if (event.type === "tool_end") watch.tools.delete(event.id);
      if (event.type !== "run_start") watch.lastProgress = this.now();
    }
  }
  ended(conversationId: string): void { this.watches.delete(conversationId); }

  /** Stops every watched turn past its limit; resolves when the stops were asked for. */
  async check(): Promise<void> {
    const now = this.now();
    await Promise.all([...this.watches].map(async ([conversationId, watch]) => {
      if (watch.stopping) return;
      if (this.host.waitingForUser(conversationId)) { watch.lastProgress = now; return; }
      const limit = this.host.limitMinutes(conversationId);
      const allowed = watch.tools.size ? Math.max(limit, TOOL_SILENT_MINUTES) : limit;
      if (now - watch.lastProgress < allowed * 60_000) return;
      watch.stopping = true;
      await this.host.stop(conversationId, allowed).catch(() => { watch.stopping = false; });
      if (watch.stopping) this.host.stopped(conversationId, allowed);
    }));
  }
}
