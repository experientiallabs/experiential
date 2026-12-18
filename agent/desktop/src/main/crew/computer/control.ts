import { randomUUID } from "node:crypto";

/** One computer action as the activity log and the panels name it. */
export interface ComputerActionMeta {
  conversationId: string;
  botId: string;
  botName: string;
  /** A plain label: "Click", "Type", "Screenshot". */
  action: string;
  /** What it touches, as the bot named it: "Send button in Mail". */
  target?: string;
}
export type ActivityOutcome = "done" | "failed" | "stopped" | "paused";
export interface ActivityEntry extends ComputerActionMeta { id: string; at: number; outcome: ActivityOutcome; detail?: string }

export const HAND_OFF_KINDS = ["sign_in", "check", "payment", "approval", "other"] as const;
export type HandOffKind = typeof HAND_OFF_KINDS[number];
/** A bot asked the user to do something on the screen themselves (sign in, enter a code). */
export interface HandOffRequest { id: string; conversationId: string; botId: string; botName: string; reason: string; kind?: HandOffKind; at: number }

export interface ComputerControlState {
  /** The user has the screen; bots' computer actions wait until they hand it back. */
  taken: boolean;
  takenAt: number | null;
  /** The action running now, if any. One bot uses the screen at a time. */
  busy: (ComputerActionMeta & { since: number }) | null;
  /** Actions waiting for the screen (for the hold or for another bot's action). */
  waiting: (ComputerActionMeta & { since: number })[];
  handOffs: HandOffRequest[];
}

export const STOPPED = "Computer use stopped.";
const ACTIVITY_LIMIT = 300;

interface Live { meta: ComputerActionMeta; since: number; controller: AbortController }

/**
 * Who may use the screen, and when. A single screen means a single lease: bots' actions run one at
 * a time across every chat, the user can take the screen (bots wait, then must look again before
 * acting), and the stop switch aborts everything at once.
 */
export class ComputerControl {
  private taken = false;
  private takenAt: number | null = null;
  private busy: Live | null = null;
  private readonly live = new Set<Live>();
  private readonly wakers = new Set<() => void>();
  private readonly handOffs = new Map<string, HandOffRequest & { finish(done: boolean | Error): void }>();
  private activity: ActivityEntry[] = [];

  constructor(private readonly changed: (state: ComputerControlState) => void = () => {}, private readonly logged: (entries: ActivityEntry[]) => void = () => {}) {}

  state(): ComputerControlState {
    const view = (entry: Live) => ({ ...entry.meta, since: entry.since });
    return {
      taken: this.taken, takenAt: this.takenAt, busy: this.busy ? view(this.busy) : null,
      waiting: [...this.live].filter((entry) => entry !== this.busy).map(view),
      handOffs: [...this.handOffs.values()].map(({ finish: _finish, ...request }) => request),
    };
  }
  private emit(): void { this.changed(this.state()); }
  private wake(): void { for (const waker of [...this.wakers]) waker(); }
  private nextChange(signal: AbortSignal): Promise<void> {
    return new Promise((resolve, reject) => {
      if (signal.aborted) { reject(signal.reason); return; }
      const done = () => { this.wakers.delete(done); signal.removeEventListener("abort", stop); resolve(); };
      const stop = () => { this.wakers.delete(done); reject(signal.reason); };
      this.wakers.add(done);
      signal.addEventListener("abort", stop, { once: true });
    });
  }

  /** Restores a saved log (newest last). */
  restoreActivity(entries: ActivityEntry[]): void { this.activity = entries.slice(-ACTIVITY_LIMIT); }
  recentActivity(limit = 100): ActivityEntry[] { return this.activity.slice(-limit).reverse(); }
  clearActivity(): void { this.activity = []; this.logged(this.activity); }
  record(meta: ComputerActionMeta, outcome: ActivityOutcome, detail?: string): void {
    this.activity.push({ ...meta, id: randomUUID(), at: Date.now(), outcome, ...(detail ? { detail: detail.slice(0, 200) } : {}) });
    if (this.activity.length > ACTIVITY_LIMIT) this.activity.splice(0, this.activity.length - ACTIVITY_LIMIT);
    this.logged(this.activity);
  }

  /** The user takes the screen. A running action finishes; every later one waits. */
  take(): void {
    if (this.taken) return;
    this.taken = true;
    this.takenAt = Date.now();
    this.emit();
  }
  /** The user hands the screen back; waiting actions resume (and are told to look again first). */
  handBack(): void {
    if (!this.taken) return;
    this.taken = false;
    this.takenAt = null;
    for (const request of [...this.handOffs.values()]) request.finish(true);
    this.wake();
    this.emit();
  }
  get isTaken(): boolean { return this.taken; }
  /** Resolves once the user does not hold the screen (at once when they do not). */
  async untilHandedBack(signal: AbortSignal): Promise<void> {
    while (this.taken) await this.nextChange(signal);
  }

  /**
   * Runs one action under the screen lease. Resolves `{ paused: true }` without running it when the
   * user held the screen while it waited and `rerunAfterHold` is off: what the bot saw is stale.
   */
  async run<T>(meta: ComputerActionMeta, signal: AbortSignal, action: (signal: AbortSignal) => Promise<T>, rerunAfterHold = false): Promise<{ ok: T } | { paused: true }> {
    const controller = new AbortController();
    const active = AbortSignal.any([signal, controller.signal]);
    const entry: Live = { meta, since: Date.now(), controller };
    this.live.add(entry);
    this.emit();
    try {
      let held = false;
      for (;;) {
        if (this.taken) { held = true; await this.nextChange(active); continue; }
        if (this.busy) { await this.nextChange(active); continue; }
        break;
      }
      if (held && !rerunAfterHold) { this.record(meta, "paused"); return { paused: true }; }
      this.busy = entry;
      this.emit();
      try {
        const value = await action(active);
        this.record(meta, "done");
        return { ok: value };
      } finally {
        this.busy = null;
        this.wake();
      }
    } catch (error) {
      const stopped = controller.signal.aborted || signal.aborted;
      this.record(meta, stopped ? "stopped" : "failed", stopped ? undefined : (error as Error).message);
      if (stopped) throw new Error(STOPPED);
      throw error;
    } finally {
      this.live.delete(entry);
      this.emit();
    }
  }

  /** A bot asks the user to take the screen for something only a person should do. Resolves when they hand it back or decline. */
  handOff(meta: Omit<HandOffRequest, "id" | "at">, signal: AbortSignal): Promise<boolean> {
    return new Promise((resolve, reject) => {
      const id = randomUUID();
      const finish = (done: boolean | Error) => {
        if (!this.handOffs.delete(id)) return;
        signal.removeEventListener("abort", abort);
        this.emit();
        if (done instanceof Error) reject(done); else resolve(done);
      };
      const abort = () => finish(new Error(STOPPED));
      if (signal.aborted) { reject(new Error(STOPPED)); return; }
      this.handOffs.set(id, { ...meta, id, at: Date.now(), finish });
      signal.addEventListener("abort", abort, { once: true });
      this.emit();
    });
  }
  /** The user did what a hand-off asked: the screen goes back to the bots. */
  completeHandOff(id: string): void {
    this.handOffs.get(id)?.finish(true);
    this.handBack();
  }
  /** Declines a waiting hand-off; the bot is told the user did not take over. */
  declineHandOff(id: string): void { this.handOffs.get(id)?.finish(false); }

  /** The stop switch: aborts every running and waiting action and hand-off. Returns the conversations it touched. */
  stopAll(): string[] {
    const touched = new Set<string>();
    for (const entry of this.live) { touched.add(entry.meta.conversationId); entry.controller.abort(new Error(STOPPED)); }
    for (const request of [...this.handOffs.values()]) { touched.add(request.conversationId); request.finish(new Error(STOPPED)); }
    this.wake();
    this.emit();
    return [...touched];
  }
  /** Conversations with an action running or waiting. */
  activeConversations(): string[] {
    return [...new Set([...this.live].map((entry) => entry.meta.conversationId).concat([...this.handOffs.values()].map((request) => request.conversationId)))];
  }
}
