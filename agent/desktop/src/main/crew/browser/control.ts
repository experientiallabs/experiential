import { randomBytes } from "node:crypto";
import type { ControlView } from "./api.js";

/** How long a take waits for the bot's running action before saying it waits (3 tries of 800 ms). */
export const TAKE_PATIENCE_MS = 2400;
/** A kept hold (Take control) ends after this long without input. */
export const KEPT_IDLE_MS = 5 * 60_000;
/** A hold the user started by typing an address or clicking the page ends sooner, and only delays the bots. */
export const SOFT_IDLE_MS = 5_000;
/** A hold ends this long after the last live view closed. */
export const UNWATCHED_MS = 2 * 60_000;

export interface ActionMeta { botName: string; action: string; readOnly?: boolean }
interface Waiter { resolve: () => void }
interface Request { id: string; botName: string; reason: string; done: (handled: boolean) => void; taken: boolean }

/**
 * Who drives one browser: the bots' actions run one at a time; the user can take it, which waits
 * for the running action, then holds every other bot action until Hand back. Read-only actions
 * still run while the user holds it, since they change nothing.
 */
export class BrowserControl {
  private busy: ActionMeta | null = null;
  /** Read-only actions running beside the user's hold: once the hold ends they still hold the browser. */
  private readers: ActionMeta[] = [];
  private queue: Promise<unknown> = Promise.resolve();
  private holding: "no" | "taking" | "kept" | "soft" = "no";
  private slowTake = false;
  private released: Waiter[] = [];
  private idleTimer: ReturnType<typeof setTimeout> | null = null;
  private takeTimer: ReturnType<typeof setTimeout> | null = null;
  private requests: Request[] = [];
  private onGrant: (() => void)[] = [];
  connecting = false;

  constructor(private readonly changed: (view: ControlView) => void, private readonly timings = { kept: KEPT_IDLE_MS, soft: SOFT_IDLE_MS, patience: TAKE_PATIENCE_MS }) {}

  view(): ControlView {
    const request = this.requests[0];
    const base: ControlView = this.holding === "kept" || this.holding === "soft" ? { state: "user", kept: this.holding === "kept" }
      : this.holding === "taking" ? { state: this.slowTake ? "waiting" : "taking", ...(this.acting ? { botName: this.acting.botName } : {}) }
      : this.acting ? { state: "bot", botName: this.acting.botName, action: this.acting.action }
      : { state: this.connecting ? "connecting" : "idle" };
    return request ? { ...base, request: { id: request.id, botName: request.botName, reason: request.reason } } : base;
  }
  get userHolds(): boolean { return this.holding === "kept" || this.holding === "soft"; }
  get botBusy(): boolean { return this.acting !== null; }
  /** The bot action holding the browser: a write action, else a read-only one (a wait) still running. */
  private get acting(): ActionMeta | null { return this.busy ?? this.readers[0] ?? null; }
  private emit(): void { this.changed(this.view()); }

  /**
   * Runs a bot action. Write actions wait for their turn and, while the user holds the browser, for
   * Hand back; then they report `paused` without acting, since the page may have changed.
   */
  async run<T>(meta: ActionMeta, signal: AbortSignal, work: (signal: AbortSignal) => Promise<T>): Promise<{ ok: T } | { paused: true }> {
    if (meta.readOnly && this.userHolds) {
      // It runs beside the hold (it changes nothing), and holds the browser if the hold ends first.
      this.readers.push(meta);
      try { return { ok: await work(signal) }; } finally {
        this.readers = this.readers.filter((entry) => entry !== meta);
        this.settled();
      }
    }
    let release!: () => void;
    const turn = new Promise<void>((resolve) => { release = resolve; });
    const previous = this.queue;
    this.queue = previous.then(() => turn);
    try {
      await abortable(previous, signal);
      // A moment of the user's own use (an address typed, a click while nobody acted) only delays the
      // bot. A real take (Take control) means the page may have changed: the action reports it paused.
      while (this.holding === "soft" && !meta.readOnly) await this.untilReleased(signal);
      if (this.holding !== "no" && !meta.readOnly) {
        await this.untilReleased(signal);
        return { paused: true };
      }
      this.busy = meta;
      this.emit();
      try { return { ok: await work(signal) }; } finally {
        this.busy = null;
        this.settled();
      }
    } finally { release(); }
  }

  /** A bot action ended: a waiting take is granted once no other bot action runs. */
  private settled(): void {
    if (this.holding === "taking" && !this.acting) this.grant("kept");
    else this.emit();
  }

  /** The user takes control; resolves once they hold it (after the running action ends). */
  async take(kind: "kept" | "soft" = "kept"): Promise<void> {
    if (this.userHolds) { if (kind === "kept") this.holding = "kept"; this.touch(); this.emit(); return; }
    if (!this.acting) { this.grant(kind); return; }
    if (this.holding !== "taking") {
      this.holding = "taking";
      this.slowTake = false;
      this.takeTimer = setTimeout(() => { this.slowTake = true; this.emit(); }, this.timings.patience);
      this.emit();
    }
    await new Promise<void>((resolve) => { this.onGrant.push(resolve); });
  }
  private grant(kind: "kept" | "soft"): void {
    if (this.takeTimer) clearTimeout(this.takeTimer);
    this.takeTimer = null;
    this.holding = kind;
    this.slowTake = false;
    for (const request of this.requests) request.taken = true;
    this.touch();
    this.emit();
    for (const resolve of this.onGrant.splice(0)) resolve();
  }
  /** User input keeps the hold alive. */
  touch(): void {
    if (!this.userHolds) return;
    if (this.idleTimer) clearTimeout(this.idleTimer);
    this.idleTimer = setTimeout(() => this.handBack(), this.holding === "kept" ? this.timings.kept : this.timings.soft);
  }
  /** Ends the user's hold: waiting bot actions report that they paused; a sign-in request completes. */
  handBack(): void {
    if (this.holding === "no") return;
    if (this.idleTimer) clearTimeout(this.idleTimer);
    if (this.takeTimer) clearTimeout(this.takeTimer);
    this.idleTimer = this.takeTimer = null;
    const wasHolding = this.userHolds;
    this.holding = "no";
    this.slowTake = false;
    if (wasHolding) {
      const finished = this.requests.filter((entry) => entry.taken);
      this.requests = this.requests.filter((entry) => !entry.taken);
      for (const request of finished) request.done(true);
    }
    for (const waiter of this.released.splice(0)) waiter.resolve();
    for (const resolve of this.onGrant.splice(0)) resolve();
    this.emit();
  }

  /** A bot asks the user to do something in the browser (sign in). Resolves true once they took it and handed it back. */
  request(botName: string, reason: string, signal: AbortSignal): Promise<boolean> {
    return new Promise<boolean>((resolve, reject) => {
      const request: Request = { id: randomBytes(6).toString("hex"), botName, reason, taken: this.userHolds, done: (handled) => { signal.removeEventListener("abort", stop); resolve(handled); } };
      const stop = () => { this.requests = this.requests.filter((entry) => entry !== request); this.emit(); reject(signal.reason); };
      signal.addEventListener("abort", stop, { once: true });
      this.requests.push(request);
      this.emit();
    });
  }
  decline(id: string): void {
    const request = this.requests.find((entry) => entry.id === id);
    if (!request) return;
    this.requests = this.requests.filter((entry) => entry !== request);
    request.done(false);
    this.emit();
  }

  private untilReleased(signal: AbortSignal): Promise<void> {
    return abortable(new Promise<void>((resolve) => this.released.push({ resolve })), signal);
  }
  dispose(): void {
    if (this.idleTimer) clearTimeout(this.idleTimer);
    if (this.takeTimer) clearTimeout(this.takeTimer);
  }
}

function abortable<T>(work: Promise<T>, signal: AbortSignal): Promise<T> {
  if (signal.aborted) return Promise.reject(signal.reason);
  return new Promise<T>((resolve, reject) => {
    const stop = () => reject(signal.reason);
    signal.addEventListener("abort", stop, { once: true });
    work.then((value) => { signal.removeEventListener("abort", stop); resolve(value); }, (error) => { signal.removeEventListener("abort", stop); reject(error); });
  });
}
