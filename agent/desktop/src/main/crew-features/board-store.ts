import type { CrewFeatureContext } from "./types.js";
import type { DispatchPause } from "./board-caps.js";
import { readBoard, type BoardFile } from "./board-model.js";

/**
 * One JSON file in memory, read once and written whole after each change. Changes run one at a
 * time, so a bot's tool call, a timer and a drag in the window never write over each other. Each
 * saved change is sent to the window as `event` with the new value.
 */
export class JsonStore<T> {
  private value: T | null = null;
  private queue: Promise<unknown> = Promise.resolve();
  constructor(private readonly ctx: CrewFeatureContext, private readonly file: string, private readonly parse: (stored: unknown) => T,
    private readonly event: string, private readonly payload: (value: T) => unknown) {}

  private async load(): Promise<T> {
    if (this.value === null) {
      let stored: unknown;
      // An unparsable file reads as empty; the next change replaces it.
      try { stored = await this.ctx.readJson<unknown>(this.file, null); } catch { stored = null; }
      this.value = this.parse(stored);
    }
    return this.value;
  }

  /** A copy of the whole value. */
  read(): Promise<T> {
    return this.run(async (value) => structuredClone(value));
  }

  /** Applies `change` to a copy, saves it and tells the window. A thrown change saves nothing. */
  change<R>(change: (value: T) => R | Promise<R>): Promise<R> {
    return this.run(async (value) => {
      const draft = structuredClone(value);
      const result = await change(draft);
      await this.ctx.writeJson(this.file, draft);
      this.value = draft;
      this.ctx.emit(this.event, this.payload(draft));
      return structuredClone(result);
    });
  }

  private run<R>(action: (value: T) => Promise<R>): Promise<R> {
    const next = this.queue.then(async () => action(await this.load()));
    this.queue = next.catch(() => {});
    return next;
  }
}

export const BOARD_FILE = "board.json";

/** The board's cards (`board.json`). */
export class BoardStore extends JsonStore<BoardFile> {
  constructor(ctx: CrewFeatureContext) {
    super(ctx, BOARD_FILE, readBoard, "changed", (board) => ({ cards: board.cards }));
  }
}

/** The person's board settings (`settings.json`). */
export interface BoardSettings {
  /** Cards assigned to a bot start its work without a click. */
  autoDispatch: boolean;
  /** The bot that gets a report turn for each problem, or null for none. */
  reportTo: string | null;
  /** When the person last caught up on the board. */
  lastSeenAt: number;
  /** Automatic starts wait for this (a spend limit or no credits); null while they may go. */
  dispatchPause: DispatchPause | null;
}
function readPause(value: unknown): DispatchPause | null {
  const pause = value as Partial<DispatchPause> | null;
  if (!pause || (pause.reason !== "app-cap" && pause.reason !== "credits") || typeof pause.since !== "number") return null;
  return { reason: pause.reason, since: pause.since, until: typeof pause.until === "number" ? pause.until : null };
}
export function readSettings(value: unknown): BoardSettings {
  const stored = (value && typeof value === "object" ? value : {}) as Partial<Record<keyof BoardSettings, unknown>>;
  return {
    autoDispatch: stored.autoDispatch !== false,
    reportTo: typeof stored.reportTo === "string" && stored.reportTo ? stored.reportTo : null,
    lastSeenAt: typeof stored.lastSeenAt === "number" && Number.isFinite(stored.lastSeenAt) ? stored.lastSeenAt : 0,
    dispatchPause: readPause(stored.dispatchPause),
  };
}
export class SettingsStore extends JsonStore<BoardSettings> {
  constructor(ctx: CrewFeatureContext) {
    super(ctx, "settings.json", readSettings, "settings", (settings) => settings);
  }
}
