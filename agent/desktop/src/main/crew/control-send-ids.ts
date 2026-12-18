import type { CrewFeatureContext } from "../crew-features/types.js";
import { ControlError } from "./control.js";

/**
 * Send ids make a send idempotent: a script that retries a send with the same id gets the first
 * run back instead of a second message. Kept in `<share>/send-ids.json` so a retry after the app
 * restarted is still recognized; the newest {@link KEEP} for {@link MAX_AGE_MS}.
 */
const FILE = "send-ids.json";
const KEEP = 2000;
const MAX_AGE_MS = 30 * 24 * 60 * 60 * 1000;
const SEND_ID = /^[A-Za-z0-9._:-]{8,80}$/;

interface Entry { conversationId: string; runId: string; at: number }

export class SendLedger {
  private entries: Record<string, Entry> | null = null;
  private writing: Promise<unknown> = Promise.resolve();
  constructor(private readonly ctx: CrewFeatureContext, private readonly now: () => number = Date.now) {}

  static checked(value: unknown): string | undefined {
    if (value === undefined) return undefined;
    if (typeof value !== "string" || !SEND_ID.test(value)) throw new ControlError("invalid", "A send id is 8 to 80 letters, digits, dots, colons, dashes or underscores.");
    return value;
  }

  private async load(): Promise<Record<string, Entry>> {
    this.entries ??= await this.ctx.readJson<Record<string, Entry>>(FILE, {});
    return this.entries;
  }

  async find(id: string): Promise<Entry | undefined> {
    const entry = (await this.load())[id];
    return entry && this.now() - entry.at < MAX_AGE_MS ? entry : undefined;
  }

  async remember(id: string, conversationId: string, runId: string): Promise<void> {
    const entries = await this.load();
    entries[id] = { conversationId, runId, at: this.now() };
    const cutoff = this.now() - MAX_AGE_MS;
    const kept = Object.entries(entries).filter(([, entry]) => entry.at >= cutoff).sort((a, b) => b[1].at - a[1].at).slice(0, KEEP);
    this.entries = Object.fromEntries(kept);
    const next = this.writing.then(() => this.ctx.writeJson(FILE, this.entries));
    this.writing = next.catch(() => {});
    await next;
  }
}
