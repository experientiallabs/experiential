import { createHash, randomBytes, timingSafeEqual } from "node:crypto";
import type { CrewFeatureContext } from "../crew-features/types.js";

/** One bot's Bot API settings. The key itself is never kept: only its SHA-256. */
export interface BotApiSettings {
  enabled: boolean;
  keyHash: string;
  keyCreatedAt: number;
  /** API messages run like the user's own, with the bot's tools and approvals. Off: fenced. */
  actsAsYou: boolean;
}

/** One line of a bot's call log: never the message, never the key. */
export interface BotApiCall {
  id: string;
  at: number;
  /** HTTP status the caller got, or 0 for a settings change made in the app. */
  status: number;
  /** Request body size in bytes. */
  bytes: number;
  /** A settings change: "on", "off", "new-key", "as-you-on", "as-you-off". */
  change?: BotApiChange;
  /** The API message this call started, when it started one. */
  message?: string;
  asYou?: true;
  /** Refused calls of the same status within one burst roll into one line. */
  repeats?: number;
}
export type BotApiChange = "on" | "off" | "new-key" | "as-you-on" | "as-you-off" | "retry";

/** A message an outside app sent: the run it started, in a thread of such messages. */
export interface BotApiMessage {
  thread: string;
  /** The run id of the turn. */
  message: string;
  at: number;
  asYou: boolean;
}

interface Saved { version: 1; bots: Record<string, BotApiSettings>; calls: Record<string, BotApiCall[]>; messages: Record<string, BotApiMessage[]> }

export const BOT_API_KEY_PREFIX = "xcb_";
export const MAX_CALLS = 200;
export const MAX_MESSAGES = 200;
/** Refused calls with the same status within this window are one line with a count. */
export const REFUSED_BURST_MS = 15 * 60 * 1000;
const FILE = "botapi.json";
const SAVE_DELAY_MS = 500;

const hashOf = (key: string) => createHash("sha256").update(key, "utf8").digest("hex");
export const newKey = () => `${BOT_API_KEY_PREFIX}${randomBytes(24).toString("base64url")}`;

/** Bot API settings, call logs and API messages, in one owner-only file of the feature's folder. */
export class BotApiStore {
  private data: Saved = { version: 1, bots: {}, calls: {}, messages: {} };
  private timer: ReturnType<typeof setTimeout> | null = null;
  private writing: Promise<void> = Promise.resolve();
  constructor(private readonly ctx: CrewFeatureContext, private readonly now: () => number = Date.now) {}

  async load(): Promise<void> {
    const saved = await this.ctx.readJson<Saved | null>(FILE, null);
    if (saved === null) return;
    if (saved.version !== 1 || typeof saved.bots !== "object") throw new Error("The Bot API settings file is damaged. Remove botapi.json from the Crew data folder to start over.");
    this.data = { version: 1, bots: saved.bots ?? {}, calls: saved.calls ?? {}, messages: saved.messages ?? {} };
  }

  settings(botId: string): BotApiSettings | undefined { return this.data.bots[botId]; }
  enabledBots(): string[] { return Object.entries(this.data.bots).filter(([, value]) => value.enabled).map(([id]) => id); }
  calls(botId: string): BotApiCall[] { return this.data.calls[botId] ?? []; }
  messages(botId: string): BotApiMessage[] { return this.data.messages[botId] ?? []; }

  /** Whether `key` is this bot's current key. Constant-time on the hashes. */
  matches(botId: string, key: string): boolean {
    const settings = this.data.bots[botId];
    if (!settings?.enabled || !key) return false;
    const given = Buffer.from(hashOf(key), "hex");
    const kept = Buffer.from(settings.keyHash, "hex");
    return given.length === kept.length && timingSafeEqual(given, kept);
  }

  /** Turns the API on with a fresh key (returned once), or off, forgetting the key and the "acts as you" mark. */
  async setEnabled(botId: string, enabled: boolean): Promise<string | null> {
    const current = this.data.bots[botId];
    if (!enabled) {
      if (!current) return null;
      delete this.data.bots[botId];
      this.log(botId, { status: 0, bytes: 0, change: "off" });
      await this.flush();
      return null;
    }
    if (current?.enabled) return null;
    const key = newKey();
    this.data.bots[botId] = { enabled: true, keyHash: hashOf(key), keyCreatedAt: this.now(), actsAsYou: false };
    this.log(botId, { status: 0, bytes: 0, change: "on" });
    await this.flush();
    return key;
  }

  /** A new key: the old one stops working, and "acts as you" turns off with it. */
  async replaceKey(botId: string): Promise<string> {
    const current = this.data.bots[botId];
    if (!current?.enabled) throw new Error("Turn the Bot API on first.");
    const key = newKey();
    this.data.bots[botId] = { ...current, keyHash: hashOf(key), keyCreatedAt: this.now(), actsAsYou: false };
    this.log(botId, { status: 0, bytes: 0, change: "new-key" });
    await this.flush();
    return key;
  }

  async setActsAsYou(botId: string, actsAsYou: boolean): Promise<void> {
    const current = this.data.bots[botId];
    if (!current?.enabled) throw new Error("Turn the Bot API on first.");
    if (current.actsAsYou === actsAsYou) return;
    this.data.bots[botId] = { ...current, actsAsYou };
    this.log(botId, { status: 0, bytes: 0, change: actsAsYou ? "as-you-on" : "as-you-off" });
    await this.flush();
  }

  /** Adds a call to the log. A refused call joins the previous line when it has the same status and is in the same burst. */
  log(botId: string, call: Omit<BotApiCall, "id" | "at">): void {
    const list = this.data.calls[botId] ??= [];
    const at = this.now();
    const last = list.at(-1);
    const refused = call.status >= 400 && !call.message;
    if (refused && last && last.status === call.status && !last.message && at - last.at < REFUSED_BURST_MS) {
      list[list.length - 1] = { ...last, at, bytes: call.bytes, repeats: (last.repeats ?? 1) + 1 };
    } else {
      list.push({ id: randomBytes(8).toString("hex"), at, ...call });
      if (list.length > MAX_CALLS) list.splice(0, list.length - MAX_CALLS);
    }
    this.schedule();
  }

  remember(botId: string, message: BotApiMessage): void {
    const list = this.data.messages[botId] ??= [];
    list.push(message);
    if (list.length > MAX_MESSAGES) list.splice(0, list.length - MAX_MESSAGES);
    this.schedule();
  }

  /** Forgets everything about a removed bot. */
  async forget(botId: string): Promise<void> {
    delete this.data.bots[botId];
    delete this.data.calls[botId];
    delete this.data.messages[botId];
    await this.flush();
  }

  private schedule(): void {
    if (this.timer) return;
    this.timer = setTimeout(() => { this.timer = null; void this.flush().catch(() => undefined); }, SAVE_DELAY_MS);
    this.timer.unref?.();
  }

  /** Writes the file now; writes never overlap. */
  async flush(): Promise<void> {
    if (this.timer) { clearTimeout(this.timer); this.timer = null; }
    const snapshot = JSON.parse(JSON.stringify(this.data)) as Saved;
    this.writing = this.writing.catch(() => undefined).then(() => this.ctx.writeJson(FILE, snapshot));
    await this.writing;
  }
}
