import { createHash, randomBytes, timingSafeEqual } from "node:crypto";
import { execFile } from "node:child_process";
import { readFile } from "node:fs/promises";
import { ControlError } from "./control.js";

/**
 * Who may use Crew's control socket. Each client holds its own key, minted when the user allows it
 * in the app (pairing), made in Settings or by `exp-code crew token create`, or handed to the CLI
 * that started a headless host. Keys are saved only as SHA-256 hashes; the key itself is returned
 * once. A key is `read` (look) or `control` (also send, create, change, delete).
 */
export const controlScopes = ["read", "control"] as const;
export type ControlScope = typeof controlScopes[number];
export type TokenOrigin = "paired" | "created" | "serve" | "bot";

export interface ControlTokenRecord {
  id: string;
  name: string;
  scope: ControlScope;
  /** SHA-256 of the secret part, hex. */
  hash: string;
  origin: TokenOrigin;
  createdAt: number;
  expiresAt: number | null;
  lastUsedAt: number | null;
  /** For a bot's key: the bot and the run it lives for. Never saved. */
  botId?: string;
  runId?: string;
}
/** A key as lists show it: never the hash. */
export type ControlTokenView = Omit<ControlTokenRecord, "hash" | "runId">;

/** What the app saves: hashed keys and the bots the user let drive Crew (asked once per run). */
interface SavedAccess { version: 1; tokens: ControlTokenRecord[]; botControl: string[] }

export const TOKENS_FILE = "tokens.json";
export const MAX_TOKEN_DAYS = 180;
export const DEFAULT_TOKEN_DAYS = 90;
const DAY = 24 * 60 * 60 * 1000;
const MAX_TOKENS = 100;
const TOKEN = /^ect_([0-9a-f]{12})_([A-Za-z0-9_-]{43})$/;
const NAME_MAX = 80;
/** How often a key's "last used" time is written. */
const LAST_USED_EVERY = 60_000;

const hashOf = (secret: string) => createHash("sha256").update(secret).digest("hex");
const view = ({ hash: _hash, runId: _runId, ...rest }: ControlTokenRecord): ControlTokenView => rest;

export function checkedName(value: unknown, label = "The key's name"): string {
  if (typeof value !== "string") throw new ControlError("invalid", `${label} must be text.`);
  const name = value.replace(/[\p{Cc}\p{Cf}]/gu, " ").replace(/\s+/g, " ").trim();
  if (!name) throw new ControlError("invalid", `${label} is empty.`);
  if (name.length > NAME_MAX) throw new ControlError("invalid", `${label} is at most ${NAME_MAX} characters.`);
  return name;
}
export function checkedScope(value: unknown): ControlScope {
  if (value === undefined) return "control";
  if (value === "read" || value === "control") return value;
  throw new ControlError("invalid", "The scope is read or control.");
}

/** Hashed keys in `<share>/tokens.json`, plus bot keys that live in memory for one run. */
export class ControlTokenStore {
  private saved: SavedAccess = { version: 1, tokens: [], botControl: [] };
  private readonly ephemeral = new Map<string, ControlTokenRecord>();
  private writing: Promise<unknown> = Promise.resolve();
  constructor(private readonly io: { read(): Promise<unknown>; write(value: SavedAccess): Promise<void> }, private readonly now: () => number = Date.now) {}

  async load(): Promise<void> {
    const value = await this.io.read();
    if (value === null || value === undefined) return;
    const record = value as Partial<SavedAccess>;
    if (record.version !== 1 || !Array.isArray(record.tokens) || !Array.isArray(record.botControl)) throw new Error("Crew's key list (tokens.json) is damaged. Move it aside to start a new list; every client then pairs again.");
    this.saved = { version: 1, tokens: record.tokens.filter((token) => token && typeof token.id === "string" && typeof token.hash === "string"), botControl: record.botControl.filter((id) => typeof id === "string") };
  }

  private save(): Promise<void> {
    const next = this.writing.then(() => this.io.write(this.saved));
    this.writing = next.catch(() => {});
    return next;
  }

  /** Mints a key and returns it once. `secret` lets a headless host register a key its launcher made. */
  async mint(options: { name: string; scope: ControlScope; origin: TokenOrigin; days?: number | null; botId?: string; runId?: string }): Promise<{ token: string; record: ControlTokenView }> {
    const name = checkedName(options.name);
    const days = options.days === undefined ? (options.origin === "bot" ? null : MAX_TOKEN_DAYS) : options.days;
    if (days !== null && (!Number.isFinite(days) || days <= 0 || days > MAX_TOKEN_DAYS)) throw new ControlError("invalid", `A key lasts at most ${MAX_TOKEN_DAYS} days.`);
    if (options.origin !== "bot" && this.saved.tokens.length >= MAX_TOKENS) throw new ControlError("invalid", `Crew keeps at most ${MAX_TOKENS} keys. Revoke one first.`);
    const id = randomBytes(6).toString("hex");
    const secret = randomBytes(32).toString("base64url");
    const now = this.now();
    const record: ControlTokenRecord = { id, name, scope: options.scope, hash: hashOf(secret), origin: options.origin, createdAt: now,
      expiresAt: days === null ? null : now + Math.round(days * DAY), lastUsedAt: null,
      ...(options.botId ? { botId: options.botId } : {}), ...(options.runId ? { runId: options.runId } : {}) };
    if (options.origin === "bot") this.ephemeral.set(id, record);
    else { this.saved.tokens.push(record); await this.save(); }
    return { token: `ect_${id}_${secret}`, record: view(record) };
  }

  /**
   * Registers a key whose secret only the launcher knows: `exp-code crew serve` passes its SHA-256
   * to the headless host. It replaces the previous serve key.
   */
  async registerServeKey(hash: string): Promise<string> {
    if (!/^[0-9a-f]{12}:[0-9a-f]{64}$/.test(hash)) throw new Error("The serve key is malformed.");
    const [id, digest] = hash.split(":") as [string, string];
    const now = this.now();
    this.saved.tokens = this.saved.tokens.filter((token) => token.origin !== "serve");
    this.saved.tokens.push({ id, name: "exp-code crew serve", scope: "control", hash: digest, origin: "serve", createdAt: now, expiresAt: now + MAX_TOKEN_DAYS * DAY, lastUsedAt: null });
    await this.save();
    return id;
  }

  /** The record a presented key belongs to, or null. */
  verify(token: unknown): ControlTokenRecord | null {
    if (typeof token !== "string") return null;
    const match = TOKEN.exec(token);
    if (!match) return null;
    const [, id, secret] = match as unknown as [string, string, string];
    const record = this.ephemeral.get(id!) ?? this.saved.tokens.find((entry) => entry.id === id);
    if (!record) return null;
    const expected = Buffer.from(record.hash, "hex");
    const actual = Buffer.from(hashOf(secret!), "hex");
    if (expected.length !== actual.length || !timingSafeEqual(expected, actual)) return null;
    const now = this.now();
    if (record.expiresAt !== null && record.expiresAt <= now) return null;
    if (record.lastUsedAt === null || now - record.lastUsedAt > LAST_USED_EVERY) {
      record.lastUsedAt = now;
      if (record.origin !== "bot") void this.save().catch(() => {});
    }
    return record;
  }

  list(): ControlTokenView[] {
    const now = this.now();
    return [...this.saved.tokens, ...this.ephemeral.values()].filter((token) => token.expiresAt === null || token.expiresAt > now).map(view);
  }

  async revoke(id: unknown): Promise<ControlTokenView> {
    if (typeof id !== "string" || !id.trim()) throw new ControlError("invalid", "Name the key to revoke by its id.");
    const wanted = id.trim();
    const ephemeral = this.ephemeral.get(wanted);
    if (ephemeral) { this.ephemeral.delete(wanted); return view(ephemeral); }
    const record = this.saved.tokens.find((token) => token.id === wanted);
    if (!record) throw new ControlError("not_found", `No key has the id ${wanted}. Run exp-code crew token list.`);
    this.saved.tokens = this.saved.tokens.filter((token) => token !== record);
    await this.save();
    return view(record);
  }

  /** Ends the keys a bot run held, when the run ends. */
  endRun(runId: string): void {
    for (const [id, record] of this.ephemeral) if (record.runId === runId) this.ephemeral.delete(id);
  }

  botControl(): string[] { return [...this.saved.botControl]; }
  async setBotControl(botId: string, allowed: boolean): Promise<void> {
    const has = this.saved.botControl.includes(botId);
    if (has === allowed) return;
    this.saved.botControl = allowed ? [...this.saved.botControl, botId] : this.saved.botControl.filter((id) => id !== botId);
    if (!allowed) for (const [id, record] of this.ephemeral) if (record.botId === botId) this.ephemeral.delete(id);
    await this.save();
  }
}

/** What a client says about itself when it asks to pair. Self-reported: the user decides. */
export interface PairingClient {
  name: string;
  scope: ControlScope;
  pid: number | null;
  parentPid: number | null;
}

export function checkedClient(params: Record<string, unknown>): PairingClient {
  const pid = (value: unknown) => typeof value === "number" && Number.isSafeInteger(value) && value > 1 ? value : null;
  return { name: checkedName(params.name, "The client's name"), scope: checkedScope(params.scope), pid: pid(params.pid), parentPid: pid(params.parentPid) };
}

/** The command line of a process, when it is cheap to learn: /proc on Linux, ps on macOS. */
export async function processCommand(pid: number | null): Promise<string | null> {
  if (pid === null) return null;
  const clean = (text: string) => text.replace(/[\p{Cc}\p{Cf}]/gu, " ").replace(/\s+/g, " ").trim().slice(0, 160) || null;
  if (process.platform === "linux") {
    try { return clean((await readFile(`/proc/${pid}/cmdline`, "utf8")).replaceAll("\0", " ")); } catch { return null; }
  }
  return new Promise((resolve) => {
    execFile("/bin/ps", ["-ww", "-p", String(pid), "-o", "command="], { timeout: 1000, maxBuffer: 16 * 1024 }, (error, stdout) => resolve(error ? null : clean(stdout)));
  });
}

/** The approval question the app shows, in plain words. */
export function pairingQuestion(client: PairingClient, parentCommand: string | null, bot?: { name: string }): { message: string; detail: string } {
  const what = client.scope === "read" ? "look at your bots, channels and messages" : "send messages, and create, change, pause and delete bots and channels";
  const process_ = [client.pid !== null ? `Process ${client.pid}` : null, parentCommand ? `started by: ${parentCommand}` : client.parentPid !== null ? `started by process ${client.parentPid}` : null].filter(Boolean).join(", ");
  if (bot) {
    return { message: `Let ${bot.name} control your Crew during this run?`,
      detail: `${bot.name} asked through ${client.name}. It could ${what} until this run ends.${process_ ? `\n\n${process_}.` : ""}` };
  }
  return { message: `Allow ${client.name} to control your Crew?`,
    detail: `It could ${what}. It gets its own key; revoke it any time in Settings, Sharing.${process_ ? `\n\n${process_}.` : ""}\n\nAllow only a program you just started.` };
}

/** Limits prompts so a client cannot flood the user with questions. */
export class PairingThrottle {
  private open = false;
  private recent: number[] = [];
  constructor(private readonly perMinute = 5, private readonly now: () => number = Date.now) {}
  async run<T>(ask: () => Promise<T>): Promise<T> {
    if (this.open) throw new ControlError("busy", "Another program is waiting for the user's answer. Try again in a moment.");
    const now = this.now();
    this.recent = this.recent.filter((at) => now - at < 60_000);
    if (this.recent.length >= this.perMinute) throw new ControlError("busy", "Too many pairing requests. Wait a minute.");
    this.recent.push(now);
    this.open = true;
    try { return await ask(); } finally { this.open = false; }
  }
}
