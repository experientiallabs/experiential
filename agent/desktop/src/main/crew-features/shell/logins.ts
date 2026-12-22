import { createHmac, randomUUID } from "node:crypto";
import { mkdir, readFile } from "node:fs/promises";
import { dirname } from "node:path";
import type { CredentialEncryption } from "../../credentials.js";
import { writeJson } from "../../storage.js";

/** Where a saved login came from: typed on a bot's card in a chat, or added in Settings. */
export type LoginSource = "chat" | "added";

/** What the renderer and the bots may know about a saved login: never its password or 2FA key. */
export interface LoginInfo {
  id: string;
  /** The sign-in page's address as saved (`https://app.example.com/login`). */
  site: string;
  /** Its host, which fill matches against (`app.example.com`). */
  host: string;
  /** Fill only on exactly this host, not on other addresses of its site. */
  exactHost: boolean;
  /** Other hosts this login also signs in on (`accounts.example.net`). */
  alsoHosts: string[];
  username: string | null;
  hasTotp: boolean;
  source: LoginSource;
  updatedAt: number;
  usedAt: number | null;
  /** The bots that may fill it: every bot, or only these ids (none: an empty list). */
  bots: "all" | string[];
}
export interface LoginDraft {
  id?: string; site?: string; username?: string | null; password?: string; totpKey?: string | null;
  exactHost?: boolean; alsoHosts?: string[]; bots?: "all" | string[];
}
const BOT_ID = /^[\w-]{1,80}$/;
/** Which bots may use a login: "all", or a list of bot ids (an empty list: no bot). */
export function loginBots(value: unknown): "all" | string[] {
  if (value === undefined || value === "all") return "all";
  if (!Array.isArray(value) || value.length > 200 || !value.every((id) => typeof id === "string" && BOT_ID.test(id))) throw new Error("logins.error.bots");
  return [...new Set(value as string[])];
}
/** Whether this bot may use the login (no bot given: the person, in Settings). */
export const loginAllows = (login: Pick<LoginInfo, "bots">, botId?: string) => botId === undefined || login.bots === "all" || login.bots.includes(botId);
/** What a fill may type: only the browser fill tool reads it, inside the main process. */
export interface LoginSecrets { id: string; host: string; username: string | null; password: string; totp: string | null }

interface Saved extends Omit<LoginInfo, "hasTotp"> { password: string; totpKey: string | null }
const MAX_LOGINS = 500;
const BASE32 = "ABCDEFGHIJKLMNOPQRSTUVWXYZ234567";

/** A sign-in page address: https, or http on this computer (a local app). Returns its URL. */
export function loginUrl(value: unknown): URL {
  let url: URL;
  try { url = new URL(typeof value === "string" ? (/^[a-z]+:\/\//i.test(value.trim()) ? value.trim() : `https://${value.trim()}`) : ""); }
  catch { throw new Error("logins.error.site"); }
  const local = url.hostname === "localhost" || url.hostname === "127.0.0.1" || url.hostname === "[::1]";
  if (url.protocol !== "https:" && !(url.protocol === "http:" && local)) throw new Error("logins.error.site");
  return url;
}
const hostOf = (value: string) => { try { return new URL(/^[a-z]+:\/\//i.test(value) ? value : `https://${value}`).host.toLowerCase(); } catch { return ""; } };

/** The site a host belongs to: its last two labels (three under a two-letter country code with a short second level, like co.uk). */
export function siteOf(host: string): string {
  const name = host.replace(/:\d+$/, "");
  if (/^[\d.]+$/.test(name) || !name.includes(".")) return host;
  const labels = name.split(".");
  const take = labels.length > 2 && labels.at(-1)!.length === 2 && labels.at(-2)!.length <= 3 ? 3 : 2;
  return labels.slice(-take).join(".");
}

/** Whether a saved login may fill on a page of `pageHost`. */
export function loginMatches(login: Pick<LoginInfo, "host" | "exactHost" | "alsoHosts">, pageHost: string): boolean {
  const host = pageHost.toLowerCase();
  if (host === login.host || login.alsoHosts.includes(host)) return true;
  if (login.exactHost) return false;
  // Same site, same port: app.example.com fills on login.example.com, never on example.net.
  const port = (value: string) => /:(\d+)$/.exec(value)?.[1] ?? "";
  return port(host) === port(login.host) && siteOf(host) === siteOf(login.host) && (host === siteOf(host) || host.endsWith(`.${siteOf(host)}`));
}

/** A base32 2FA key, normalized (spaces and dashes out, capitals); refuses anything else. */
export function totpKeyOf(value: string): string {
  const key = value.replace(/[\s-]/g, "").replace(/=+$/, "").toUpperCase();
  if (key.length < 16 || key.length > 128 || [...key].some((char) => !BASE32.includes(char))) throw new Error("logins.error.totp");
  return key;
}
/** The six-digit code of a base32 key at `now` (RFC 6238: SHA-1, 30 seconds). */
export function totpCode(key: string, now = Date.now()): string {
  let bits = "";
  for (const char of key) bits += BASE32.indexOf(char).toString(2).padStart(5, "0");
  const bytes = Buffer.from((bits.match(/.{8}/g) ?? []).map((byte) => parseInt(byte, 2)));
  const counter = Buffer.alloc(8);
  counter.writeBigUInt64BE(BigInt(Math.floor(now / 1000 / 30)));
  const hash = createHmac("sha1", bytes).update(counter).digest();
  const offset = hash[hash.length - 1]! & 0xf;
  return String((hash.readUInt32BE(offset) & 0x7fffffff) % 1_000_000).padStart(6, "0");
}

/**
 * Saved website logins (site, username, password, an optional 2FA key), sealed with the app's one
 * encryption adapter like the secrets vault. Passwords and keys leave only through `secretsFor`,
 * which the browser fill tool types into a matching page; bots never read them.
 */
export class LoginVault {
  private entries: Saved[] = [];
  private loaded = false;
  private writing: Promise<unknown> = Promise.resolve();
  constructor(private readonly path: string, private readonly encryption: CredentialEncryption, private readonly now = () => Date.now()) {}

  private async load(): Promise<void> {
    if (this.loaded) return;
    let saved: { entries?: Array<Omit<Saved, "password" | "totpKey"> & { password: string; totpKey: string | null }> } = {};
    try { saved = JSON.parse(await readFile(this.path, "utf8")); }
    catch (error) { if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw new Error("logins.error.damaged"); }
    const entries: Saved[] = [];
    for (const entry of saved.entries ?? []) {
      try {
        entries.push({ ...entry, bots: Array.isArray(entry.bots) ? entry.bots.filter((id) => typeof id === "string") : "all", password: await this.encryption.decrypt(Buffer.from(entry.password, "base64")),
          totpKey: entry.totpKey ? await this.encryption.decrypt(Buffer.from(entry.totpKey, "base64")) : null });
      } catch { /* A login the keychain can no longer open is left out; saving drops it. */ }
    }
    this.entries = entries;
    this.loaded = true;
  }
  private async persist(): Promise<void> {
    const sealed = await Promise.all(this.entries.map(async (entry) => ({ ...entry,
      password: (await this.encryption.encrypt(entry.password)).toString("base64"),
      totpKey: entry.totpKey ? (await this.encryption.encrypt(entry.totpKey)).toString("base64") : null })));
    await mkdir(dirname(this.path), { recursive: true, mode: 0o700 });
    await writeJson(this.path, { version: 1, entries: sealed });
  }
  private change<T>(action: () => Promise<T>): Promise<T> {
    const result = this.writing.then(async () => { await this.load(); return action(); });
    this.writing = result.catch(() => {});
    return result;
  }
  private static info({ password: _password, totpKey, ...rest }: Saved): LoginInfo { return { ...rest, alsoHosts: [...rest.alsoHosts], bots: rest.bots === "all" ? "all" : [...rest.bots], hasTotp: !!totpKey }; }

  async list(): Promise<LoginInfo[]> {
    await this.writing; await this.load();
    return this.entries.map(LoginVault.info).sort((a, b) => a.host.localeCompare(b.host) || (a.username ?? "").localeCompare(b.username ?? ""));
  }

  /** Adds a login (no `id`) or changes one; a change without a password keeps the saved one. */
  save(draft: unknown, source: LoginSource = "added"): Promise<LoginInfo> {
    return this.change(async () => {
      if (!await this.encryption.available()) throw new Error("logins.error.keychain");
      const value = (draft ?? {}) as LoginDraft;
      const current = typeof value.id === "string" ? this.entries.find((entry) => entry.id === value.id) : undefined;
      if (value.id !== undefined && !current) throw new Error("logins.error.gone");
      const url = value.site === undefined && current ? new URL(current.site) : loginUrl(value.site);
      const username = value.username === undefined ? current?.username ?? null
        : typeof value.username === "string" && value.username.trim() ? value.username.trim().slice(0, 320) : null;
      const password = value.password === undefined || value.password === "" ? current?.password : value.password;
      if (typeof password !== "string" || !password.length || password.length > 1024) throw new Error("logins.error.password");
      const totpKey = value.totpKey === undefined ? current?.totpKey ?? null : value.totpKey === null || value.totpKey === "" ? null : totpKeyOf(String(value.totpKey));
      const alsoHosts = value.alsoHosts === undefined ? current?.alsoHosts ?? []
        : [...new Set((Array.isArray(value.alsoHosts) ? value.alsoHosts : []).map((host) => hostOf(String(host))).filter(Boolean))].slice(0, 10);
      if (!current && this.entries.length >= MAX_LOGINS) throw new Error("logins.error.full");
      const host = url.host.toLowerCase();
      // One login per site and username: saving the same pair again changes it.
      const same = current ?? this.entries.find((entry) => entry.host === host && entry.username === username);
      const next: Saved = { id: same?.id ?? randomUUID(), site: `${url.origin}${url.pathname}`, host, username, password, totpKey,
        exactHost: typeof value.exactHost === "boolean" ? value.exactHost : same?.exactHost ?? false, alsoHosts,
        source: same?.source ?? source, updatedAt: this.now(), usedAt: same?.usedAt ?? null,
        bots: value.bots === undefined ? same?.bots ?? "all" : loginBots(value.bots) };
      this.entries = [...this.entries.filter((entry) => entry.id !== next.id), next];
      await this.persist();
      return LoginVault.info(next);
    });
  }
  remove(id: unknown): Promise<void> {
    return this.change(async () => { this.entries = this.entries.filter((entry) => entry.id !== id); await this.persist(); });
  }
  /** Forgets a login's 2FA key and keeps the rest. */
  removeTotp(id: unknown): Promise<LoginInfo> {
    return this.change(async () => {
      const entry = this.entries.find((candidate) => candidate.id === id);
      if (!entry) throw new Error("logins.error.gone");
      entry.totpKey = null;
      entry.updatedAt = this.now();
      await this.persist();
      return LoginVault.info(entry);
    });
  }

  /** Saved logins that may fill on a page of this host (a `username` narrows to one; a `botId` to the ones that bot may use). */
  async matching(pageHost: string, username?: string, botId?: string): Promise<LoginInfo[]> {
    return (await this.list()).filter((entry) => loginMatches(entry, pageHost) && (!username || entry.username === username) && loginAllows(entry, botId));
  }
  /** The values a fill types, read for one login that matches the page (and that `botId` may use); counts the use. */
  secretsFor(id: string, pageHost: string, botId?: string): Promise<LoginSecrets> {
    return this.change(async () => {
      const entry = this.entries.find((candidate) => candidate.id === id);
      if (!entry || !loginMatches(entry, pageHost) || !loginAllows(entry, botId)) throw new Error("logins.error.gone");
      entry.usedAt = this.now();
      await this.persist();
      return { id: entry.id, host: entry.host, username: entry.username, password: entry.password, totp: entry.totpKey ? totpCode(entry.totpKey, this.now()) : null };
    });
  }
}
