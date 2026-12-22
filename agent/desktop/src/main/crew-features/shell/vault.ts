import { mkdir, readFile } from "node:fs/promises";
import { dirname } from "node:path";
import type { CredentialEncryption } from "../../credentials.js";
import { writeJson } from "../../storage.js";
import { checkedSource, PasswordManagers, type SecretSource } from "./password-managers.js";

export type { SecretSource };

/** A secret's name, as a bot uses it: an environment variable name. */
export const SECRET_NAME = /^[A-Z][A-Z0-9_]{0,63}$/;
export const MAX_SECRET_BYTES = 16_384;
export const MAX_SECRETS = 200;

/** What the renderer and the bots may know about a secret: never its value. */
export interface SecretInfo {
  name: string;
  description: string;
  /** "all": every bot may use it; otherwise only these bot ids. */
  bots: "all" | string[];
  updatedAt: number;
  /** Times a bot used it, and when last. */
  uses: number;
  usedAt: number | null;
  /** Where the value comes from: kept here, or read from a password manager when a command needs it. */
  source: SecretSource;
}
export interface SecretDraft { name: string; description?: string; bots?: "all" | string[]; value?: string; source?: SecretSource }
/** A reference entry (a password manager source) keeps an empty value: the value is never stored. */
interface Stored extends SecretInfo { value: string }
type SavedEntry = Omit<Stored, "value" | "source"> & { sealed?: string; source?: SecretSource };

function checkedName(value: unknown): string {
  if (typeof value !== "string" || !SECRET_NAME.test(value)) throw new Error("A secret's name is capital letters, digits and underscores, starting with a letter (like GITHUB_TOKEN).");
  return value;
}
function checkedBots(value: unknown): "all" | string[] {
  if (value === undefined || value === "all") return "all";
  if (!Array.isArray(value) || value.length > 200 || !value.every((id) => typeof id === "string" && /^[a-f\d-]{36}$/.test(id))) throw new Error("Choose which bots may use this secret.");
  return [...new Set(value as string[])];
}

/** Lines of a .env file as name/value pairs. Comments, `export ` and simple quotes are understood. */
export function parseEnv(text: string): Array<{ name: string; value: string }> {
  const result: Array<{ name: string; value: string }> = [];
  for (const raw of text.split(/\r?\n/)) {
    const line = raw.trim();
    if (!line || line.startsWith("#")) continue;
    const match = /^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$/.exec(line);
    if (!match) continue;
    let value = match[2]!;
    const quote = value[0];
    if ((quote === '"' || quote === "'") && value.endsWith(quote) && value.length >= 2) {
      value = value.slice(1, -1);
      if (quote === '"') value = value.replace(/\\n/g, "\n").replace(/\\"/g, '"').replace(/\\\\/g, "\\");
    } else value = value.replace(/\s+#.*$/, "");
    result.push({ name: match[1]!.toUpperCase(), value });
  }
  return result;
}

/** The spellings a command can print a value in: as is, base64 (both alphabets, padded or not), hex and URL-encoded. */
function spellings(value: string): string[] {
  const bytes = Buffer.from(value, "utf8");
  const base64 = bytes.toString("base64");
  return [...new Set([value, base64, base64.replace(/=+$/, ""), bytes.toString("base64url"), bytes.toString("hex"), bytes.toString("hex").toUpperCase(), encodeURIComponent(value)])];
}

/**
 * Replaces every secret value in `text` with `[NAME]`, in its common encodings too, longest first so
 * one value inside another stays hidden.
 */
export function redact(text: string, secrets: ReadonlyArray<{ name: string; value: string }>): string {
  const forms = secrets.filter((secret) => secret.value.length >= 4)
    .flatMap((secret) => spellings(secret.value).map((form) => ({ name: secret.name, form })))
    .sort((a, b) => b.form.length - a.form.length);
  let result = text;
  for (const { name, form } of forms) result = result.split(form).join(`[${name}]`);
  return result;
}

/**
 * Secrets the bots can use without seeing them, encrypted with the OS keychain (Electron safeStorage).
 * Values leave this class only through `valuesFor`, which the secrets tool hands to a command's environment.
 */
export class SecretVault {
  private entries: Stored[] = [];
  private loaded = false;
  private writing: Promise<unknown> = Promise.resolve();
  /** The password managers reference entries read from. */
  readonly managers: PasswordManagers;
  constructor(private readonly path: string, private readonly encryption: CredentialEncryption, managers?: PasswordManagers) {
    this.managers = managers ?? new PasswordManagers();
  }

  private async load(): Promise<void> {
    if (this.loaded) return;
    let saved: { entries?: SavedEntry[] } = {};
    try { saved = JSON.parse(await readFile(this.path, "utf8")); }
    catch (error) { if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw new Error("The secrets file is damaged. Move it aside to start an empty vault."); }
    const entries: Stored[] = [];
    for (const entry of saved.entries ?? []) {
      const info = { name: entry.name, description: entry.description, bots: entry.bots, updatedAt: entry.updatedAt, uses: entry.uses ?? 0, usedAt: entry.usedAt ?? null };
      try {
        const source = entry.source === undefined ? { kind: "stored" as const } : checkedSource(entry.source);
        if (source.kind === "stored") entries.push({ ...info, source, value: await this.encryption.decrypt(Buffer.from(entry.sealed ?? "", "base64")) });
        else entries.push({ ...info, source, value: "" });
      }
      catch { /* A value the keychain can no longer open, or a damaged reference, is left out; saving drops it. */ }
    }
    this.entries = entries;
    this.loaded = true;
  }
  private async persist(): Promise<void> {
    // Stored values are sealed; a reference keeps only where to read it (old files have no `source`: stored).
    const sealed = await Promise.all(this.entries.map(async ({ value, source, ...info }): Promise<SavedEntry> => source.kind === "stored"
      ? { ...info, sealed: (await this.encryption.encrypt(value)).toString("base64") }
      : { ...info, source }));
    await mkdir(dirname(this.path), { recursive: true, mode: 0o700 });
    await writeJson(this.path, { version: 1, entries: sealed });
  }
  private change<T>(action: () => Promise<T>): Promise<T> {
    const result = this.writing.then(async () => { await this.load(); return action(); });
    this.writing = result.catch(() => {});
    return result;
  }
  private async available(): Promise<void> {
    if (!await this.encryption.available()) throw new Error("This computer's keychain is unavailable, so secrets can't be kept safely.");
  }

  async list(): Promise<SecretInfo[]> {
    await this.writing; await this.load();
    return this.entries.map(({ value: _value, ...info }): SecretInfo => ({ ...info, bots: info.bots === "all" ? "all" : [...info.bots], source: { ...info.source } })).sort((a, b) => a.name.localeCompare(b.name));
  }
  /**
   * Adds a secret or changes one. A stored secret's change without a value keeps the old value; a
   * password manager reference stores no value. A change without a source keeps the current one.
   */
  save(draft: unknown): Promise<SecretInfo> {
    return this.change(async () => {
      const value = (draft ?? {}) as Partial<SecretDraft>;
      const name = checkedName(value.name);
      const description = typeof value.description === "string" ? value.description.trim().slice(0, 200) : "";
      const current = this.entries.find((entry) => entry.name === name);
      const source = value.source === undefined ? current?.source ?? { kind: "stored" as const } : checkedSource(value.source);
      if (source.kind === "stored") {
        await this.available();
        if (value.value !== undefined && (typeof value.value !== "string" || !value.value.length || Buffer.byteLength(value.value) > MAX_SECRET_BYTES)) throw new Error("A secret's value is up to 16 KB of text.");
        if (value.value === undefined && current?.source.kind !== "stored") throw new Error("Enter the secret's value.");
      } else if (value.value !== undefined) throw new Error("A password manager secret has no value here: it is read from the manager when a command needs it.");
      if (!current && this.entries.length >= MAX_SECRETS) throw new Error(`The vault holds up to ${MAX_SECRETS} secrets.`);
      const next: Stored = { name, description, bots: checkedBots(value.bots ?? current?.bots), updatedAt: Date.now(), uses: current?.uses ?? 0, usedAt: current?.usedAt ?? null,
        source, value: source.kind === "stored" ? value.value ?? current!.value : "" };
      this.entries = [...this.entries.filter((entry) => entry.name !== name), next];
      await this.persist();
      const { value: _value, ...info } = next;
      return info;
    });
  }
  remove(name: unknown): Promise<void> {
    return this.change(async () => {
      const checked = checkedName(name);
      this.entries = this.entries.filter((entry) => entry.name !== checked);
      await this.persist();
    });
  }
  /** Adds every variable of a .env file; existing names keep their bot choice. Returns how many were saved. */
  importEnv(text: string): Promise<number> {
    return this.change(async () => {
      await this.available();
      const pairs = parseEnv(text).filter((pair) => SECRET_NAME.test(pair.name) && pair.value.length && Buffer.byteLength(pair.value) <= MAX_SECRET_BYTES);
      for (const pair of pairs) {
        const current = this.entries.find((entry) => entry.name === pair.name);
        if (!current && this.entries.length >= MAX_SECRETS) break;
        this.entries = [...this.entries.filter((entry) => entry.name !== pair.name),
          { name: pair.name, description: current?.description ?? "", bots: current?.bots ?? "all", updatedAt: Date.now(), uses: current?.uses ?? 0, usedAt: current?.usedAt ?? null, source: { kind: "stored" }, value: pair.value }];
      }
      await this.persist();
      return pairs.length;
    });
  }
  /** The secrets this bot may use, without values. */
  async allowed(botId: string): Promise<SecretInfo[]> {
    return (await this.list()).filter((entry) => entry.bots === "all" || entry.bots.includes(botId));
  }
  /**
   * Values for a command's environment. Refuses a name the bot may not use. A password manager
   * secret is read now, outside the vault's write queue, and never kept. Counts the use once every
   * value was read.
   */
  async valuesFor(botId: string, names: string[]): Promise<Array<{ name: string; value: string }>> {
    const chosen = await this.change(async () => names.map((name) => {
      const entry = this.entries.find((candidate) => candidate.name === name);
      if (!entry || (entry.bots !== "all" && !entry.bots.includes(botId))) throw new Error(`There is no secret named ${name} for this bot. Call secrets_list to see the ones it may use.`);
      return { name: entry.name, source: entry.source, value: entry.value };
    }));
    const values = await Promise.all(chosen.map(async (entry) => ({ name: entry.name,
      value: entry.source.kind === "stored" ? entry.value : await this.managers.read(entry.name, entry.source) })));
    if (values.length) await this.change(async () => {
      const at = Date.now();
      for (const entry of this.entries) if (names.includes(entry.name)) { entry.uses += 1; entry.usedAt = at; }
      await this.persist();
    });
    return values;
  }
  /** `text` with every kept secret value hidden (a password manager's values are never kept, so never in a report either). */
  async hide(text: string): Promise<string> {
    await this.list();
    return redact(text, this.entries.filter((entry) => entry.source.kind === "stored").map((entry) => ({ name: entry.name, value: entry.value })));
  }
  /** A bot was removed: secrets limited to it lose it. */
  forgetBot(botId: string): Promise<void> {
    return this.change(async () => {
      let changed = false;
      for (const entry of this.entries) if (entry.bots !== "all" && entry.bots.includes(botId)) { entry.bots = entry.bots.filter((id) => id !== botId); changed = true; }
      if (changed) await this.persist();
    });
  }
}
