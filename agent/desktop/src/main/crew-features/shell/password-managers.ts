import { execFile } from "node:child_process";
import { constants } from "node:fs";
import { access, stat } from "node:fs/promises";
import { homedir } from "node:os";
import { delimiter, isAbsolute, join } from "node:path";

/**
 * Password managers as optional vault sources, through their own command-line tools on this
 * computer only (1Password's `op`, Bitwarden's `bw`); never a cloud API or SDK. A value is read
 * when a command asks for it and handed straight to that command: nothing here touches the disk.
 */

export type ManagerId = "op" | "bw";
/** missing: no working tool. signedOut: installed, no account. locked: Bitwarden signed in but not unlocked here. */
export type ManagerState = "missing" | "signedOut" | "locked" | "ready";
export interface ManagerStatus { id: ManagerId; state: ManagerState; version: string | null; unlockedUntil: number | null }

/** Where a secret's value comes from. A reference stores where to read it, never the value. */
export type SecretSource =
  | { kind: "stored" }
  | { kind: "1password"; ref: string }
  | { kind: "bitwarden"; item: string; field: string };

export const VERSION_TIMEOUT_MS = 3_000;
export const READ_TIMEOUT_MS = 10_000;
export const SESSION_TTL_MS = 30 * 60_000;
const FIXED_DIRS = ["/opt/homebrew/bin", "/usr/local/bin", "/usr/bin"];
const VERSION = /^v?\d+(\.\d+){1,3}([-+][0-9A-Za-z.-]+)?$/;
const OP_REF = /^op:\/\/[^/\u0000-\u001f]+\/[^/\u0000-\u001f]+(\/[^/\u0000-\u001f]+){1,2}(\?attribute=[a-z]+)?$/;
const PLAIN = /^[^\u0000-\u001f-][^\u0000-\u001f]*$/;
/** For tests only: the one folder to find fake `op`/`bw` in. Ignored by a packaged app. */
export const TEST_BIN_DIR_ENV = "EXP_CODE_DESKTOP_PM_BIN_DIR";

/** A source as the person typed it, checked; throws a message they can act on. */
export function checkedSource(value: unknown): SecretSource {
  const source = (value ?? { kind: "stored" }) as Partial<{ kind: string; ref: unknown; item: unknown; field: unknown }>;
  switch (source.kind) {
    case "stored": return { kind: "stored" };
    case "1password": {
      const ref = typeof source.ref === "string" ? source.ref.trim() : "";
      if (ref.length > 500 || !OP_REF.test(ref)) throw new Error("A 1Password reference looks like op://vault/item/field.");
      return { kind: "1password", ref };
    }
    case "bitwarden": {
      const item = typeof source.item === "string" ? source.item.trim() : "";
      const field = typeof source.field === "string" && source.field.trim() ? source.field.trim() : "password";
      if (item.length > 200 || !PLAIN.test(item)) throw new Error("Enter the Bitwarden item's name or id.");
      if (field.length > 100 || !PLAIN.test(field)) throw new Error("Enter the Bitwarden field to read, like password.");
      return { kind: "bitwarden", item, field };
    }
    default: throw new Error("Choose where the secret's value comes from.");
  }
}

interface Ran { ok: boolean; stdout: string; stderr: string; timedOut: boolean }
/** Runs a tool by absolute path with an argument array (no shell) and only the given environment. */
function run(file: string, args: string[], env: NodeJS.ProcessEnv, timeoutMs: number): Promise<Ran> {
  return new Promise((resolve) => {
    let child: ReturnType<typeof execFile>;
    try {
      child = execFile(file, args, { env, timeout: timeoutMs, killSignal: "SIGKILL", maxBuffer: 1_048_576, windowsHide: true, encoding: "utf8" }, (error, stdout, stderr) => {
        const timedOut = !!error && ((error as NodeJS.ErrnoException & { killed?: boolean }).killed === true || (error as { signal?: string }).signal === "SIGKILL");
        resolve({ ok: !error, stdout: String(stdout ?? ""), stderr: String(stderr ?? ""), timedOut });
      });
    } catch { resolve({ ok: false, stdout: "", stderr: "", timedOut: false }); return; }
    child.stdin?.end();
  });
}
const firstLine = (text: string) => text.split(/\r?\n/).map((line) => line.trim()).find(Boolean)?.slice(0, 160) ?? "";
const stripNewline = (text: string) => text.replace(/\r?\n$/, "");

async function isPackagedApp(): Promise<boolean> {
  try {
    const electron = await import("electron") as unknown as { app?: { isPackaged?: unknown }; default?: { app?: { isPackaged?: unknown } } };
    const app = electron.app ?? electron.default?.app;
    // Unknown counts as packaged, so the test folder is never honored by accident.
    return typeof app?.isPackaged === "boolean" ? app.isPackaged : true;
  } catch { return true; }
}

export interface PasswordManagerOptions {
  /** Folders to look in, in order; replaces the fixed folders and PATH (tests). */
  dirs?: string[];
  /** The app's environment: PATH to search and pass on, HOME to pass on. */
  env?: NodeJS.ProcessEnv;
  now?: () => number;
  versionTimeoutMs?: number;
  readTimeoutMs?: number;
}
interface Found { path: string; version: string; at: number }

export class PasswordManagers {
  private readonly env: NodeJS.ProcessEnv;
  private readonly now: () => number;
  private readonly versionTimeoutMs: number;
  private readonly readTimeoutMs: number;
  private found = new Map<ManagerId, Promise<Found | null>>();
  private session: { value: string; until: number; timer: NodeJS.Timeout } | null = null;
  private dirs: Promise<string[]>;

  constructor(options: PasswordManagerOptions = {}) {
    this.env = options.env ?? process.env;
    this.now = options.now ?? Date.now;
    this.versionTimeoutMs = options.versionTimeoutMs ?? VERSION_TIMEOUT_MS;
    this.readTimeoutMs = options.readTimeoutMs ?? READ_TIMEOUT_MS;
    this.dirs = options.dirs ? Promise.resolve([...options.dirs]) : this.defaultDirs();
  }

  private async defaultDirs(): Promise<string[]> {
    const testDir = this.env[TEST_BIN_DIR_ENV];
    if (testDir && isAbsolute(testDir) && !await isPackagedApp()) return [testDir];
    const home = this.env.HOME || homedir();
    const fromPath = (this.env.PATH ?? "").split(delimiter).filter((dir) => dir && isAbsolute(dir));
    return [...new Set([...FIXED_DIRS, ...(home && isAbsolute(home) ? [join(home, ".local", "bin")] : []), ...fromPath])];
  }

  /** The environment a tool gets: PATH and HOME, plus Bitwarden's session when it has one. */
  private toolEnv(extra: Record<string, string> = {}): NodeJS.ProcessEnv {
    const env: NodeJS.ProcessEnv = {};
    if (this.env.PATH) env.PATH = this.env.PATH;
    const home = this.env.HOME || homedir();
    if (home) env.HOME = home;
    return { ...env, ...extra };
  }

  /** Finds the tool: the first executable file of that name, which must print a version within the time limit. */
  private locate(id: ManagerId, fresh = false): Promise<Found | null> {
    const cached = this.found.get(id);
    if (cached && !fresh) return cached;
    const search = (async (): Promise<Found | null> => {
      for (const dir of await this.dirs) {
        const path = join(dir, id);
        try {
          if (!(await stat(path)).isFile()) continue;
          await access(path, constants.X_OK);
        } catch { continue; }
        const result = await run(path, ["--version"], this.toolEnv(), this.versionTimeoutMs);
        const version = result.ok ? result.stdout.trim() : "";
        // The first tool found decides: a broken one is not passed over for another of the same name.
        return VERSION.test(version) ? { path, version: version.replace(/^v/, ""), at: this.now() } : null;
      }
      return null;
    })();
    this.found.set(id, search);
    return search;
  }

  private bwSession(): string | null {
    if (this.session && this.session.until <= this.now()) this.lockBitwarden();
    return this.session?.value ?? null;
  }

  /** Both managers' state, looked up again. */
  async status(): Promise<ManagerStatus[]> {
    return Promise.all((["op", "bw"] as const).map((id) => this.stateOf(id, true)));
  }
  private async stateOf(id: ManagerId, fresh: boolean): Promise<ManagerStatus> {
    const found = await this.locate(id, fresh);
    if (!found) return { id, state: "missing", version: null, unlockedUntil: null };
    if (id === "op") {
      const whoami = await run(found.path, ["whoami"], this.toolEnv(), this.readTimeoutMs);
      return { id, state: whoami.ok ? "ready" : "signedOut", version: found.version, unlockedUntil: null };
    }
    const session = this.bwSession();
    const result = await run(found.path, ["status", "--nointeraction"], this.toolEnv(session ? { BW_SESSION: session } : {}), this.readTimeoutMs);
    let status = "";
    try { status = String((JSON.parse(result.stdout) as { status?: unknown }).status ?? ""); } catch { /* unreadable counts as signed out */ }
    if (status === "unlocked" && session) return { id, state: "ready", version: found.version, unlockedUntil: this.session?.until ?? null };
    if (session && status !== "unlocked") this.lockBitwarden();
    return { id, state: status === "locked" || status === "unlocked" ? "locked" : "signedOut", version: found.version, unlockedUntil: null };
  }

  /** Unlocks Bitwarden with the master password; keeps the session in memory for 30 minutes. */
  async unlockBitwarden(password: unknown): Promise<ManagerStatus> {
    if (typeof password !== "string" || !password.length || password.length > 1024) throw new Error("Enter your Bitwarden master password.");
    const found = await this.locate("bw");
    if (!found) throw new Error("The Bitwarden CLI is not installed.");
    const result = await run(found.path, ["unlock", "--raw", "--nointeraction", "--passwordenv", "EXP_BW_PASSWORD"], this.toolEnv({ EXP_BW_PASSWORD: password }), this.readTimeoutMs);
    const session = result.ok ? result.stdout.trim() : "";
    if (!session || /\s/.test(session)) throw new Error(result.timedOut ? "Bitwarden took too long to unlock." : "Bitwarden did not unlock. Check the master password, and that you are signed in (bw login).");
    this.lockBitwarden();
    const until = this.now() + SESSION_TTL_MS;
    const timer = setTimeout(() => this.lockBitwarden(), SESSION_TTL_MS);
    timer.unref?.();
    this.session = { value: session, until, timer };
    return this.stateOf("bw", false);
  }
  /** Forgets the Bitwarden session. */
  lockBitwarden(): void {
    if (this.session) clearTimeout(this.session.timer);
    this.session = null;
  }

  /**
   * 1Password's vaults, a vault's items, or an item's fields, by name, for the reference picker
   * (vault, then item, then field). Names only: the field list never carries a value.
   */
  async listOnePassword(vault?: unknown, item?: unknown): Promise<string[]> {
    const found = await this.locate("op");
    if (!found) throw new Error("The 1Password CLI is not installed.");
    const name = (value: unknown, what: string) => {
      if (typeof value !== "string" || !value.trim() || value.length > 200 || !PLAIN.test(value)) throw new Error(`Choose a 1Password ${what}.`);
      return value.trim();
    };
    const args = item !== undefined ? ["item", "get", name(item, "item"), "--vault", name(vault, "vault"), "--format", "json"]
      : vault !== undefined ? ["item", "list", "--vault", name(vault, "vault"), "--format", "json"] : ["vault", "list", "--format", "json"];
    const result = await run(found.path, args, this.toolEnv(), this.readTimeoutMs);
    if (result.timedOut) throw new Error(`1Password did not answer within ${Math.round(this.readTimeoutMs / 1000)} seconds.`);
    if (!result.ok) throw new Error(firstLine(result.stderr) || "1Password could not list them. Check that you are signed in (op signin).");
    let parsed: unknown;
    try { parsed = JSON.parse(result.stdout); } catch { throw new Error("1Password answered with something unreadable."); }
    const names = (list: unknown, key: string) => Array.isArray(list) ? list.flatMap((entry) => entry && typeof entry === "object" && typeof (entry as Record<string, unknown>)[key] === "string" ? [(entry as Record<string, string>)[key]!] : []) : [];
    const listed = item !== undefined ? names((parsed as { fields?: unknown }).fields, "label") : names(parsed, vault !== undefined ? "title" : "name");
    // A name with a slash cannot be written in an op:// reference.
    return [...new Set(listed.filter((entry) => entry && !entry.includes("/")))].sort((a, b) => a.localeCompare(b)).slice(0, 500);
  }

  /** Reads one value now. Throws a message that names the secret, never a value. */
  async read(name: string, source: Exclude<SecretSource, { kind: "stored" }>): Promise<string> {
    const label = source.kind === "1password" ? "1Password" : "Bitwarden";
    const fail = (why: string) => new Error(`Could not read the secret ${name} from ${label}: ${why}`);
    const found = await this.locate(source.kind === "1password" ? "op" : "bw");
    if (!found) throw fail(`the ${label} CLI is not installed on this computer.`);
    let result: Ran;
    let value: string;
    if (source.kind === "1password") {
      result = await run(found.path, ["read", source.ref], this.toolEnv(), this.readTimeoutMs);
      value = stripNewline(result.stdout);
    } else {
      const session = this.bwSession();
      if (!session) throw fail("Bitwarden is locked. Unlock it in Settings, Secrets.");
      const env = this.toolEnv({ BW_SESSION: session });
      const field = source.field.toLowerCase();
      if (field === "password" || field === "totp") {
        result = await run(found.path, ["get", field, source.item, "--nointeraction"], env, this.readTimeoutMs);
        value = stripNewline(result.stdout);
      } else {
        result = await run(found.path, ["get", "item", source.item, "--nointeraction"], env, this.readTimeoutMs);
        value = result.ok ? fieldOf(result.stdout, source.field) ?? "" : "";
        if (result.ok && !value) throw fail(`the item has no field named ${source.field}.`);
      }
    }
    if (result.timedOut) throw fail(`${label} did not answer within ${Math.round(this.readTimeoutMs / 1000)} seconds.`);
    if (!result.ok) throw fail(firstLine(result.stderr) || `${label} could not read it. Check that you are signed in and the reference is right.`);
    if (!value) throw fail("the value is empty.");
    return value;
  }
}

/** A field of a Bitwarden item: login username/password, notes, a custom field by name, or a URI. */
export function fieldOf(json: string, field: string): string | null {
  let item: { login?: { username?: unknown; password?: unknown; uris?: Array<{ uri?: unknown }> }; notes?: unknown; fields?: Array<{ name?: unknown; value?: unknown }> };
  try { item = JSON.parse(json); } catch { return null; }
  const text = (value: unknown) => typeof value === "string" && value.length ? value : null;
  switch (field.toLowerCase()) {
    case "username": return text(item.login?.username);
    case "password": return text(item.login?.password);
    case "notes": return text(item.notes);
    case "uri": return text(item.login?.uris?.[0]?.uri);
    default: return text(item.fields?.find((candidate) => candidate.name === field)?.value);
  }
}
