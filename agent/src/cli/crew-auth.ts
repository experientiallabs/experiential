/**
 * Keys for the Crew app's control socket, on the CLI side.
 *
 * `exp-code crew login` asks the app to pair: the app shows the user an Allow/Deny question naming
 * this program, and on Allow returns a key once. One key is saved per Crew profile. On macOS the key
 * itself goes into the login keychain behind the system prompt (crew-keychain.ts) and
 * `<EXP_CODE_HOME>/crew-logins.json` (owner-only) keeps only its id, name, scope and keychain
 * account, because a bot's shell runs as the same user and can read any file this CLI can. A login
 * saved in the file by an older version is moved into the keychain the next time it is read.
 * Elsewhere the key stays in that owner-only file. Scripts can pass a key instead through `--token-file FILE` or
 * `EXP_CODE_CREW_TOKEN` (there is no flag that takes the key itself: argv is visible to other users).
 *
 * Inside a bot's run the runner sets `EXP_CODE_CREW_BOT_ID` and `EXP_CODE_CREW_RUN_ID`. There this
 * CLI never reads a saved or passed key and never pairs as a program; it asks the app for a key for
 * that one run, which the app gives only to a bot the user allowed (`bots allow-control`), after
 * asking the user once per run.
 */

import { chmod, mkdir, open, readFile, rename, rm, stat } from "node:fs/promises";
import { hostname } from "node:os";
import { join, resolve } from "node:path";
import { expCodeHome } from "./environment.js";
import { CrewControlClient, CrewControlError } from "./crew-client.js";
import { crewKeyStore, keychainAccount } from "./crew-keychain.js";

export const CREW_BOT_ID_ENV = "EXP_CODE_CREW_BOT_ID";
export const CREW_RUN_ID_ENV = "EXP_CODE_CREW_RUN_ID";
export const CREW_TOKEN_ENV = "EXP_CODE_CREW_TOKEN";
export const LOGINS_FILE = "crew-logins.json";
const TOKEN = /^ect_[0-9a-f]{12}_[A-Za-z0-9_-]{43}$/;
/** How long a pairing request may wait for the user. */
const PAIR_WAIT_MS = 2 * 60 * 1000;

export type CrewScope = "read" | "control";
export interface CrewKeyView { id: string; name: string; scope: CrewScope; origin: string; createdAt: number; expiresAt: number | null; lastUsedAt: number | null; current?: boolean }
export interface SavedLogin { id: string; name: string; scope: CrewScope; token: string; savedAt: string }
/** A saved login as the file keeps it: with `store: "keychain"` the token is in the keychain under `account`. */
export interface StoredLogin { id: string; name: string; scope: CrewScope; savedAt: string; token?: string; store?: "keychain"; account?: string }
interface LoginsFile { version: 1; logins: Record<string, StoredLogin> }

export const BOT_REFUSAL =
  "This command runs inside a Crew bot's run (EXP_CODE_CREW_BOT_ID is set), so it does not use your saved Crew key. " +
  "To let this bot control Crew, run exp-code crew bots allow-control BOT in your own terminal; the app then asks you once per run.";

/** Whether this process runs inside a bot's run. */
export function insideBot(env: NodeJS.ProcessEnv): { botId: string; runId: string } | undefined {
  const botId = env[CREW_BOT_ID_ENV]?.trim();
  if (botId === undefined || botId === "") return undefined;
  return { botId, runId: env[CREW_RUN_ID_ENV]?.trim() ?? "" };
}

export function loginsPath(env: NodeJS.ProcessEnv): string {
  return join(expCodeHome(env), LOGINS_FILE);
}

async function readLogins(env: NodeJS.ProcessEnv): Promise<LoginsFile> {
  const path = loginsPath(env);
  let text: string;
  try {
    text = await readFile(path, "utf8");
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") return { version: 1, logins: {} };
    throw error;
  }
  const mode = (await stat(path)).mode;
  if ((mode & 0o077) !== 0) throw new CrewControlError("forbidden", `${path} is readable by other users. Run chmod 600 ${path}, then try again.`);
  let value: unknown;
  try {
    value = JSON.parse(text) as unknown;
  } catch {
    throw new CrewControlError("unavailable", `${path} is damaged. Remove it and run exp-code crew login.`);
  }
  const record = value as Partial<LoginsFile>;
  if (record.version !== 1 || typeof record.logins !== "object" || record.logins === null) throw new CrewControlError("unavailable", `${path} is damaged. Remove it and run exp-code crew login.`);
  return record as LoginsFile;
}

async function writeLogins(env: NodeJS.ProcessEnv, logins: LoginsFile): Promise<void> {
  const dir = expCodeHome(env);
  await mkdir(dir, { recursive: true, mode: 0o700 });
  const path = loginsPath(env);
  const temporary = `${path}.${process.pid}.tmp`;
  const handle = await open(temporary, "w", 0o600);
  try {
    await handle.writeFile(`${JSON.stringify(logins, null, 2)}\n`, "utf8");
  } finally {
    await handle.close();
  }
  await rename(temporary, path);
  await chmod(path, 0o600);
}

/** The saved login's metadata for a Crew profile, without reading the key (no keychain prompt). */
export async function savedLoginInfo(env: NodeJS.ProcessEnv, dataDir: string): Promise<StoredLogin | undefined> {
  return (await readLogins(env)).logins[resolve(dataDir)];
}

/**
 * The saved login for a Crew profile, if any, with its key. On macOS this reads the keychain (the
 * system prompt), and a key an older version left in the file is moved into the keychain first.
 */
export async function savedLogin(env: NodeJS.ProcessEnv, dataDir: string, notice: (line: string) => void = (line) => void process.stderr.write(line)): Promise<SavedLogin | undefined> {
  const logins = await readLogins(env);
  const key = resolve(dataDir);
  const stored = logins.logins[key];
  if (stored === undefined) return undefined;
  const { id, name, scope, savedAt } = stored;
  if (stored.store === "keychain") {
    const store = crewKeyStore(env);
    if (store === undefined || stored.account === undefined) throw new CrewControlError("unavailable", "The saved Crew key is in the macOS login keychain, which this process does not use (EXP_CODE_CREW_KEYCHAIN=off or not macOS). Run exp-code crew login.");
    const token = await store.read(stored.account);
    if (token === undefined || !TOKEN.test(token)) throw new CrewControlError("unauthorized", "The saved Crew key is missing from the login keychain. Run exp-code crew login (the app asks you to allow it).");
    return { id, name, scope, savedAt, token };
  }
  if (typeof stored.token !== "string") throw new CrewControlError("unavailable", `${loginsPath(env)} is damaged. Remove it and run exp-code crew login.`);
  const token = stored.token;
  const store = crewKeyStore(env);
  if (store !== undefined) {
    const account = keychainAccount(key, id);
    await store.save(account, token);
    logins.logins[key] = { id, name, scope, savedAt, store: store.kind, account };
    await writeLogins(env, logins);
    notice(`exp-code crew: moved the saved Crew key from ${loginsPath(env)} into the login keychain.\n`);
  }
  return { id, name, scope, savedAt, token };
}

/** Saves a login: the key into the keychain when there is one, else into the owner-only file. */
export async function saveLogin(env: NodeJS.ProcessEnv, dataDir: string, login: SavedLogin): Promise<"keychain" | "file"> {
  const logins = await readLogins(env);
  const key = resolve(dataDir);
  const store = crewKeyStore(env);
  const earlier = logins.logins[key];
  const { token, ...meta } = login;
  if (store === undefined) logins.logins[key] = { ...meta, token };
  else {
    const account = keychainAccount(key, login.id);
    await store.save(account, token);
    logins.logins[key] = { ...meta, store: store.kind, account };
  }
  await writeLogins(env, logins);
  if (store !== undefined && earlier?.account !== undefined && earlier.account !== logins.logins[key]!.account) await store.remove(earlier.account).catch(() => undefined);
  return store === undefined ? "file" : "keychain";
}

/** Forgets the saved login of a Crew profile, removing its keychain item too. */
export async function forgetLogin(env: NodeJS.ProcessEnv, dataDir: string): Promise<StoredLogin | undefined> {
  const logins = await readLogins(env);
  const key = resolve(dataDir);
  const found = logins.logins[key];
  if (found === undefined) return undefined;
  if (found.store === "keychain" && found.account !== undefined) {
    const store = crewKeyStore(env);
    if (store !== undefined) await store.remove(found.account);
  }
  delete logins.logins[key];
  if (Object.keys(logins.logins).length === 0) await rm(loginsPath(env), { force: true });
  else await writeLogins(env, logins);
  return found;
}

/** Reads a key from `--token-file`, checking it is owner-only. */
export async function readTokenFile(path: string): Promise<string> {
  let info;
  try {
    info = await stat(path);
  } catch (error) {
    throw new CrewControlError("invalid", `cannot read ${path}: ${(error as NodeJS.ErrnoException).code ?? (error as Error).message}`);
  }
  if ((info.mode & 0o077) !== 0) throw new CrewControlError("forbidden", `${path} is readable by other users. Run chmod 600 ${path}.`);
  if (info.size > 1024) throw new CrewControlError("invalid", `${path} is not a Crew key.`);
  const token = (await readFile(path, "utf8")).trim();
  if (!TOKEN.test(token)) throw new CrewControlError("invalid", `${path} is not a Crew key (they start with ect_).`);
  return token;
}

/** Asks the app to pair. Waits while the user decides. */
export async function pair(
  dataDir: string,
  request: { name: string; scope: CrewScope; bot?: { id: string; runId: string } },
  signal?: AbortSignal
): Promise<{ token: string; key: CrewKeyView }> {
  const client = await CrewControlClient.open(dataDir);
  try {
    const bounded = AbortSignal.any([...(signal !== undefined ? [signal] : []), AbortSignal.timeout(PAIR_WAIT_MS)]);
    const answer = (await client.request("pair", { ...request, pid: process.pid, parentPid: process.ppid }, bounded)) as { token: string; key: CrewKeyView };
    if (typeof answer?.token !== "string" || !TOKEN.test(answer.token)) throw new CrewControlError("failed", "The Crew app answered without a key.");
    return answer;
  } finally {
    client.close();
  }
}

/** The name this program shows in the app's question. */
export function clientName(name: string | undefined): string {
  return name ?? `exp-code CLI on ${hostname().replace(/\.local$/, "")}`;
}

/**
 * The key a command uses: inside a bot, one the app gives this run; else `--token-file`, else
 * `EXP_CODE_CREW_TOKEN`, else the saved login. Without any it says to log in (exit 4).
 */
export async function resolveKey(env: NodeJS.ProcessEnv, dataDir: string, tokenFile: string | undefined, signal?: AbortSignal): Promise<{ token: string; source: "bot" | "file" | "env" | "saved" }> {
  const bot = insideBot(env);
  if (bot !== undefined) {
    if (bot.runId === "") throw new CrewControlError("forbidden", BOT_REFUSAL);
    const minted = await pair(dataDir, { name: "exp-code CLI", scope: "control", bot: { id: bot.botId, runId: bot.runId } }, signal).catch((error: unknown) => {
      if (error instanceof CrewControlError && error.code === "forbidden") throw new CrewControlError("forbidden", `${error.message} ${BOT_REFUSAL}`);
      throw error;
    });
    return { token: minted.token, source: "bot" };
  }
  if (tokenFile !== undefined) return { token: await readTokenFile(tokenFile), source: "file" };
  const fromEnv = env[CREW_TOKEN_ENV]?.trim();
  if (fromEnv !== undefined && fromEnv !== "") {
    if (!TOKEN.test(fromEnv)) throw new CrewControlError("invalid", `${CREW_TOKEN_ENV} is not a Crew key (they start with ect_).`);
    return { token: fromEnv, source: "env" };
  }
  const saved = await savedLogin(env, dataDir);
  if (saved === undefined) throw new CrewControlError("unauthorized", "This computer has no Crew key for this profile. Run exp-code crew login (the app asks you to allow it).");
  return { token: saved.token, source: "saved" };
}
