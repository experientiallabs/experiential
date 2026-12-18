/**
 * Keys for the Crew app's control socket, on the CLI side.
 *
 * `exp-code crew login` asks the app to pair: the app shows the user an Allow/Deny question naming
 * this program, and on Allow returns a key once. The key is saved in `<EXP_CODE_HOME>/crew-logins.json`
 * (owner-only), one per Crew profile. Scripts can pass a key instead through `--token-file FILE` or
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
interface LoginsFile { version: 1; logins: Record<string, SavedLogin> }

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

/** The saved login for a Crew profile, if any. */
export async function savedLogin(env: NodeJS.ProcessEnv, dataDir: string): Promise<SavedLogin | undefined> {
  return (await readLogins(env)).logins[resolve(dataDir)];
}

export async function saveLogin(env: NodeJS.ProcessEnv, dataDir: string, login: SavedLogin): Promise<void> {
  const logins = await readLogins(env);
  logins.logins[resolve(dataDir)] = login;
  await writeLogins(env, logins);
}

export async function forgetLogin(env: NodeJS.ProcessEnv, dataDir: string): Promise<SavedLogin | undefined> {
  const logins = await readLogins(env);
  const key = resolve(dataDir);
  const found = logins.logins[key];
  if (found === undefined) return undefined;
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
