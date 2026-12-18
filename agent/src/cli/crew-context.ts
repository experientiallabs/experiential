/**
 * What every `exp-code crew` verb gets: the parsed command line, where to print, and one way to
 * reach the app with this program's key.
 */

import { existsSync } from "node:fs";
import { readFile, stat, writeFile } from "node:fs/promises";
import { resolve } from "node:path";
import type { Readable } from "node:stream";
import { resolveKey } from "./crew-auth.js";
import { CREW_EXIT, exitForStatus, formatCrewDuration, parseCrewDuration, UsageError, type ParsedArgs } from "./crew-args.js";
import { CrewControlClient, CrewControlError, describeRunEnding, describeWaitingInput, MAX_CONTROL_TEXT, type CrewWaitOutcome } from "./crew-client.js";

/** Where the command reads and writes; tests pass their own. */
export interface CrewIo {
  stdout: { write(text: string): unknown };
  stderr: { write(text: string): unknown };
  stdin: Readable & { isTTY?: boolean };
  /** Aborts the command (exit 130). Without one, SIGINT does. */
  signal?: AbortSignal;
  /** Resolves relative `--out`, `--message-file` and apply paths. */
  cwd?: string;
}

export interface Context {
  parsed: ParsedArgs;
  io: CrewIo;
  cwd: string;
  dataDir: string;
  env: NodeJS.ProcessEnv;
  signal: AbortSignal;
  json: boolean;
  quiet: boolean;
  kind: "bot" | "channel" | undefined;
  fail(message: string): void;
}

export type VerbAction = (ctx: Context) => Promise<number>;

export const DEFAULT_TIMEOUT_MS = 10 * 60 * 1000;
/** How long past the app's own timeout the client waits for an answer before giving up. */
const CLIENT_GRACE_MS = 30_000;

/** A connection with this program's key. */
export async function connect(ctx: Context): Promise<CrewControlClient> {
  const key = await resolveKey(ctx.env, ctx.dataDir, ctx.parsed.values.get("--token-file") !== undefined ? resolve(ctx.cwd, ctx.parsed.values.get("--token-file")!) : undefined, ctx.signal);
  return CrewControlClient.open(ctx.dataDir, key.token);
}

/** One request on a fresh connection; the connection closes after it. */
export async function call(ctx: Context, method: string, params: Record<string, unknown> = {}, waitMs?: number): Promise<unknown> {
  const client = await connect(ctx);
  try {
    const signal = waitMs === undefined ? ctx.signal : AbortSignal.any([ctx.signal, AbortSignal.timeout(waitMs + CLIENT_GRACE_MS)]);
    try {
      return await client.request(method, params, signal);
    } catch (error) {
      if (error instanceof CrewControlError && error.code === "aborted" && !ctx.signal.aborted) {
        throw new CrewControlError("timeout", "The Crew app did not answer in time.");
      }
      throw error;
    }
  } finally {
    client.close();
  }
}

export function targetParams(ctx: Context, target: string): Record<string, unknown> {
  return ctx.kind === undefined ? { target } : { target, kind: ctx.kind };
}

export function printJson(ctx: Context, value: unknown): void {
  ctx.io.stdout.write(`${JSON.stringify(value, null, 2)}\n`);
}

export function timeoutOf(ctx: Context): number {
  const text = ctx.parsed.values.get("--timeout");
  return text === undefined ? DEFAULT_TIMEOUT_MS : parseCrewDuration(text);
}

export function onInputOf(ctx: Context): "exit" | "wait" {
  const value = ctx.parsed.values.get("--on-input") ?? "exit";
  if (value !== "exit" && value !== "wait") throw new UsageError("--on-input is exit or wait.");
  return value;
}

export function onTimeoutOf(ctx: Context): "leave" | "stop" {
  const value = ctx.parsed.values.get("--on-timeout") ?? "leave";
  if (value !== "leave" && value !== "stop") throw new UsageError("--on-timeout is leave or stop.");
  return value;
}

/** A whole number flag in [min, max]. */
export function intFlag(ctx: Context, name: string, min: number, max: number): number | undefined {
  const text = ctx.parsed.values.get(name);
  if (text === undefined) return undefined;
  if (!/^\d+$/.test(text) || Number(text) < min || Number(text) > max) throw new UsageError(`${name} is a whole number from ${min} to ${max}.`);
  return Number(text);
}

/** A time in milliseconds since 1970, as `send` prints it. */
export function sinceFlag(ctx: Context): number | undefined {
  const text = ctx.parsed.values.get("--since");
  if (text === undefined) return undefined;
  if (!/^\d{1,16}$/.test(text)) throw new UsageError("--since is a time in milliseconds since 1970, as send prints it.");
  return Number(text);
}

/** Destructive verbs on several targets need --yes or --dry-run when nobody can be asked. */
export function requireYes(ctx: Context, what: string, count: number): void {
  if (ctx.parsed.bools.has("--yes") || ctx.parsed.bools.has("--dry-run")) return;
  if (count <= 1 && !ctx.parsed.bools.has("--all")) return;
  throw new UsageError(`${what} ${count === 1 ? "1 record" : `${count} records`}: add --yes to confirm, or --dry-run to see the list first.`);
}

/** A shell-safe spelling of an argument for the hints printed after a wait. */
export function shellArg(text: string): string {
  return /^[A-Za-z0-9_.@:/-]+$/.test(text) ? text : `'${text.replaceAll("'", "'\\''")}'`;
}

export async function readLimited(stream: Readable, limit: number, what: string): Promise<string> {
  const chunks: Buffer[] = [];
  let size = 0;
  for await (const chunk of stream) {
    const bytes = typeof chunk === "string" ? Buffer.from(chunk, "utf8") : (chunk as Buffer);
    size += bytes.length;
    if (size > limit) throw new UsageError(`${what} is larger than ${Math.round(limit / 1024)} KB.`);
    chunks.push(bytes);
  }
  return Buffer.concat(chunks).toString("utf8");
}

export async function readFileLimited(path: string, limit: number, what: string): Promise<string> {
  let size: number;
  try {
    size = (await stat(path)).size;
  } catch (error) {
    throw new UsageError(`cannot read ${path}: ${(error as NodeJS.ErrnoException).code ?? (error as Error).message}`);
  }
  if (size > limit) throw new UsageError(`${what} is larger than ${Math.round(limit / 1024)} KB.`);
  return readFile(path, "utf8");
}

/** The message of `send` and `run`: TEXT, `-` (stdin) or `--message-file`, exactly one. */
export async function messageText(ctx: Context): Promise<string> {
  const positional = ctx.parsed.args[1];
  const file = ctx.parsed.values.get("--message-file");
  if (positional !== undefined && file !== undefined) throw new UsageError("give the message as TEXT or --message-file, not both.");
  const limit = MAX_CONTROL_TEXT * 4;
  const text =
    file !== undefined
      ? await readFileLimited(resolve(ctx.cwd, file), limit, "The message file")
      : positional === "-"
        ? await readLimited(ctx.io.stdin, limit, "The message")
        : positional;
  if (text === undefined || text.trim() === "") throw new UsageError("write a message to send (TEXT, - for stdin, or --message-file FILE).");
  if (text.length > MAX_CONTROL_TEXT) throw new UsageError(`messages are at most ${MAX_CONTROL_TEXT.toLocaleString("en-US")} characters.`);
  return text;
}

/** Write `--out`, refusing to overwrite unless `--force`. */
export async function writeOut(ctx: Context, path: string, text: string, mode?: number): Promise<void> {
  try {
    await writeFile(path, text, { flag: ctx.parsed.bools.has("--force") ? "w" : "wx", ...(mode !== undefined ? { mode } : {}) });
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "EEXIST") throw new UsageError(`${path} already exists. Add --force to overwrite it.`);
    throw error;
  }
}

export function outPath(ctx: Context): string | undefined {
  const out = ctx.parsed.values.get("--out");
  if (out === undefined) return undefined;
  const path = resolve(ctx.cwd, out);
  if (existsSync(path) && !ctx.parsed.bools.has("--force")) throw new UsageError(`${path} already exists. Add --force to overwrite it.`);
  return path;
}

export function plural(count: number, word: string): string {
  return `${count} ${word}${count === 1 ? "" : "s"}`;
}

export function table(rows: string[][]): string[] {
  const widths: number[] = [];
  for (const row of rows) row.forEach((cell, i) => (widths[i] = Math.max(widths[i] ?? 0, cell.length)));
  return rows.map((row) => `  ${row.map((cell, i) => (i === row.length - 1 ? cell : cell.padEnd(widths[i]!))).join("  ")}`.trimEnd());
}

/**
 * Print a wait outcome: the reply on stdout, what happened on stderr. Applies --on-timeout stop
 * and --strict. Returns the exit code.
 */
export async function reportOutcome(ctx: Context, outcome: CrewWaitOutcome, timeoutMs: number): Promise<number> {
  const failedParts = (outcome.parts ?? []).filter((part) => part.status === "failed");
  const strictFail = ctx.parsed.bools.has("--strict") && failedParts.length > 0 && outcome.status === "complete";
  let stopped = false;
  if (outcome.status === "timeout" && onTimeoutOf(ctx) === "stop") {
    stopped = ((await call(ctx, "stop", { target: outcome.target.id, kind: outcome.target.kind })) as { stopped: boolean }).stopped;
  }
  const code = strictFail ? CREW_EXIT.failed : exitForStatus(outcome.status);
  if (ctx.json) {
    printJson(ctx, { ...outcome, ...(stopped ? { stopped } : {}), exitCode: code });
    return code;
  }
  const reply = outcome.turn?.reply ?? "";
  if (reply !== "") ctx.io.stdout.write(`${reply}\n`);
  const kindFlag = ctx.kind === undefined ? "" : ` --${ctx.kind}`;
  const target = shellArg(outcome.target.name);
  switch (outcome.status) {
    case "complete":
      if (strictFail) ctx.fail(`${failedParts.map((part) => part.agent).join(", ")} failed ${failedParts.length === 1 ? "its part" : "their parts"} of the job (--strict).`);
      break;
    case "needs_input":
      ctx.fail(describeWaitingInput(outcome));
      if (!ctx.quiet) {
        const next = outcome.approval !== undefined ? `exp-code crew wait${kindFlag} ${target} --run ${outcome.runId}` : `exp-code crew send${kindFlag} ${target} "your answer" --wait`;
        ctx.fail(`then run: ${next}`);
      }
      break;
    case "timeout":
      if (stopped) ctx.fail(`${outcome.target.name} was still working after ${formatCrewDuration(timeoutMs)}; stopped it (--on-timeout stop).`);
      else {
        ctx.fail(`${outcome.target.name} is still working after ${formatCrewDuration(timeoutMs)}.`);
        if (!ctx.quiet) ctx.fail(`keep waiting with: exp-code crew wait${kindFlag} ${target} --run ${outcome.runId}`);
      }
      break;
    default:
      ctx.fail(describeRunEnding(outcome) ?? `${outcome.target.name}'s run ended: ${outcome.status}.`);
  }
  return code;
}
