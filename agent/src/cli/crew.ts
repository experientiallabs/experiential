/**
 * `exp-code crew`: drive the running Crew desktop app from scripts and CI.
 *
 * Every verb is one or two requests on the app's local control socket (crew-client.ts). Nothing
 * here starts the app or keeps state; a run started from here keeps going in the app when the
 * command is interrupted. Exit codes are stable so scripts can branch on them (see {@link CREW_EXIT}).
 */

import { readFile, stat, writeFile } from "node:fs/promises";
import { existsSync } from "node:fs";
import { resolve } from "node:path";
import type { Readable } from "node:stream";
import {
  type CrewApplyResult,
  CrewControlClient,
  CrewControlError,
  type CrewErrorCode,
  type CrewHealth,
  type CrewList,
  type CrewMessages,
  type CrewModels,
  type CrewTurnSummary,
  type CrewWaitOutcome,
  type CrewWaitStatus,
  describeRunEnding,
  describeWaitingInput,
  MAX_CONTROL_TEXT,
  MAX_WAIT_MS,
  resolveCrewDataDir
} from "./crew-client.js";
import { runCrewMcpServer } from "./crew-mcp.js";

/** The exit codes of `exp-code crew`. */
export const CREW_EXIT = {
  ok: 0,
  /** The run failed, was stopped or hit its limit, or the app failed the request. */
  failed: 1,
  usage: 2,
  /** A tool approval or a question waits for the user. */
  needsInput: 3,
  timeout: 4,
  /** The app is not running, refused the token, or is signed out. */
  unavailable: 5,
  /** The bot or channel is already working; also `apply --check` when something would change. */
  busy: 6,
  interrupted: 130
} as const;

const DEFAULT_TIMEOUT_MS = 10 * 60 * 1000;
/** How long past the app's own timeout the client waits for an answer before giving up. */
const CLIENT_GRACE_MS = 30_000;
const MAX_APPLY_BYTES = 1024 * 1024;

/** Where the command reads and writes; tests pass their own. */
export interface CrewIo {
  stdout: { write(text: string): unknown };
  stderr: { write(text: string): unknown };
  stdin: Readable;
  /** Aborts the command (exit 130). Without one, SIGINT does. */
  signal?: AbortSignal;
  /** Resolves relative `--out`, `--message-file` and apply paths. */
  cwd?: string;
}

// ---------------------------------------------------------------------------
// Arguments
// ---------------------------------------------------------------------------

interface VerbSpec {
  usage: string;
  summary: string;
  details?: string;
  bools?: readonly string[];
  values?: readonly string[];
  minArgs: number;
  maxArgs: number;
}

const WAIT_FLAGS = "  --timeout DUR       How long to wait (90s, 10m, 1h; a plain number is seconds). Default 10m, at most 1h.\n" +
  "  --on-input MODE     exit (default): return when a tool approval or a question waits for you. wait: keep waiting.\n";

const VERBS: Record<string, VerbSpec> = {
  status: { usage: "status", summary: "Show whether the app is running and signed in, and how many bots and channels it has.", minArgs: 0, maxArgs: 0 },
  list: { usage: "list", summary: "List the bots, then the channels.", minArgs: 0, maxArgs: 0 },
  models: { usage: "models", summary: "List the models bots can use.", minArgs: 0, maxArgs: 0 },
  messages: {
    usage: "messages TARGET [--limit N]",
    summary: "Show the latest turns of a bot's or channel's conversation.",
    details: "  --limit N           How many turns (default 20, at most 100).\n",
    values: ["--limit"],
    minArgs: 1,
    maxArgs: 1
  },
  send: {
    usage: "send TARGET [TEXT | --message-file FILE | -] [--wait] [--timeout DUR] [--on-input exit|wait]",
    summary: "Send a message. Without --wait it prints the run id and returns at once.",
    details: "  TEXT | -            The message, or - to read it from stdin.\n  --message-file FILE Read the message from a file.\n  --wait              Wait for the reply and print it.\n" + WAIT_FLAGS,
    bools: ["--wait"],
    values: ["--message-file", "--timeout", "--on-input"],
    minArgs: 1,
    maxArgs: 2
  },
  wait: {
    usage: "wait TARGET [--run ID] [--timeout DUR] [--on-input exit|wait]",
    summary: "Wait for a run to end (the latest one unless --run names it) and print the reply.",
    details: "  --run ID            The run to wait for.\n" + WAIT_FLAGS,
    values: ["--run", "--timeout", "--on-input"],
    minArgs: 1,
    maxArgs: 1
  },
  run: {
    usage: "run TARGET TEXT [--timeout DUR] [--out FILE] [--force]",
    summary: "Send a message, wait for the reply and print it. --out also saves the conversation as Markdown.",
    details: "  TEXT | -            The message, or - to read it from stdin.\n  --message-file FILE Read the message from a file.\n  --out FILE          Write the conversation transcript after the run ends.\n  --force             Overwrite FILE.\n" + WAIT_FLAGS,
    bools: ["--force"],
    values: ["--message-file", "--timeout", "--on-input", "--out"],
    minArgs: 1,
    maxArgs: 2
  },
  stop: { usage: "stop TARGET", summary: "Stop what a bot or channel is doing.", minArgs: 1, maxArgs: 1 },
  export: {
    usage: "export [TARGET] [--team] [--name NAME] [--out FILE] [--force]",
    summary: "Print a Crew file (Markdown) for a bot, a channel, or the whole team. Credentials are removed.",
    details: "  --team              Export the whole team (the default without TARGET).\n  --name NAME         The team's name in the file.\n  --out FILE          Write the file instead of printing it.\n  --force             Overwrite FILE.\n",
    bools: ["--team", "--force"],
    values: ["--name", "--out"],
    minArgs: 0,
    maxArgs: 1
  },
  transcript: {
    usage: "transcript TARGET [--out FILE] [--force]",
    summary: "Print a bot's or channel's conversation as Markdown.",
    details: "  --out FILE          Write the transcript instead of printing it.\n  --force             Overwrite FILE.\n",
    bools: ["--force"],
    values: ["--out"],
    minArgs: 1,
    maxArgs: 1
  },
  apply: {
    usage: "apply FILE|- [--dry-run] [--check] [--enable-skills]",
    summary: "Apply a Crew file: update the bots and channels it names and add the rest.",
    details:
      "  --dry-run           Show the plan and change nothing.\n  --check             Like --dry-run, but exit 6 when anything would change (for CI drift checks).\n" +
      "  --enable-skills     Turn on the skills the file brings (otherwise they wait for you in the app).\n",
    bools: ["--dry-run", "--check", "--enable-skills"],
    minArgs: 1,
    maxArgs: 1
  },
  mcp: { usage: "mcp", summary: "Run an MCP server on stdio that lets another agent talk to your Crew.", minArgs: 0, maxArgs: 0 },
  help: { usage: "help [VERB]", summary: "Show this help, or a verb's.", minArgs: 0, maxArgs: 1 }
};

const GLOBAL_FLAGS =
  "Every verb takes:\n" +
  "  --data-dir DIR      The Crew app's profile (default: EXP_CODE_DESKTOP_DATA, else the app's own).\n" +
  "  --json              Print the app's answer as JSON.\n" +
  "  --quiet             Print only what matters.\n" +
  "  --bot, --channel    Say whether TARGET is a bot or a channel when a name is both.\n";

/** The help of `exp-code crew`, or of one verb. */
export function crewHelp(verb?: string): string {
  const spec = verb === undefined ? undefined : VERBS[verb];
  if (spec !== undefined) return `Usage: exp-code crew ${spec.usage}\n\n${spec.summary}\n${spec.details !== undefined ? `\n${spec.details}` : ""}\n${GLOBAL_FLAGS}`;
  const width = Math.max(...Object.keys(VERBS).map((name) => name.length));
  const lines = Object.entries(VERBS).map(([name, entry]) => `  ${name.padEnd(width)}  ${entry.summary}`);
  return (
    "Usage: exp-code crew VERB [ARGS]\n\n" +
    "Drive the Crew desktop app from scripts. The app must be running (EXP_CODE_DESKTOP_VARIANT=crew).\n" +
    "TARGET is a bot or channel name, id or slug.\n\n" +
    `${lines.join("\n")}\n\n${GLOBAL_FLAGS}\n` +
    "Exit codes: 0 done, 1 the run failed or was stopped, 2 usage, 3 waits for your input, 4 timed out,\n" +
    "5 app not running, refused or signed out, 6 busy (apply --check: something would change), 130 interrupted.\n"
  );
}

class UsageError extends Error {}

interface ParsedArgs {
  verb: string;
  args: string[];
  bools: Set<string>;
  values: Map<string, string>;
  help: boolean;
}

/** Split the arguments after `crew` into a verb, its positional arguments and its flags. */
export function parseCrewArgs(argv: readonly string[]): ParsedArgs {
  const verb = argv[0] === undefined || argv[0] === "-h" || argv[0] === "--help" ? "help" : argv[0];
  const spec = VERBS[verb];
  if (spec === undefined) throw new UsageError(`unknown verb "${verb}". Run exp-code crew help.`);
  const bools = new Set<string>();
  const values = new Map<string, string>();
  const args: string[] = [];
  let help = argv[0] === "-h" || argv[0] === "--help";
  const allowedBools = new Set(["--json", "--quiet", "--bot", "--channel", ...(spec.bools ?? [])]);
  const allowedValues = new Set(["--data-dir", ...(spec.values ?? [])]);
  let flagsDone = false;
  for (let i = verb === argv[0] ? 1 : 0; i < argv.length; i++) {
    const arg = argv[i]!;
    if (flagsDone || arg === "-" || !arg.startsWith("-")) {
      args.push(arg);
      continue;
    }
    if (arg === "--") {
      flagsDone = true;
      continue;
    }
    if (arg === "-h" || arg === "--help") {
      help = true;
      continue;
    }
    const eq = arg.indexOf("=");
    const name = eq > 0 ? arg.slice(0, eq) : arg;
    if (allowedBools.has(name)) {
      if (eq > 0) throw new UsageError(`${name} takes no value.`);
      bools.add(name);
    } else if (allowedValues.has(name)) {
      const value = eq > 0 ? arg.slice(eq + 1) : argv[++i];
      if (value === undefined || value === "") throw new UsageError(`${name} needs a value.`);
      values.set(name, value);
    } else {
      throw new UsageError(`${verb} has no option ${name}. Run exp-code crew help ${verb}.`);
    }
  }
  if (bools.has("--bot") && bools.has("--channel")) throw new UsageError("use --bot or --channel, not both.");
  if (!help && verb !== "help" && (args.length < spec.minArgs || args.length > spec.maxArgs)) {
    throw new UsageError(`usage: exp-code crew ${spec.usage}`);
  }
  return { verb, args, bools, values, help };
}

/** A duration in milliseconds: `90s`, `10m`, `1h`, or a plain number of seconds. At most 1h. */
export function parseCrewDuration(text: string): number {
  const match = /^(\d+(?:\.\d+)?)(s|m|h)?$/.exec(text.trim().toLowerCase());
  if (match === null) throw new UsageError(`"${text}" is not a duration. Use 90s, 10m or 1h.`);
  const unit = match[2] === "h" ? 3_600_000 : match[2] === "m" ? 60_000 : 1000;
  const ms = Math.round(Number(match[1]) * unit);
  if (ms <= 0) throw new UsageError("The timeout must be more than zero.");
  if (ms > MAX_WAIT_MS) throw new UsageError("The timeout is at most 1h.");
  return ms;
}

/** A duration in words for messages: "90s", "10m", "1h". */
export function formatCrewDuration(ms: number): string {
  if (ms % 3_600_000 === 0) return `${ms / 3_600_000}h`;
  if (ms % 60_000 === 0) return `${ms / 60_000}m`;
  return `${Math.round(ms / 1000)}s`;
}

// ---------------------------------------------------------------------------
// Exit codes
// ---------------------------------------------------------------------------

/** The exit code of a wait outcome. */
export function exitForStatus(status: CrewWaitStatus): number {
  switch (status) {
    case "complete":
      return CREW_EXIT.ok;
    case "needs_input":
      return CREW_EXIT.needsInput;
    case "timeout":
      return CREW_EXIT.timeout;
    case "aborted":
    case "limit":
    case "error":
    case "interrupted":
      return CREW_EXIT.failed;
  }
}

/** The exit code of a refused or failed request. */
export function exitForError(code: CrewErrorCode): number {
  switch (code) {
    case "invalid":
    case "not_found":
      return CREW_EXIT.usage;
    case "unauthorized":
    case "unavailable":
    case "not_running":
    case "closed":
      return CREW_EXIT.unavailable;
    case "busy":
      return CREW_EXIT.busy;
    case "needs_input":
      return CREW_EXIT.needsInput;
    case "timeout":
      return CREW_EXIT.timeout;
    case "aborted":
      return CREW_EXIT.interrupted;
    case "failed":
      return CREW_EXIT.failed;
  }
}

// ---------------------------------------------------------------------------
// The command
// ---------------------------------------------------------------------------

/** Run `exp-code crew ARGS` and return its exit code. */
export async function runCrewCommand(argv: string[], env: NodeJS.ProcessEnv = process.env, io?: CrewIo): Promise<number> {
  const out = io ?? { stdout: process.stdout, stderr: process.stderr, stdin: process.stdin };
  const fail = (message: string): void => {
    out.stderr.write(`exp-code crew: ${message}\n`);
  };
  let parsed: ParsedArgs;
  try {
    parsed = parseCrewArgs(argv);
  } catch (error) {
    if (!(error instanceof UsageError)) throw error;
    fail(error.message);
    return CREW_EXIT.usage;
  }
  if (parsed.verb === "help" || parsed.help) {
    const topic = parsed.verb === "help" ? parsed.args[0] : parsed.verb;
    if (topic !== undefined && VERBS[topic] === undefined) {
      fail(`unknown verb "${topic}". Run exp-code crew help.`);
      return CREW_EXIT.usage;
    }
    out.stdout.write(crewHelp(topic));
    return CREW_EXIT.ok;
  }

  const controller = new AbortController();
  const onSigint = (): void => controller.abort();
  const external = io?.signal;
  if (external !== undefined) {
    if (external.aborted) controller.abort();
    else external.addEventListener("abort", onSigint, { once: true });
  } else process.on("SIGINT", onSigint);
  const context: Context = {
    parsed,
    io: out,
    cwd: io?.cwd ?? process.cwd(),
    dataDir: resolveCrewDataDir(parsed.values.get("--data-dir"), env),
    env,
    signal: controller.signal,
    json: parsed.bools.has("--json"),
    quiet: parsed.bools.has("--quiet"),
    kind: parsed.bools.has("--bot") ? "bot" : parsed.bools.has("--channel") ? "channel" : undefined,
    fail
  };
  try {
    return await VERB_ACTIONS[parsed.verb]!(context);
  } catch (error) {
    if (controller.signal.aborted) {
      if (!context.quiet) fail("interrupted. Anything the app was doing keeps going there.");
      return CREW_EXIT.interrupted;
    }
    if (error instanceof UsageError) {
      fail(error.message);
      return CREW_EXIT.usage;
    }
    if (error instanceof CrewControlError) {
      fail(error.message);
      return exitForError(error.code);
    }
    fail((error as Error).message);
    return CREW_EXIT.failed;
  } finally {
    if (external !== undefined) external.removeEventListener("abort", onSigint);
    else process.removeListener("SIGINT", onSigint);
  }
}

interface Context {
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

/** One request on a fresh connection; the connection closes after it. */
async function call(ctx: Context, method: string, params: Record<string, unknown> = {}, waitMs?: number): Promise<unknown> {
  const client = await CrewControlClient.open(ctx.dataDir);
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

function targetParams(ctx: Context, target: string): Record<string, unknown> {
  return ctx.kind === undefined ? { target } : { target, kind: ctx.kind };
}

function printJson(ctx: Context, value: unknown): void {
  ctx.io.stdout.write(`${JSON.stringify(value, null, 2)}\n`);
}

function timeoutOf(ctx: Context): number {
  const text = ctx.parsed.values.get("--timeout");
  return text === undefined ? DEFAULT_TIMEOUT_MS : parseCrewDuration(text);
}

function onInputOf(ctx: Context): "exit" | "wait" {
  const value = ctx.parsed.values.get("--on-input") ?? "exit";
  if (value !== "exit" && value !== "wait") throw new UsageError("--on-input is exit or wait.");
  return value;
}

/** A shell-safe spelling of an argument for the hints printed after a wait. */
function shellArg(text: string): string {
  return /^[A-Za-z0-9_.@:/-]+$/.test(text) ? text : `'${text.replaceAll("'", "'\\''")}'`;
}

async function readLimited(stream: Readable, limit: number, what: string): Promise<string> {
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

async function readFileLimited(path: string, limit: number, what: string): Promise<string> {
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
async function messageText(ctx: Context): Promise<string> {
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
async function writeOut(ctx: Context, path: string, text: string): Promise<void> {
  try {
    await writeFile(path, text, { flag: ctx.parsed.bools.has("--force") ? "w" : "wx" });
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "EEXIST") throw new UsageError(`${path} already exists. Add --force to overwrite it.`);
    throw error;
  }
}

function outPath(ctx: Context): string | undefined {
  const out = ctx.parsed.values.get("--out");
  if (out === undefined) return undefined;
  const path = resolve(ctx.cwd, out);
  if (existsSync(path) && !ctx.parsed.bools.has("--force")) throw new UsageError(`${path} already exists. Add --force to overwrite it.`);
  return path;
}

/** Print a wait outcome: the reply on stdout, what happened on stderr. Returns the exit code. */
function reportOutcome(ctx: Context, outcome: CrewWaitOutcome, timeoutMs: number): number {
  if (ctx.json) {
    printJson(ctx, outcome);
    return exitForStatus(outcome.status);
  }
  const reply = outcome.turn?.reply ?? "";
  if (reply !== "") ctx.io.stdout.write(`${reply}\n`);
  const kindFlag = ctx.kind === undefined ? "" : ` --${ctx.kind}`;
  const target = shellArg(outcome.target.name);
  switch (outcome.status) {
    case "complete":
      break;
    case "needs_input":
      ctx.fail(describeWaitingInput(outcome));
      if (!ctx.quiet) {
        const next = outcome.approval !== undefined ? `exp-code crew wait${kindFlag} ${target} --run ${outcome.runId}` : `exp-code crew send${kindFlag} ${target} "your answer" --wait`;
        ctx.fail(`then run: ${next}`);
      }
      break;
    case "timeout":
      ctx.fail(`${outcome.target.name} is still working after ${formatCrewDuration(timeoutMs)}.`);
      if (!ctx.quiet) ctx.fail(`keep waiting with: exp-code crew wait${kindFlag} ${target} --run ${outcome.runId}`);
      break;
    default:
      ctx.fail(describeRunEnding(outcome) ?? `${outcome.target.name}'s run ended: ${outcome.status}.`);
  }
  return exitForStatus(outcome.status);
}

// ---------------------------------------------------------------------------
// Verbs
// ---------------------------------------------------------------------------

function table(rows: string[][]): string[] {
  const widths: number[] = [];
  for (const row of rows) row.forEach((cell, i) => (widths[i] = Math.max(widths[i] ?? 0, cell.length)));
  return rows.map((row) => `  ${row.map((cell, i) => (i === row.length - 1 ? cell : cell.padEnd(widths[i]!))).join("  ")}`.trimEnd());
}

function localTime(at: number | null): string {
  if (at === null) return "";
  const date = new Date(at);
  const pad = (value: number): string => String(value).padStart(2, "0");
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())} ${pad(date.getHours())}:${pad(date.getMinutes())}`;
}

function plural(count: number, word: string): string {
  return `${count} ${word}${count === 1 ? "" : "s"}`;
}

function renderTurn(turn: CrewTurnSummary & { from: string }): string {
  const lines = [`You${turn.at !== null ? `, ${localTime(turn.at)}` : ""}:`, turn.prompt.trim(), "", `${turn.from}:`];
  if (turn.reply !== "") lines.push(turn.reply);
  if (turn.question !== undefined) lines.push(`Question: ${turn.question.text}`, ...turn.question.options.map((option) => `  - ${option}`));
  const notes: string[] = [];
  if (turn.tools.length > 0) notes.push(`used ${[...new Set(turn.tools)].join(", ")}`);
  if (turn.status !== "complete") notes.push(turn.status);
  if (turn.error !== undefined) notes.push(`error: ${turn.error}`);
  if (notes.length > 0) lines.push(`(${notes.join("; ")})`);
  return lines.join("\n");
}

const VERB_ACTIONS: Record<string, (ctx: Context) => Promise<number>> = {
  async status(ctx) {
    const health = (await call(ctx, "health")) as CrewHealth;
    if (ctx.json) printJson(ctx, health);
    else {
      ctx.io.stdout.write(`Crew app ${health.version} is running.\n`);
      if (!ctx.quiet) {
        ctx.io.stdout.write(health.signedIn ? `Signed in, ${plural(health.models, "model")}.\n` : "Signed out. Sign in in the Crew app.\n");
        ctx.io.stdout.write(`${plural(health.bots, "bot")}, ${plural(health.channels, "channel")}, ${health.running} running.\n`);
      }
    }
    if (!health.signedIn && !ctx.json) ctx.fail("the Crew app is signed out.");
    return health.signedIn ? CREW_EXIT.ok : CREW_EXIT.unavailable;
  },

  async list(ctx) {
    const list = (await call(ctx, "list")) as CrewList;
    if (ctx.json) {
      printJson(ctx, list);
      return CREW_EXIT.ok;
    }
    const state = (working: boolean, unread: number, hidden?: boolean): string =>
      [working ? "working" : "idle", ...(unread > 0 ? [`${unread} unread`] : []), ...(hidden === true ? ["hidden"] : [])].join(", ");
    const bots = table(list.bots.map((bot) => [bot.name, bot.role, bot.model, state(bot.working, bot.unread, bot.hidden)]));
    const channels = table(list.channels.map((channel) => [`#${channel.name}`, `lead ${channel.lead}`, `members ${channel.members.join(", ")}`, state(channel.working, channel.unread)]));
    const lines = ctx.quiet
      ? [...list.bots.map((bot) => bot.name), ...list.channels.map((channel) => `#${channel.name}`)]
      : ["Bots", ...(bots.length > 0 ? bots : ["  (none)"]), "Channels", ...(channels.length > 0 ? channels : ["  (none)"])];
    if (lines.length > 0) ctx.io.stdout.write(`${lines.join("\n")}\n`);
    return CREW_EXIT.ok;
  },

  async models(ctx) {
    const models = (await call(ctx, "models")) as CrewModels;
    if (ctx.json) printJson(ctx, models);
    else {
      const lines = models.map((model) =>
        ctx.quiet ? model.id : `${model.id}${model.name !== undefined && model.name !== model.id ? `  ${model.name}` : ""}${model.resolvesTo !== undefined ? `  (resolves to ${model.resolvesTo})` : ""}`
      );
      if (lines.length > 0) ctx.io.stdout.write(`${lines.join("\n")}\n`);
    }
    return CREW_EXIT.ok;
  },

  async messages(ctx) {
    const limitText = ctx.parsed.values.get("--limit");
    const params = targetParams(ctx, ctx.parsed.args[0]!);
    if (limitText !== undefined) {
      if (!/^\d+$/.test(limitText) || Number(limitText) < 1) throw new UsageError("--limit is a whole number of turns.");
      params.limit = Number(limitText);
    }
    const messages = (await call(ctx, "messages", params)) as CrewMessages;
    if (ctx.json) printJson(ctx, messages);
    else if (messages.messages.length === 0) {
      if (!ctx.quiet) ctx.io.stdout.write(`${messages.target.name} has no messages yet.\n`);
    } else ctx.io.stdout.write(`${messages.messages.map(renderTurn).join("\n\n")}\n`);
    return CREW_EXIT.ok;
  },

  async send(ctx) {
    const text = await messageText(ctx);
    const wait = ctx.parsed.bools.has("--wait");
    const timeoutMs = timeoutOf(ctx);
    const onInput = onInputOf(ctx);
    const params = { ...targetParams(ctx, ctx.parsed.args[0]!), text, ...(wait ? { wait: true, timeoutMs, onInput } : {}) };
    const result = await call(ctx, "send", params, wait ? timeoutMs : undefined);
    if (wait) return reportOutcome(ctx, result as CrewWaitOutcome, timeoutMs);
    const started = result as { target: { name: string }; runId: string };
    if (ctx.json) printJson(ctx, started);
    else if (ctx.quiet) ctx.io.stdout.write(`${started.runId}\n`);
    else ctx.io.stdout.write(`Sent to ${started.target.name}. Run ${started.runId}.\n`);
    return CREW_EXIT.ok;
  },

  async wait(ctx) {
    const timeoutMs = timeoutOf(ctx);
    const run = ctx.parsed.values.get("--run");
    const params = { ...targetParams(ctx, ctx.parsed.args[0]!), timeoutMs, onInput: onInputOf(ctx), ...(run !== undefined ? { runId: run } : {}) };
    return reportOutcome(ctx, (await call(ctx, "wait", params, timeoutMs)) as CrewWaitOutcome, timeoutMs);
  },

  async run(ctx) {
    const path = outPath(ctx);
    const text = await messageText(ctx);
    const timeoutMs = timeoutOf(ctx);
    const params = { ...targetParams(ctx, ctx.parsed.args[0]!), text, wait: true, timeoutMs, onInput: onInputOf(ctx) };
    const outcome = (await call(ctx, "send", params, timeoutMs)) as CrewWaitOutcome;
    const code = reportOutcome(ctx, outcome, timeoutMs);
    if (path !== undefined) {
      const transcript = (await call(ctx, "transcript", { target: outcome.target.id, kind: outcome.target.kind })) as { markdown: string };
      await writeOut(ctx, path, transcript.markdown);
      if (!ctx.quiet && !ctx.json) ctx.io.stderr.write(`exp-code crew: wrote ${path}\n`);
    }
    return code;
  },

  async stop(ctx) {
    const result = (await call(ctx, "stop", targetParams(ctx, ctx.parsed.args[0]!))) as { target: { name: string }; stopped: boolean };
    if (ctx.json) printJson(ctx, result);
    else if (!ctx.quiet) ctx.io.stdout.write(result.stopped ? `Stopped ${result.target.name}.\n` : `${result.target.name} was not working.\n`);
    return CREW_EXIT.ok;
  },

  async export(ctx) {
    const target = ctx.parsed.args[0];
    const team = ctx.parsed.bools.has("--team") || target === undefined;
    if (ctx.parsed.bools.has("--team") && target !== undefined) throw new UsageError("export a TARGET or --team, not both.");
    const name = ctx.parsed.values.get("--name");
    if (name !== undefined && !team) throw new UsageError("--name names a team export.");
    const path = outPath(ctx);
    const params = team ? { kind: "team", ...(name !== undefined ? { name } : {}) } : targetParams(ctx, target!);
    const result = (await call(ctx, "export", params)) as { markdown: string; fileName: string; removedSecrets: number };
    return finishDocument(ctx, path, result, result.removedSecrets);
  },

  async transcript(ctx) {
    const path = outPath(ctx);
    const result = (await call(ctx, "transcript", targetParams(ctx, ctx.parsed.args[0]!))) as { markdown: string; fileName: string };
    return finishDocument(ctx, path, result, 0);
  },

  async apply(ctx) {
    const source = ctx.parsed.args[0]!;
    const markdown = source === "-" ? await readLimited(ctx.io.stdin, MAX_APPLY_BYTES, "The Crew file") : await readFileLimited(resolve(ctx.cwd, source), MAX_APPLY_BYTES, "The Crew file");
    const check = ctx.parsed.bools.has("--check");
    const dryRun = check || ctx.parsed.bools.has("--dry-run");
    const answer = (await call(ctx, "apply", { markdown, dryRun, enableSkills: ctx.parsed.bools.has("--enable-skills") })) as CrewApplyResult;
    const items = [...answer.plan.bots.map((item) => ({ kind: "bot", item })), ...answer.plan.channels.map((item) => ({ kind: "channel", item }))];
    const changes = items.filter(({ item }) => item.action !== "unchanged").length;
    if (ctx.json) printJson(ctx, answer);
    else if (!ctx.quiet || !check) {
      const lines: string[] = [];
      for (const { kind, item } of items) {
        if (ctx.quiet && item.action === "unchanged") continue;
        lines.push(item.action === "rename" ? `rename ${kind} ${item.source} as ${item.name}` : `${item.action} ${kind} ${item.name}`);
        if (item.modelNote !== undefined && item.modelNote !== "") lines.push(`  note: ${item.modelNote}`);
      }
      if (lines.length > 0) ctx.io.stdout.write(`${lines.join("\n")}\n`);
      if (!ctx.quiet) {
        if (dryRun) ctx.io.stdout.write(changes === 0 ? "No changes.\n" : `${plural(changes, "change")} would apply.\n`);
        else if (answer.result !== undefined) {
          const result = answer.result;
          ctx.io.stdout.write(`Applied: ${result.bots.length + result.channels.length} added, ${result.updated} updated.\n`);
          if (result.pendingSkills > 0) ctx.io.stdout.write(`${plural(result.pendingSkills, "skill")} wait for you to turn them on in the app (or apply again with --enable-skills).\n`);
        }
      }
    }
    return check && changes > 0 ? CREW_EXIT.busy : CREW_EXIT.ok;
  },

  async mcp(ctx) {
    await runCrewMcpServer({ dataDir: ctx.dataDir, env: ctx.env, input: ctx.io.stdin, output: ctx.io.stdout, signal: ctx.signal });
    return ctx.signal.aborted ? CREW_EXIT.interrupted : CREW_EXIT.ok;
  }
};

async function finishDocument(ctx: Context, path: string | undefined, result: { markdown: string; fileName: string }, removedSecrets: number): Promise<number> {
  if (path !== undefined) {
    await writeOut(ctx, path, result.markdown);
    if (ctx.json) printJson(ctx, { ...result, path });
    else if (!ctx.quiet) ctx.io.stdout.write(`Wrote ${path}.\n`);
  } else if (ctx.json) printJson(ctx, result);
  else ctx.io.stdout.write(result.markdown.endsWith("\n") ? result.markdown : `${result.markdown}\n`);
  if (removedSecrets > 0 && !ctx.quiet && !ctx.json) ctx.fail(`removed ${plural(removedSecrets, "credential")} from the file.`);
  return CREW_EXIT.ok;
}
