/**
 * The command line of `exp-code crew`: verbs, flags, help, durations and exit codes.
 */

import { MAX_WAIT_MS, type CrewErrorCode, type CrewWaitStatus } from "./crew-client.js";

/** The exit codes of `exp-code crew`. */
export const CREW_EXIT = {
  ok: 0,
  /** The run failed, was stopped or hit its limit, a teammate failed under --strict, or the app failed the request. */
  failed: 1,
  /** A bad command line or file, or a script left out --yes. */
  usage: 2,
  /** A tool approval or a question waits for the user. */
  needsInput: 3,
  /** No key, or the app no longer knows it (log in again); for run and wait also a timeout. */
  timeout: 4,
  /** Not allowed (a read key, a bot's shell, a paused bot), the app is not running, or it is too old or new. */
  unavailable: 5,
  /** The bot or channel is already working; also `apply --check` when something would change. */
  busy: 6,
  /** No such bot, channel, run, key or backup. */
  notFound: 7,
  /** `doctor --data` found a problem it could not repair. */
  dataProblem: 8,
  interrupted: 130
} as const;

export interface VerbSpec {
  usage: string;
  summary: string;
  details?: string;
  bools?: readonly string[];
  values?: readonly string[];
  minArgs: number;
  maxArgs: number;
  /** Changes or deletes several records: a script must pass --yes (or --dry-run). */
  careful?: boolean;
}

const WAIT_FLAGS =
  "  --timeout DUR       How long to wait (90s, 10m, 1h; a plain number is seconds). Default 10m, at most 1h.\n" +
  "  --on-input MODE     exit (default): return when a tool approval or a question waits for you. wait: keep waiting.\n" +
  "  --on-timeout MODE   leave (default): the run keeps going. stop: stop it.\n" +
  "  --strict            Exit 1 when a teammate's part of the job failed.\n";
const MESSAGE_FLAGS = "  TEXT | -            The message, or - to read it from stdin.\n  --message-file FILE Read the message from a file.\n  --send-id ID        Send at most once: a retry with the same id returns the first run (8 to 80 characters).\n";
const TASK_FLAGS = "  --task new|current|ID  A bot's conversation: new starts one, current is the one used last, ID one from threads.\n  --title TEXT        Name that conversation.\n";
const SELECT_FLAGS = "  --all               Every bot (or channel).\n  --team CHANNEL      A team: the channel's lead and members (or, for channels, that channel).\n  --yes, -y           Confirm changing several at once (required when stdin is not a terminal).\n  --dry-run           Show what would change; change nothing.\n";

export const VERBS: Record<string, VerbSpec> = {
  status: { usage: "status", summary: "Show each bot and channel: working, waiting on you, paused, failed or idle.", minArgs: 0, maxArgs: 0 },
  list: { usage: "list", summary: "List the bots, then the channels.", minArgs: 0, maxArgs: 0 },
  "bots list": { usage: "bots [list]", summary: "List the bots.", minArgs: 0, maxArgs: 0 },
  "bots get": { usage: "bots get BOT", summary: "Show one bot: role, model, state, channels and conversations.", minArgs: 1, maxArgs: 1 },
  "bots delete": { usage: "bots delete BOT... [--yes] [--dry-run]", summary: "Delete bots with their conversations. Refuses a working bot or a channel's lead.", bools: ["--yes", "-y", "--dry-run"], minArgs: 1, maxArgs: 100, careful: true },
  "bots pause": { usage: "bots pause BOT... | --all | --team CHANNEL [--yes] [--dry-run]", summary: "Pause bots: nothing new starts until you resume them. Work already running keeps going.", details: SELECT_FLAGS, values: ["--team"], bools: ["--all", "--yes", "-y", "--dry-run"], minArgs: 0, maxArgs: 100, careful: true },
  "bots resume": { usage: "bots resume BOT... | --all | --team CHANNEL [--dry-run]", summary: "Resume paused bots.", details: SELECT_FLAGS, values: ["--team"], bools: ["--all", "--yes", "-y", "--dry-run"], minArgs: 0, maxArgs: 100 },
  "bots allow-control": { usage: "bots allow-control BOT", summary: "Let a bot use exp-code crew from its own runs. The app still asks you once per run.", minArgs: 1, maxArgs: 1 },
  "bots deny-control": { usage: "bots deny-control BOT", summary: "Stop a bot from using exp-code crew.", minArgs: 1, maxArgs: 1 },
  "channels list": { usage: "channels [list]", summary: "List the channels: members, lead and state.", minArgs: 0, maxArgs: 0 },
  "channels delete": { usage: "channels delete CHANNEL... [--yes] [--dry-run]", summary: "Delete channels. Their bots and the bots' own conversations stay.", bools: ["--yes", "-y", "--dry-run"], minArgs: 1, maxArgs: 100, careful: true },
  "channels pause": { usage: "channels pause CHANNEL... | --all | --team CHANNEL [--yes] [--dry-run]", summary: "Pause channels.", details: SELECT_FLAGS, values: ["--team"], bools: ["--all", "--yes", "-y", "--dry-run"], minArgs: 0, maxArgs: 100, careful: true },
  "channels resume": { usage: "channels resume CHANNEL... | --all | --team CHANNEL [--dry-run]", summary: "Resume paused channels.", details: SELECT_FLAGS, values: ["--team"], bools: ["--all", "--yes", "-y", "--dry-run"], minArgs: 0, maxArgs: 100 },
  "new-bot": {
    usage: "new-bot NAME [--role TEXT] [--personality TEXT | --personality-file FILE] [--model MODEL] [--effort EFFORT] [--color COLOR] [--dry-run]",
    summary: "Create a bot. Without --model it gets the first model in your catalog.",
    details: "  --effort EFFORT     How hard it thinks: default, or none, minimal, low, medium, high, xhigh, max, persistent.\n",
    bools: ["--dry-run"],
    values: ["--role", "--personality", "--personality-file", "--model", "--color", "--effort"],
    minArgs: 1,
    maxArgs: 1
  },
  "new-channel": {
    usage: "new-channel NAME --members BOT,BOT [--lead BOT] [--responder lead|mentioned|auto] [--dry-run]",
    summary: "Create a channel from bots, named by name or id. The lead is the first member unless --lead names one.",
    bools: ["--dry-run"],
    values: ["--members", "--lead", "--responder", "--instructions"],
    minArgs: 1,
    maxArgs: 1
  },
  "set-model": { usage: "set-model BOT [--model MODEL] [--effort EFFORT] [--dry-run]", summary: "Change a bot's model (checked against your catalog) or how hard it thinks (--effort default|low|...). Refused while the bot works.", bools: ["--dry-run"], values: ["--model", "--effort"], minArgs: 1, maxArgs: 1 },
  models: { usage: "models", summary: "List the models bots can use.", minArgs: 0, maxArgs: 0 },
  messages: {
    usage: "messages TARGET [--limit N]",
    summary: "Show the latest turns of a bot's or channel's conversation.",
    details: "  --limit N           How many turns (default 30, at most 200).\n",
    values: ["--limit"],
    minArgs: 1,
    maxArgs: 1
  },
  threads: { usage: "threads TARGET", summary: "List a bot's conversations (its main one first, then its threads) or a channel's.", minArgs: 1, maxArgs: 1 },
  "threads archive": { usage: "threads archive BOT THREAD", summary: "Put one of a bot's threads aside (never its main conversation).", minArgs: 2, maxArgs: 2 },
  "threads unarchive": { usage: "threads unarchive BOT THREAD", summary: "Bring an archived thread back.", minArgs: 2, maxArgs: 2 },
  "threads clear": { usage: "threads clear BOT [--yes] [--dry-run]", summary: "Delete a bot's archived threads with their files. Refused while one works.", bools: ["--yes", "-y", "--dry-run"], minArgs: 1, maxArgs: 1, careful: true },
  job: { usage: "job RUN", summary: "Show one run (a job): who, its status, the prompt and reply, and the teammates it handed work to.", minArgs: 1, maxArgs: 1 },
  search: { usage: "search TEXT [--in TARGET] [--limit N]", summary: "Find messages that contain TEXT, newest first.", values: ["--in", "--limit"], minArgs: 1, maxArgs: 1 },
  send: {
    usage: "send TARGET [TEXT | --message-file FILE | -] [--task new|current|ID] [--title TEXT] [--wait] [--send-id ID] [--dry-run]",
    summary: "Send a message. Without --wait it prints the run id and returns at once.",
    details: `${MESSAGE_FLAGS}${TASK_FLAGS}  --wait              Wait for the reply and print it.\n  --dry-run           Check the target and the message; send nothing.\n${WAIT_FLAGS}`,
    bools: ["--wait", "--dry-run", "--strict"],
    values: ["--message-file", "--timeout", "--on-input", "--on-timeout", "--send-id", "--task", "--title"],
    minArgs: 1,
    maxArgs: 2
  },
  "send-channel": {
    usage: "send-channel CHANNEL [TEXT | --message-file FILE | -] [--wait] [--send-id ID] [--dry-run]",
    summary: "Send a message to a channel (exit 7 when CHANNEL is not one). Like send otherwise.",
    details: `${MESSAGE_FLAGS}  --wait              Wait for the reply and print it.\n  --dry-run           Check the channel and the message; send nothing.\n${WAIT_FLAGS}`,
    bools: ["--wait", "--dry-run", "--strict"],
    values: ["--message-file", "--timeout", "--on-input", "--on-timeout", "--send-id"],
    minArgs: 1,
    maxArgs: 2
  },
  wait: {
    usage: "wait TARGET [--run ID | --since MS] [--timeout DUR] [--on-input exit|wait]",
    summary: "Wait for a run to end (the latest one unless --run or --since names it) and print the reply. Returns at once when idle.",
    details: `  --run ID            The run to wait for.\n  --since MS          The first run that started at or after this time (ms since 1970), as send prints it.\n${WAIT_FLAGS}`,
    bools: ["--strict"],
    values: ["--run", "--since", "--timeout", "--on-input", "--on-timeout"],
    minArgs: 1,
    maxArgs: 1
  },
  run: {
    usage: "run TARGET TEXT [--timeout DUR] [--out FILE] [--export DIR] [--force]",
    summary: "Send a message, wait for the whole job (the lead and its teammates) and print the reply. --out saves the conversation; --export DIR also copies its files.",
    details: `${MESSAGE_FLAGS}  --out FILE          Write the conversation transcript after the run ends.\n  --export DIR        Copy the transcript and the working folder's files into DIR (see results).\n  --max-files N       With --export: at most N files (default 200).\n  --max-bytes SIZE    With --export: at most SIZE in all (default 500MB).\n  --force             Overwrite FILE, write into an existing DIR.\n${WAIT_FLAGS}`,
    bools: ["--force", "--strict"],
    values: ["--message-file", "--timeout", "--on-input", "--on-timeout", "--out", "--export", "--max-files", "--max-bytes", "--send-id"],
    minArgs: 1,
    maxArgs: 2
  },
  results: {
    usage: "results TARGET --out DIR [--root FOLDER] [--max-files N] [--max-bytes SIZE] [--force]",
    summary: "Copy a bot's or channel's transcript and the files in its working folder into DIR (for CI artifacts).",
    details: "  --out DIR           Where to write: DIR/transcript.md and DIR/files/.\n  --root FOLDER       Only this folder inside the working folder (like reports).\n  --max-files N       At most N files (default 200, up to 5000).\n  --max-bytes SIZE    At most SIZE in all, like 64KB, 500MB or 2GB (default 500MB).\n  --force             Write into an existing DIR, replacing DIR/files.\n",
    bools: ["--force"],
    values: ["--out", "--max-files", "--max-bytes", "--root"],
    minArgs: 1,
    maxArgs: 1
  },
  stop: { usage: "stop TARGET", summary: "Stop what a bot or channel is doing. Pauses nothing.", minArgs: 1, maxArgs: 1 },
  interrupt: {
    usage: "interrupt TARGET [--tree] [--dry-run]",
    summary: "Stop the current turn. Teammates it handed work to stop with it; --tree lists them.",
    bools: ["--tree", "--dry-run"],
    minArgs: 1,
    maxArgs: 1
  },
  events: {
    usage: "events [--kind KIND,...] [--thread ID] [--job RUN] [--since MS] [--until-settled] [--jsonl]",
    summary: "Follow the app's events: runs starting and ending, approvals waiting, roster changes. Ctrl-C ends it.",
    details:
      "  --kind KIND,...     Only run.started, run.ended, approval.waiting, roster.changed or conversation.deleted.\n" +
      "  --since MS          Start from events at or after this time (ms); default now.\n" +
      "  --thread ID         Only one conversation's events (an id from threads).\n" +
      "  --job RUN           Only one run's events.\n" +
      "  --until-settled     Return once nothing runs.\n" +
      "  --jsonl             One JSON object per line (the first says whether events were missed).\n",
    bools: ["--until-settled", "--jsonl"],
    values: ["--kind", "--since", "--thread", "--job"],
    minArgs: 0,
    maxArgs: 0
  },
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
    usage: "apply FILE|- [--dry-run] [--check] [--enable-skills] [--prune --yes] [--wait-idle DUR]",
    summary: "Apply a Crew file: update the bots and channels it names and add the rest.",
    details:
      "  --dry-run           Show the plan and change nothing.\n  --check             Like --dry-run, but exit 6 when anything would change (for CI drift checks).\n" +
      "  --enable-skills     Turn on the skills the file brings (otherwise they wait for you in the app).\n" +
      "  --prune             Also remove the bots and channels the file does not name, with their conversations (needs --yes).\n" +
      "  --yes               Confirm --prune.\n" +
      "  --wait-idle DUR     Wait (up to DUR) until no bot works, then apply; exit 6 if they still work.\n",
    bools: ["--dry-run", "--check", "--enable-skills", "--prune", "--yes", "-y"],
    values: ["--wait-idle"],
    minArgs: 1,
    maxArgs: 1
  },
  login: {
    usage: "login [--name NAME] [--scope read|control]",
    summary: "Ask the Crew app for a key for this computer. The app asks you to allow it; the key is saved in EXP_CODE_HOME.",
    values: ["--name", "--scope"],
    minArgs: 0,
    maxArgs: 0
  },
  logout: { usage: "logout", summary: "End this computer's key in the app and forget it here.", minArgs: 0, maxArgs: 0 },
  whoami: { usage: "whoami", summary: "Which Crew app the commands reach, and the key they use.", minArgs: 0, maxArgs: 0 },
  "token create": {
    usage: "token create NAME --out FILE [--scope read|control] [--expires DUR] [--force]",
    summary: "Make a key for a script or CI. It is written only to FILE (owner-only) and never shown.",
    details: "  --scope SCOPE       control (default) or read.\n  --expires DUR       How long it lasts, at most 180d (default 90d).\n",
    bools: ["--force"],
    values: ["--out", "--scope", "--expires"],
    minArgs: 1,
    maxArgs: 1
  },
  "token list": { usage: "token list", summary: "List the app's keys: name, scope, when each ends and was last used.", minArgs: 0, maxArgs: 0 },
  "token revoke": { usage: "token revoke ID", summary: "End a key. Programs using it must log in again.", minArgs: 1, maxArgs: 1 },
  health: {
    usage: "health [--json]",
    summary: "List what the app's health scan found in the last half hour of bot work (no message text).",
    details: "  --json              One JSON object with the issues, newest first.\n",
    bools: [],
    values: [],
    minArgs: 0,
    maxArgs: 0
  },
  doctor: {
    usage: "doctor [--wait DUR] | doctor --data [--fix]",
    summary: "Check the app answers, is signed in, lists models, and its roster holds together. --data checks the files offline.",
    details:
      "  --wait DUR          Retry every second until ready or DUR passes.\n" +
      "  --data              Check the Crew profile's files without the app (exit 8 when a problem remains).\n" +
      "  --fix               With --data: make lossless repairs (stale discovery file, socket, old key file). Never while the app runs.\n",
    bools: ["--data", "--fix"],
    values: ["--wait"],
    minArgs: 0,
    maxArgs: 0
  },
  "config backups": { usage: "config backups", summary: "List the roster's backups (one after every change, the newest 20 kept).", minArgs: 0, maxArgs: 0 },
  "config restore": {
    usage: "config restore NAME|latest [--dry-run]",
    summary: "Replace the roster with a backup. The roster it replaces is backed up first. Refused while bots work.",
    bools: ["--dry-run"],
    minArgs: 1,
    maxArgs: 1
  },
  serve: {
    usage: "serve [--wait] [--stop]",
    summary: "Start the Crew app without a window, so these commands work on a server. Prints its pid and returns once it is ready.",
    details:
      "  --wait              Stay in the foreground until the host exits; Ctrl-C stops it.\n" +
      "  --stop              Stop the headless host.\n" +
      "Finds the app at EXP_CODE_DESKTOP_EXECUTABLE (and EXP_CODE_DESKTOP_APP for a source checkout), else where the installer puts it.\n" +
      "Waits EXP_CODE_CREW_SERVE_READY_TIMEOUT_MS for it to be ready (default 60000, 5000 to 3600000).\n",
    bools: ["--wait", "--stop"],
    minArgs: 0,
    maxArgs: 0
  },
  open: { usage: "open", summary: "Open the Crew app window (or bring it to the front).", minArgs: 0, maxArgs: 0 },
  start: { usage: "start", summary: "The same as open: start the Crew app with its window.", minArgs: 0, maxArgs: 0 },
  mcp: { usage: "mcp", summary: "Run an MCP server on stdio that lets another agent talk to your Crew.", minArgs: 0, maxArgs: 0 },
  help: { usage: "help [VERB]", summary: "Show this help, or a verb's.", minArgs: 0, maxArgs: 2 }
};

/** Verbs with sub-verbs, and the sub-verb a bare one means. */
const GROUPS: Record<string, string | undefined> = { bots: "list", channels: "list", token: undefined, config: undefined };

export const GLOBAL_FLAGS =
  "Every verb takes:\n" +
  "  --data-dir DIR      The Crew app's profile (default: EXP_CODE_DESKTOP_DATA, else the app's own).\n" +
  "  --token-file FILE   Use the key in FILE (or set EXP_CODE_CREW_TOKEN) instead of the saved login.\n" +
  "  --json              Print exactly one JSON document; failures are {ok:false, error, exitCode}.\n" +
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
    "Drive the Crew desktop app from scripts. Open it (exp-code crew open), or start it without a window (exp-code crew serve).\n" +
    "Run exp-code crew login once; the app asks you to allow this computer. TARGET is a bot or channel name, id or slug.\n\n" +
    `${lines.join("\n")}\n\n${GLOBAL_FLAGS}\n` +
    "Exit codes: 0 done; 1 failed or stopped; 2 usage (or --yes left out); 3 waits for your input; 4 log in again, or timed out;\n" +
    "5 not allowed or app not reachable; 6 busy (apply --check: something would change); 7 not found; 8 doctor --data found a problem; 130 interrupted.\n"
  );
}

export class UsageError extends Error {}

export interface ParsedArgs {
  verb: string;
  args: string[];
  bools: Set<string>;
  values: Map<string, string>;
  help: boolean;
}

/** The verb at the front of `argv` (with a group's sub-verb) and how many words it took. */
function verbOf(argv: readonly string[]): { verb: string; words: number } {
  const first = argv[0];
  if (first === undefined || first === "-h" || first === "--help") return { verb: "help", words: 0 };
  // threads TARGET lists; threads archive|unarchive|clear are its sub-verbs.
  if (first === "threads" && argv[1] !== undefined && VERBS[`threads ${argv[1]}`] !== undefined) return { verb: `threads ${argv[1]}`, words: 2 };
  if (Object.hasOwn(GROUPS, first)) {
    const second = argv[1];
    if (second !== undefined && !second.startsWith("-") && VERBS[`${first} ${second}`] !== undefined) return { verb: `${first} ${second}`, words: 2 };
    const fallback = GROUPS[first];
    if (fallback !== undefined && (second === undefined || second.startsWith("-"))) return { verb: `${first} ${fallback}`, words: 1 };
    const subs = Object.keys(VERBS).filter((name) => name.startsWith(`${first} `)).map((name) => name.slice(first.length + 1));
    throw new UsageError(`${first} takes ${subs.join(", ")}. Run exp-code crew help.`);
  }
  if (VERBS[first] === undefined || first.includes(" ")) {
    if (first === "edit") throw new UsageError("edit is not available yet: Crew conversations cannot be rewound. Send a correction with exp-code crew send.");
    throw new UsageError(`unknown verb "${first}". Run exp-code crew help.`);
  }
  return { verb: first, words: 1 };
}

/** Split the arguments after `crew` into a verb, its positional arguments and its flags. */
export function parseCrewArgs(argv: readonly string[]): ParsedArgs {
  const { verb, words } = verbOf(argv);
  const spec = VERBS[verb]!;
  const bools = new Set<string>();
  const values = new Map<string, string>();
  const args: string[] = [];
  let help = argv[0] === "-h" || argv[0] === "--help";
  const allowedBools = new Set(["--json", "--quiet", "--bot", "--channel", ...(spec.bools ?? [])]);
  const allowedValues = new Set(["--data-dir", "--token-file", ...(spec.values ?? [])]);
  let flagsDone = false;
  for (let i = words; i < argv.length; i++) {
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
      bools.add(name === "-y" ? "--yes" : name);
    } else if (allowedValues.has(name)) {
      const value = eq > 0 ? arg.slice(eq + 1) : argv[++i];
      if (value === undefined || value === "") throw new UsageError(`${name} needs a value.`);
      values.set(name, value);
    } else if (name === "--token") {
      throw new UsageError("there is no --token: a key on the command line is visible to other users. Use --token-file FILE or EXP_CODE_CREW_TOKEN.");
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

const UNITS: Record<string, number> = { s: 1000, m: 60_000, h: 3_600_000, d: 86_400_000 };

/** A duration in milliseconds: `90`, `90s`, `5m`, `2h`, `30d` (a plain number is seconds), at most `maxMs`. */
export function parseCrewDuration(text: string, maxMs: number = MAX_WAIT_MS): number {
  const match = /^(\d+(?:\.\d+)?)(s|m|h|d)?$/.exec(text.trim().toLowerCase());
  if (match === null) throw new UsageError(`"${text}" is not a duration. Use 90s, 10m, 2h or 30d.`);
  const ms = Math.round(Number(match[1]) * UNITS[match[2] ?? "s"]!);
  if (ms <= 0) throw new UsageError("The duration must be more than zero.");
  if (ms > maxMs) throw new UsageError(`The duration is at most ${formatCrewDuration(maxMs)}.`);
  return ms;
}

/** A duration in words for messages: "90s", "10m", "1h", "30d". */
export function formatCrewDuration(ms: number): string {
  if (ms % 86_400_000 === 0 && ms >= 86_400_000) return `${ms / 86_400_000}d`;
  if (ms % 3_600_000 === 0) return `${ms / 3_600_000}h`;
  if (ms % 60_000 === 0) return `${ms / 60_000}m`;
  return `${Math.round(ms / 1000)}s`;
}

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
      return CREW_EXIT.usage;
    case "not_found":
      return CREW_EXIT.notFound;
    case "unauthorized":
      return CREW_EXIT.timeout;
    case "forbidden":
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
