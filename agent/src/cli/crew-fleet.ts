/**
 * `exp-code crew` verbs that look after the roster: status, bots, channels, new-bot, new-channel,
 * set-model, threads, search, interrupt and events.
 */

import { readFile } from "node:fs/promises";
import { resolve } from "node:path";
import { CREW_EXIT, UsageError } from "./crew-args.js";
import type { CrewHealth, CrewList } from "./crew-client.js";
import { call, type Context, intFlag, plural, printJson, requireYes, sinceFlag, table, targetParams, type VerbAction } from "./crew-context.js";

type Ref = { kind: string; id: string; name: string };
const EVENT_KINDS = ["run.started", "run.ended", "approval.waiting", "roster.changed", "conversation.deleted"];
const EVENT_WAIT_MS = 20_000;
const MAX_PERSONALITY_BYTES = 64 * 1024;

const STATE_WORDS: Record<string, string> = { working: "working", waiting_on_you: "waiting on you", paused: "paused", failed: "failed", idle: "idle" };

function names(refs: Ref[]): string {
  return refs.map((ref) => ref.name).join(", ");
}

/** The targets of a several-record verb: names, or --all. */
function selection(ctx: Context): Record<string, unknown> {
  const team = ctx.parsed.values.get("--team");
  if (team !== undefined) {
    if (ctx.parsed.bools.has("--all") || ctx.parsed.args.length > 0) throw new UsageError("name targets, --all or --team, only one.");
    return { team };
  }
  const all = ctx.parsed.bools.has("--all");
  if (all && ctx.parsed.args.length > 0) throw new UsageError("name targets or use --all, not both.");
  if (!all && ctx.parsed.args.length === 0) throw new UsageError("name at least one, or use --all.");
  return all ? { all: true } : { targets: ctx.parsed.args };
}

function hold(kind: "bot" | "channel", paused: boolean): VerbAction {
  return async (ctx) => {
    const params = selection(ctx);
    const dryRun = ctx.parsed.bools.has("--dry-run");
    if (paused) requireYes(ctx, "pausing", ctx.parsed.args.length);
    const result = (await call(ctx, "hold", { ...params, kind, paused, ...(dryRun ? { dryRun } : {}) })) as { changed?: Ref[]; wouldChange?: Ref[]; unchanged: number };
    if (ctx.json) printJson(ctx, result);
    else if (!ctx.quiet) {
      const verb = paused ? "Paused" : "Resumed";
      const changed = result.changed ?? result.wouldChange ?? [];
      const head = dryRun ? `Would ${paused ? "pause" : "resume"}` : verb;
      ctx.io.stdout.write(changed.length > 0 ? `${head} ${names(changed)}.\n` : `Nothing to ${paused ? "pause" : "resume"}.\n`);
      if (result.unchanged > 0) ctx.io.stdout.write(`${plural(result.unchanged, kind)} ${result.unchanged === 1 ? "was" : "were"} already ${paused ? "paused" : "running"}.\n`);
    }
    return CREW_EXIT.ok;
  };
}

function remove(kind: "bot" | "channel"): VerbAction {
  return async (ctx) => {
    const dryRun = ctx.parsed.bools.has("--dry-run");
    if (!dryRun && !ctx.parsed.bools.has("--yes") && ctx.io.stdin.isTTY !== true) throw new UsageError("deleting cannot be undone: add --yes to confirm, or --dry-run to see the list first.");
    const result = (await call(ctx, kind === "bot" ? "bots.delete" : "channels.delete", { targets: ctx.parsed.args, ...(dryRun || !ctx.parsed.bools.has("--yes") ? { dryRun: true } : {}) })) as { deleted?: Ref[]; wouldDelete?: Ref[] };
    if (!dryRun && !ctx.parsed.bools.has("--yes")) {
      // A person at a terminal: show the list, then ask.
      ctx.io.stdout.write(`Delete ${names(result.wouldDelete ?? [])}? This cannot be undone. Type yes: `);
      const answer = await new Promise<string>((done) => ctx.io.stdin.once("data", (chunk: Buffer | string) => done(chunk.toString().trim())));
      if (answer.toLowerCase() !== "yes") {
        ctx.io.stdout.write("Nothing deleted.\n");
        return CREW_EXIT.failed;
      }
      return remove(kind)({ ...ctx, parsed: { ...ctx.parsed, bools: new Set([...ctx.parsed.bools, "--yes"]) } });
    }
    if (ctx.json) printJson(ctx, result);
    else if (!ctx.quiet) ctx.io.stdout.write(dryRun ? `Would delete ${names(result.wouldDelete ?? [])}.\n` : `Deleted ${names(result.deleted ?? [])}.\n`);
    return CREW_EXIT.ok;
  };
}

async function printList(ctx: Context, which: "bots" | "channels"): Promise<number> {
  const list = (await call(ctx, "list")) as CrewList;
  if (ctx.json) {
    printJson(ctx, list[which]);
    return CREW_EXIT.ok;
  }
  const state = (working: boolean, paused: boolean) => (working ? "working" : paused ? "paused" : "idle");
  const rows =
    which === "bots"
      ? list.bots.map((bot) => (ctx.quiet ? [bot.name] : [bot.name, bot.role, bot.model, state(bot.working, bot.paused), bot.id]))
      : list.channels.map((channel) => (ctx.quiet ? [`#${channel.name}`] : [`#${channel.name}`, `${plural(channel.members.length + 1, "member")}, lead ${channel.lead}`, state(channel.working, channel.paused), channel.id]));
  if (rows.length === 0) {
    if (!ctx.quiet) ctx.io.stdout.write(which === "bots" ? "No bots yet.\n" : "No channels yet.\n");
  } else ctx.io.stdout.write(`${(ctx.quiet ? rows.map((row) => row[0]!) : table(rows).map((line) => line.slice(2))).join("\n")}\n`);
  return CREW_EXIT.ok;
}

async function crewControl(ctx: Context, allowed: boolean): Promise<number> {
  const result = (await call(ctx, "crewControl", { target: ctx.parsed.args[0], allowed })) as { bot: Ref };
  if (ctx.json) printJson(ctx, result);
  else if (!ctx.quiet)
    ctx.io.stdout.write(allowed ? `${result.bot.name} may use exp-code crew from its runs. The app asks you once in each run.\n` : `${result.bot.name} may no longer use exp-code crew.\n`);
  return CREW_EXIT.ok;
}

export const fleetVerbs: Record<string, VerbAction> = {
  async status(ctx) {
    const health = (await call(ctx, "health")) as CrewHealth;
    const status = (await call(ctx, "status")) as { running: number; entries: (Ref & { state: string; detail?: string; model?: string; lead?: string })[] };
    if (ctx.json) printJson(ctx, { app: health, ...status });
    else {
      if (!ctx.quiet) {
        ctx.io.stdout.write(`Crew app ${health.version} is running${health.headless ? " without a window" : ""}. ${health.signedIn ? `Signed in, ${plural(health.models, "model")}.` : "Signed out: sign in in the Crew app."}\n`);
      }
      const rows = status.entries.map((entry) => [
        entry.kind === "channel" ? `#${entry.name}` : entry.name,
        STATE_WORDS[entry.state] ?? entry.state,
        entry.detail ?? (entry.kind === "bot" ? (entry.model ?? "") : `lead ${entry.lead ?? ""}`)
      ]);
      if (rows.length > 0) ctx.io.stdout.write(`${table(rows).join("\n")}\n`);
      else if (!ctx.quiet) ctx.io.stdout.write("No bots yet.\n");
    }
    if (!health.signedIn && !ctx.json) ctx.fail("the Crew app is signed out.");
    return health.signedIn ? CREW_EXIT.ok : CREW_EXIT.unavailable;
  },

  "bots list": (ctx) => printList(ctx, "bots"),
  "channels list": (ctx) => printList(ctx, "channels"),

  async "bots get"(ctx) {
    const bot = (await call(ctx, "bots.get", { target: ctx.parsed.args[0] })) as {
      id: string; name: string; role: string; model: string; modelResolvesTo?: string; state: string; detail?: string; paused: boolean; crewControl: boolean;
      channels: { name: string; lead: boolean }[]; conversations: { id: string; runs: number; updatedAt: number }[];
    };
    if (ctx.json) printJson(ctx, bot);
    else {
      const lines = [
        `${bot.name}${bot.role !== "" ? `, ${bot.role}` : ""}`,
        `  state         ${STATE_WORDS[bot.state] ?? bot.state}${bot.detail !== undefined ? ` (${bot.detail})` : ""}`,
        `  model         ${bot.model}${bot.modelResolvesTo !== undefined ? ` (${bot.modelResolvesTo})` : ""}`,
        `  channels      ${bot.channels.length > 0 ? bot.channels.map((channel) => `#${channel.name}${channel.lead ? " (lead)" : ""}`).join(", ") : "none"}`,
        `  conversation  ${bot.conversations.map((entry) => `${plural(entry.runs, "turn")}`).join(", ")}`,
        `  crew control  ${bot.crewControl ? "allowed (asks once per run)" : "not allowed"}`,
        `  id            ${bot.id}`
      ];
      ctx.io.stdout.write(`${lines.join("\n")}\n`);
    }
    return CREW_EXIT.ok;
  },

  "bots delete": remove("bot"),
  "channels delete": remove("channel"),
  "bots pause": hold("bot", true),
  "bots resume": hold("bot", false),
  "channels pause": hold("channel", true),
  "channels resume": hold("channel", false),
  "bots allow-control": (ctx) => crewControl(ctx, true),
  "bots deny-control": (ctx) => crewControl(ctx, false),

  async "new-bot"(ctx) {
    const inline = ctx.parsed.values.get("--personality");
    const file = ctx.parsed.values.get("--personality-file");
    if (inline !== undefined && file !== undefined) throw new UsageError("use --personality or --personality-file, not both.");
    let personality = inline;
    if (file !== undefined) {
      const text = await readFile(resolve(ctx.cwd, file), "utf8").catch((error: NodeJS.ErrnoException) => {
        throw new UsageError(`cannot read ${file}: ${error.code ?? error.message}`);
      });
      if (Buffer.byteLength(text) > MAX_PERSONALITY_BYTES) throw new UsageError(`${file} is larger than 64 KB.`);
      personality = text.trim();
    }
    const params = {
      name: ctx.parsed.args[0],
      ...(ctx.parsed.values.has("--role") ? { role: ctx.parsed.values.get("--role") } : {}),
      ...(personality !== undefined ? { personality } : {}),
      ...(ctx.parsed.values.has("--model") ? { model: ctx.parsed.values.get("--model") } : {}),
      ...(ctx.parsed.values.has("--color") ? { color: ctx.parsed.values.get("--color") } : {}),
      ...(ctx.parsed.values.has("--effort") ? { effort: ctx.parsed.values.get("--effort") } : {}),
      ...(ctx.parsed.bools.has("--dry-run") ? { dryRun: true } : {})
    };
    const result = (await call(ctx, "bots.create", params)) as { bot: { id?: string; name: string; model: string }; dryRun?: boolean };
    if (ctx.json) printJson(ctx, result);
    else if (ctx.quiet) ctx.io.stdout.write(`${result.bot.id ?? result.bot.name}\n`);
    else ctx.io.stdout.write(`${result.dryRun === true ? "Would create" : "Created"} ${result.bot.name} on ${result.bot.model}.\n`);
    return CREW_EXIT.ok;
  },

  async "new-channel"(ctx) {
    const members = ctx.parsed.values.get("--members");
    if (members === undefined) throw new UsageError("name the members: --members BOT,BOT.");
    const responder = ctx.parsed.values.get("--responder");
    if (responder !== undefined && !["lead", "mentioned", "auto"].includes(responder)) throw new UsageError("--responder is lead, mentioned or auto.");
    const params = {
      name: ctx.parsed.args[0],
      members: members.split(",").map((member) => member.trim()).filter((member) => member !== ""),
      ...(ctx.parsed.values.has("--lead") ? { lead: ctx.parsed.values.get("--lead") } : {}),
      ...(responder !== undefined ? { responder } : {}),
      ...(ctx.parsed.values.has("--instructions") ? { instructions: ctx.parsed.values.get("--instructions") } : {}),
      ...(ctx.parsed.bools.has("--dry-run") ? { dryRun: true } : {})
    };
    const result = (await call(ctx, "channels.create", params)) as { channel: { id?: string; name: string; lead: string; members: string[] }; dryRun?: boolean };
    if (ctx.json) printJson(ctx, result);
    else if (ctx.quiet) ctx.io.stdout.write(`${result.channel.id ?? result.channel.name}\n`);
    else ctx.io.stdout.write(`${result.dryRun === true ? "Would create" : "Created"} #${result.channel.name}: lead ${result.channel.lead}, members ${result.channel.members.join(", ")}.\n`);
    return CREW_EXIT.ok;
  },

  async "set-model"(ctx) {
    const model = ctx.parsed.values.get("--model");
    const effort = ctx.parsed.values.get("--effort");
    if (model === undefined && effort === undefined) throw new UsageError("name the model: --model MODEL (exp-code crew models lists them), or an --effort.");
    const result = (await call(ctx, "bots.setModel", { target: ctx.parsed.args[0], ...(model !== undefined ? { model } : {}), ...(effort !== undefined ? { effort } : {}),
      ...(ctx.parsed.bools.has("--dry-run") ? { dryRun: true } : {}) })) as { bot: Ref; from: string; to: string; fromEffort?: string | null; toEffort?: string | null; dryRun?: boolean };
    if (ctx.json) printJson(ctx, result);
    else if (!ctx.quiet) {
      const head = result.dryRun === true ? "Would move" : "Moved";
      if (result.from !== result.to) ctx.io.stdout.write(`${head} ${result.bot.name} from ${result.from} to ${result.to}.\n`);
      if (result.toEffort !== undefined) ctx.io.stdout.write(`${result.dryRun === true ? "Would set" : "Set"} ${result.bot.name}'s effort to ${result.toEffort ?? "default"}.\n`);
    }
    return CREW_EXIT.ok;
  },

  async "threads archive"(ctx) { return threadArchive(ctx, true); },
  async "threads unarchive"(ctx) { return threadArchive(ctx, false); },
  async "threads clear"(ctx) {
    const dryRun = ctx.parsed.bools.has("--dry-run");
    if (!dryRun && !ctx.parsed.bools.has("--yes")) {
      const preview = (await call(ctx, "threads.clear", { target: ctx.parsed.args[0], dryRun: true })) as { wouldDelete: { id: string; title: string }[] };
      if (preview.wouldDelete.length) throw new UsageError(`clearing deletes ${plural(preview.wouldDelete.length, "archived thread")} (${preview.wouldDelete.map((entry) => entry.title).join(", ")}): add --yes to confirm.`);
    }
    const result = (await call(ctx, "threads.clear", { target: ctx.parsed.args[0], ...(dryRun ? { dryRun: true } : {}) })) as { bot: Ref; deleted?: { title: string }[]; wouldDelete?: { title: string }[] };
    const gone = result.deleted ?? result.wouldDelete ?? [];
    if (ctx.json) printJson(ctx, result);
    else if (!ctx.quiet) ctx.io.stdout.write(gone.length ? `${dryRun ? "Would delete" : "Deleted"} ${gone.map((entry) => entry.title).join(", ")}.\n` : `${result.bot.name} has no archived threads.\n`);
    return CREW_EXIT.ok;
  },
  async job(ctx) {
    const job = (await call(ctx, "job", { runId: ctx.parsed.args[0] })) as { target: Ref; conversationId: string; runId: string; status: string; prompt: string; reply: string; error?: string; teammates: { agent: string; status: string }[] };
    if (ctx.json) printJson(ctx, job);
    else {
      const lines = [`${job.target.name}: ${job.status}`, ...(job.teammates.length ? [`Teammates: ${job.teammates.map((part) => `${part.agent} (${part.status})`).join(", ")}`] : []),
        ...(ctx.quiet ? [] : ["", job.reply || job.error || "(no reply yet)"])];
      ctx.io.stdout.write(`${lines.join("\n")}\n`);
    }
    return CREW_EXIT.ok;
  },

  async threads(ctx) {
    const result = (await call(ctx, "threads", targetParams(ctx, ctx.parsed.args[0]!))) as { target: Ref; threads: { id: string; title: string; runs: number; updatedAt: number; working: boolean; current: boolean }[] };
    if (ctx.json) printJson(ctx, result);
    else {
      const rows = result.threads.map((thread) => (ctx.quiet ? [thread.id] : [thread.title, plural(thread.runs, "turn"), thread.working ? "working" : "idle", thread.current ? "current" : "", thread.id]));
      ctx.io.stdout.write(`${table(rows).map((line) => line.slice(2)).join("\n")}\n`);
    }
    return CREW_EXIT.ok;
  },

  async search(ctx) {
    const limit = intFlag(ctx, "--limit", 1, 100);
    const within = ctx.parsed.values.get("--in");
    const result = (await call(ctx, "search", { query: ctx.parsed.args[0], ...(within !== undefined ? targetParams(ctx, within) : {}), ...(limit !== undefined ? { limit } : {}) })) as {
      hits: { target: Ref; runId: string; field: string; snippet: string }[];
      more: boolean;
    };
    if (ctx.json) printJson(ctx, result);
    else if (result.hits.length === 0) {
      if (!ctx.quiet) ctx.io.stdout.write("No messages match.\n");
    } else {
      ctx.io.stdout.write(`${result.hits.map((hit) => `${hit.target.name} (${hit.field === "prompt" ? "you" : "reply"}, run ${hit.runId}): ${hit.snippet}`).join("\n")}\n`);
      if (result.more && !ctx.quiet) ctx.io.stdout.write("More match; raise --limit or narrow with --in.\n");
    }
    return CREW_EXIT.ok;
  },

  async interrupt(ctx) {
    const tree = ctx.parsed.bools.has("--tree");
    const dryRun = ctx.parsed.bools.has("--dry-run");
    const result = (await call(ctx, "interrupt", { ...targetParams(ctx, ctx.parsed.args[0]!), ...(tree ? { tree } : {}), ...(dryRun ? { dryRun } : {}) })) as {
      target: Ref; stopped?: boolean; wouldStop?: boolean; teammates: string[];
    };
    if (ctx.json) printJson(ctx, result);
    else if (!ctx.quiet) {
      const running = dryRun ? result.wouldStop === true : result.stopped === true;
      ctx.io.stdout.write(running ? `${dryRun ? "Would stop" : "Stopped"} ${result.target.name}${result.teammates.length > 0 ? ` and its teammates ${result.teammates.join(", ")}` : ""}.\n` : `${result.target.name} was not working.\n`);
    }
    return CREW_EXIT.ok;
  },

  async events(ctx) {
    const thread = ctx.parsed.values.get("--thread");
    const job = ctx.parsed.values.get("--job");
    const narrow = { ...(thread !== undefined ? { thread } : {}), ...(job !== undefined ? { job } : {}) };
    const kinds = ctx.parsed.values.get("--kind")?.split(",").map((kind) => kind.trim()).filter((kind) => kind !== "");
    if (kinds !== undefined && kinds.some((kind) => !EVENT_KINDS.includes(kind))) throw new UsageError(`--kind takes ${EVENT_KINDS.join(", ")}.`);
    const since = sinceFlag(ctx);
    const untilSettled = ctx.parsed.bools.has("--until-settled");
    const jsonl = ctx.parsed.bools.has("--jsonl") || ctx.json;
    let after: number | undefined;
    let first = true;
    while (!ctx.signal.aborted) {
      const page = (await call(ctx, "events.next", { ...(after !== undefined ? { after } : since !== undefined ? { since } : {}), ...(kinds !== undefined ? { kinds } : {}), ...narrow, waitMs: EVENT_WAIT_MS }, EVENT_WAIT_MS)) as {
        events: { seq: number; at: number; kind: string; target?: Ref; runId?: string; status?: string; reply?: string; clipped?: boolean; tool?: string; question?: string }[];
        last: number; missed: boolean; settled: boolean;
      };
      if (first || page.missed) {
        if (jsonl) ctx.io.stdout.write(`${JSON.stringify({ kind: "resumed", from: after ?? null, missed: page.missed })}\n`);
        else if (page.missed && !ctx.quiet) ctx.fail("some events were missed while this command was away.");
        first = false;
      }
      for (const event of page.events) {
        if (jsonl) ctx.io.stdout.write(`${JSON.stringify(event)}\n`);
        else {
          const who = event.target?.name ?? "";
          const what = event.kind === "run.ended" ? `ended ${event.status ?? ""}${event.reply !== undefined ? `: ${event.reply.replace(/\s+/g, " ").slice(0, 200)}` : ""}`
            : event.kind === "approval.waiting" ? `waits for approval to use ${event.tool ?? "a tool"}`
            : event.kind === "run.started" ? "started" : event.kind === "roster.changed" ? "roster changed" : "conversation deleted";
          ctx.io.stdout.write(`${new Date(event.at).toTimeString().slice(0, 8)}  ${who !== "" ? `${who} ` : ""}${what}\n`);
        }
      }
      after = page.last;
      if (untilSettled && page.settled && page.events.every((event) => event.kind !== "run.started")) break;
    }
    return ctx.signal.aborted ? CREW_EXIT.interrupted : CREW_EXIT.ok;
  }
};

/** threads archive|unarchive BOT THREAD. */
async function threadArchive(ctx: Context, archived: boolean): Promise<number> {
  const result = (await call(ctx, "threads.archive", { target: ctx.parsed.args[0], thread: ctx.parsed.args[1], archived })) as { bot: Ref; thread: string };
  if (ctx.json) printJson(ctx, result);
  else if (!ctx.quiet) ctx.io.stdout.write(`${archived ? "Archived" : "Restored"} ${result.thread} of ${result.bot.name}.\n`);
  return CREW_EXIT.ok;
}
