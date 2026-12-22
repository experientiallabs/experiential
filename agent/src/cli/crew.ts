/**
 * `exp-code crew`: drive the Crew desktop app from scripts and CI.
 *
 * Every verb is one or two requests on the app's local control socket (crew-client.ts), made with
 * this program's own key (crew-auth.ts). A run started from here keeps going in the app when the
 * command is interrupted. Exit codes are stable so scripts can branch on them (crew-args.ts,
 * `CREW_EXIT`). The verbs live in crew.ts (talking), crew-fleet.ts (the roster), crew-access.ts
 * (keys, doctor, backups) and crew-serve.ts (starting the app).
 */

import { resolve } from "node:path";
import { accessVerbs } from "./crew-access.js";
import { CREW_EXIT, crewHelp, exitForError, parseCrewArgs, parseCrewDuration, UsageError, VERBS, type ParsedArgs } from "./crew-args.js";
import { type CrewApplyResult, CrewControlError, type CrewPlannedItem, type CrewList, type CrewMessages, type CrewModels, type CrewTurnSummary, type CrewWaitOutcome, resolveCrewDataDir } from "./crew-client.js";
import {
  call,
  type Context,
  type CrewIo,
  intFlag,
  messageText,
  onInputOf,
  outPath,
  plural,
  printJson,
  readFileLimited,
  readLimited,
  reportOutcome,
  sinceFlag,
  table,
  targetParams,
  timeoutOf,
  type VerbAction,
  writeOut
} from "./crew-context.js";
import { fleetVerbs } from "./crew-fleet.js";
import { runCrewMcpServer } from "./crew-mcp.js";
import { serveVerbs } from "./crew-serve.js";
import { exportResults, resultsVerbs } from "./crew-results.js";

export type { CrewIo };
const MAX_APPLY_BYTES = 1024 * 1024;

function localTime(at: number | null): string {
  if (at === null) return "";
  const date = new Date(at);
  const pad = (value: number): string => String(value).padStart(2, "0");
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())} ${pad(date.getHours())}:${pad(date.getMinutes())}`;
}

/** One turn as `messages` prints it: `you:` and the bot's name, tools and endings in brackets. */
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

/** The send parameters shared by send and run. */
async function sendParams(ctx: Context): Promise<Record<string, unknown>> {
  const sendId = ctx.parsed.values.get("--send-id");
  const task = ctx.parsed.values.get("--task");
  const title = ctx.parsed.values.get("--title");
  // send-channel names a channel: a bot (or nothing) by that name is not found (exit 7).
  const target = ctx.parsed.verb === "send-channel" ? { target: ctx.parsed.args[0]!, kind: "channel" } : targetParams(ctx, ctx.parsed.args[0]!);
  return { ...target, text: await messageText(ctx), ...(sendId !== undefined ? { sendId } : {}), ...(task !== undefined ? { task } : {}), ...(title !== undefined ? { title } : {}) };
}

const TALK_VERBS: Record<string, VerbAction> = {
  async list(ctx) {
    const list = (await call(ctx, "list")) as CrewList;
    if (ctx.json) {
      printJson(ctx, list);
      return CREW_EXIT.ok;
    }
    const state = (working: boolean, unread: number, paused: boolean, hidden?: boolean): string =>
      [working ? "working" : paused ? "paused" : "idle", ...(unread > 0 ? [`${unread} unread`] : []), ...(hidden === true ? ["hidden"] : [])].join(", ");
    const bots = table(list.bots.map((bot) => [bot.name, bot.role, bot.model, state(bot.working, bot.unread, bot.paused, bot.hidden)]));
    const channels = table(list.channels.map((channel) => [`#${channel.name}`, `lead ${channel.lead}`, `members ${channel.members.join(", ")}`, state(channel.working, channel.unread, channel.paused)]));
    const lines = ctx.quiet
      ? [...list.bots.map((bot) => bot.name), ...list.channels.map((channel) => `#${channel.name}`)]
      : ["Bots", ...(bots.length > 0 ? bots : ["  No bots yet."]), "Channels", ...(channels.length > 0 ? channels : ["  No channels yet."])];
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
    const limit = intFlag(ctx, "--limit", 1, 200);
    const messages = (await call(ctx, "messages", { ...targetParams(ctx, ctx.parsed.args[0]!), ...(limit !== undefined ? { limit } : {}) })) as CrewMessages;
    if (ctx.json) printJson(ctx, messages);
    else if (messages.messages.length === 0) {
      if (!ctx.quiet) ctx.io.stdout.write(`${messages.target.name} has no messages yet.\n`);
    } else ctx.io.stdout.write(`${messages.messages.map(renderTurn).join("\n\n")}\n`);
    return CREW_EXIT.ok;
  },

  async send(ctx) {
    const params = await sendParams(ctx);
    const wait = ctx.parsed.bools.has("--wait");
    const dryRun = ctx.parsed.bools.has("--dry-run");
    const timeoutMs = timeoutOf(ctx);
    const since = Date.now();
    const result = await call(ctx, "send", { ...params, ...(dryRun ? { dryRun: true } : {}), ...(wait ? { wait: true, timeoutMs, onInput: onInputOf(ctx) } : {}) }, wait ? timeoutMs : undefined);
    if (dryRun) {
      const check = result as { target: { name: string }; working: boolean; paused: boolean };
      if (ctx.json) printJson(ctx, check);
      else ctx.io.stdout.write(`Would send to ${check.target.name}${check.paused ? " (paused: it would be refused)" : check.working ? " (working: it would be refused as busy)" : ""}.\n`);
      return CREW_EXIT.ok;
    }
    if (wait) return reportOutcome(ctx, result as CrewWaitOutcome, timeoutMs);
    const started = result as { target: { kind: string; name: string }; runId: string; status: string };
    if (ctx.json) printJson(ctx, { ...started, since });
    else if (ctx.quiet) ctx.io.stdout.write(`${started.runId}\n`);
    else {
      ctx.io.stdout.write(started.status === "duplicate" ? `Already sent to ${started.target.name} with this send id. Run ${started.runId}.\n` : `Sent to ${started.target.name}. Run ${started.runId}.\n`);
      ctx.io.stderr.write(`exp-code crew: follow it with: exp-code crew wait ${ctx.parsed.args[0]} --since ${since}\n`);
    }
    return CREW_EXIT.ok;
  },

  async "send-channel"(ctx) {
    return TALK_VERBS.send!(ctx);
  },

  async wait(ctx) {
    const timeoutMs = timeoutOf(ctx);
    const run = ctx.parsed.values.get("--run");
    const since = sinceFlag(ctx);
    if (run !== undefined && since !== undefined) throw new UsageError("use --run or --since, not both.");
    const params = { ...targetParams(ctx, ctx.parsed.args[0]!), timeoutMs, onInput: onInputOf(ctx), ...(run !== undefined ? { runId: run } : {}), ...(since !== undefined ? { since } : {}) };
    return reportOutcome(ctx, (await call(ctx, "wait", params, timeoutMs)) as CrewWaitOutcome, timeoutMs);
  },

  async run(ctx) {
    const path = outPath(ctx);
    const params = await sendParams(ctx);
    const timeoutMs = timeoutOf(ctx);
    const outcome = (await call(ctx, "send", { ...params, wait: true, timeoutMs, onInput: onInputOf(ctx) }, timeoutMs)) as CrewWaitOutcome;
    const code = await reportOutcome(ctx, outcome, timeoutMs);
    if (path !== undefined) {
      const transcript = (await call(ctx, "transcript", { target: outcome.target.id, kind: outcome.target.kind })) as { markdown: string };
      await writeOut(ctx, path, transcript.markdown);
      if (!ctx.quiet && !ctx.json) ctx.io.stderr.write(`exp-code crew: wrote ${path}\n`);
    }
    const exportDir = ctx.parsed.values.get("--export");
    if (exportDir !== undefined) {
      const list = await exportResults(ctx, { target: outcome.target.id, kind: outcome.target.kind }, resolve(ctx.cwd, exportDir));
      if (!ctx.quiet && !ctx.json) ctx.io.stderr.write(`exp-code crew: wrote the transcript and ${plural(list.files.length, "file")} to ${resolve(ctx.cwd, exportDir)}\n`);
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
    const prune = ctx.parsed.bools.has("--prune");
    // A removal cannot be undone: without --yes, prune shows what it would remove and changes nothing.
    if (prune && !dryRun && !ctx.parsed.bools.has("--yes")) {
      const preview = (await call(ctx, "apply", { markdown, dryRun: true, prune: true })) as CrewApplyResult;
      const removals = preview.plan.removals ?? [];
      if (removals.length) {
        ctx.io.stderr.write(`exp-code crew: --prune would remove ${removals.map((entry) => `${entry.kind} ${entry.name}`).join(", ")} with its conversation. Add --yes to apply.\n`);
        return CREW_EXIT.usage;
      }
    }
    const waitIdle = ctx.parsed.values.get("--wait-idle");
    const waitIdleMs = waitIdle === undefined || dryRun ? undefined : parseCrewDuration(waitIdle);
    const answer = (await call(ctx, "apply", { markdown, dryRun, enableSkills: ctx.parsed.bools.has("--enable-skills"), ...(prune ? { prune: true } : {}), ...(waitIdleMs !== undefined ? { waitIdleMs } : {}) },
      waitIdleMs)) as CrewApplyResult;
    const items = [...answer.plan.bots.map((item) => ({ kind: "bot", item })), ...answer.plan.channels.map((item) => ({ kind: "channel", item })),
      ...(answer.plan.removals ?? []).map((entry) => ({ kind: entry.kind, item: { action: "remove", name: entry.name, source: entry.name } as CrewPlannedItem }))];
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

/** Every verb's action. */
const VERB_ACTIONS: Record<string, VerbAction> = { ...TALK_VERBS, ...fleetVerbs, ...accessVerbs, ...serveVerbs, ...resultsVerbs };

/** Run `exp-code crew ARGS` and return its exit code. */
export async function runCrewCommand(argv: string[], env: NodeJS.ProcessEnv = process.env, io?: CrewIo): Promise<number> {
  const out = io ?? { stdout: process.stdout, stderr: process.stderr, stdin: process.stdin };
  const wantsJson = argv.includes("--json");
  const report = (message: string, code: number, hint?: string): number => {
    if (wantsJson) out.stdout.write(`${JSON.stringify({ ok: false, error: message, ...(hint !== undefined ? { hint } : {}), exitCode: code })}\n`);
    else out.stderr.write(`exp-code crew: ${message}\n`);
    return code;
  };
  let parsed: ParsedArgs;
  try {
    parsed = parseCrewArgs(argv);
  } catch (error) {
    if (!(error instanceof UsageError)) throw error;
    return report(error.message, CREW_EXIT.usage);
  }
  if (parsed.verb === "help" || parsed.help) {
    const topic = parsed.verb === "help" ? (parsed.args.length > 0 ? parsed.args.join(" ") : undefined) : parsed.verb;
    if (topic !== undefined && VERBS[topic] === undefined) return report(`unknown verb "${topic}". Run exp-code crew help.`, CREW_EXIT.usage);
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
    fail: (message) => void out.stderr.write(`exp-code crew: ${message}\n`)
  };
  try {
    return await VERB_ACTIONS[parsed.verb]!(context);
  } catch (error) {
    if (controller.signal.aborted) {
      if (!context.quiet && !context.json) context.fail("interrupted. Anything the app was doing keeps going there; wait for it with exp-code crew wait.");
      return CREW_EXIT.interrupted;
    }
    if (error instanceof UsageError) return report(error.message, CREW_EXIT.usage);
    if (error instanceof CrewControlError) return report(error.message, exitForError(error.code), error.code === "unauthorized" ? "exp-code crew login" : undefined);
    return report((error as Error).message, CREW_EXIT.failed);
  } finally {
    if (external !== undefined) external.removeEventListener("abort", onSigint);
    else process.removeListener("SIGINT", onSigint);
  }
}

