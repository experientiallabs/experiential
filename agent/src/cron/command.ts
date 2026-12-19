/**
 * `exp-code cron ...` and the terminal UI's `/cron ...`: one command table for both. The terminal
 * UI adds `open` and `tab`, which need its tabs (see cron/extension.ts).
 */

import { resolve } from "node:path";
import { describeCron, formatInstant } from "../schedule/schedule.js";
import { type InstallContext, installAgent, uninstallAgent } from "./install.js";
import { planCron } from "./plan.js";
import { cronTick, type CronRunDeps, runLocked } from "./runner.js";
import { checkedTimeZone, localTimeZone, parseCronSpec } from "./spec.js";
import { type CronJob, type CronLogEntry, type CronStore, DEFAULT_BUDGET_USD, DEFAULT_MAX_TURNS } from "./store.js";

export const CRON_HELP = `exp-code cron: scheduled prompts.

  exp-code cron add <schedule> <prompt> [options]   Add a cron
      --model <alias>      Model to run on (default: your default model)
      --cwd <folder>       Folder it works in (default: the current folder)
      --tz <zone>          Time zone of the schedule (default: your local zone)
      --allow <tools>      Tools that need approval it may use anyway, comma separated (bash,edit,write), or '*'
      --budget <usd>       Most a run may spend in credits, in USD (default ${DEFAULT_BUDGET_USD.toFixed(2)})
      --max-turns <n>      Most model calls a run may make (default ${DEFAULT_MAX_TURNS})
      --paused             Add it paused
  exp-code cron list                List crons with their next and last run
  exp-code cron pause|resume <id>   Stop or restart a cron's schedule
  exp-code cron remove <id>         Delete a cron, its log and transcripts
  exp-code cron run <id>            Run a cron now
  exp-code cron logs <id> [-n N]    Show a cron's runs (status, cost, transcript)
  exp-code cron tick                Run every cron that is due (what the background agent runs)
  exp-code cron install             Run crons every minute in the background, also with no exp-code open
                                    (macOS launchd agent, or systemd --user timer on Linux)
  exp-code cron uninstall           Remove that background agent

Schedules: five cron fields ("0 9 * * 1-5"), @hourly, @daily, @weekly, @monthly, @yearly, or a
phrase such as "every weekday at 9", "every day at 18:30", "every monday at 9am", "every 15 minutes".
Times are in your local time zone (or --tz); daylight saving changes are handled.

Crons run while any exp-code terminal UI is open (in its crons tab), and with \`cron install\`
also when none is. A time missed while nothing ran is caught up once: the newest missed time runs,
the others are logged. Runs are unattended: tools that need approval (shell commands, file edits,
...) are declined unless the cron allows them with --allow; each run stops at its budget and turn
limit. Transcripts open with \`exp-code --session <file>\` (shown by \`cron logs\`) or /cron open <id>.
`;

/** Where command output goes, and the services it needs. */
export interface CronCommandContext {
  store: CronStore;
  out: (line: string) => void;
  /** The folder `add` defaults to. */
  cwd: string;
  now?: () => number;
  /** Builds what running a cron needs (gateway, session factory); asked only by `run` and `tick`. */
  runDeps?: () => Promise<CronRunDeps>;
  install?: InstallContext;
  /** Commands this host does not offer (the terminal UI runs no `tick`). */
  refuse?: Record<string, string>;
}

/** Split a command line into words, honoring single and double quotes and backslashes. */
export function splitWords(text: string): string[] {
  const words: string[] = [];
  let current = "";
  let quote: '"' | "'" | undefined;
  let has = false;
  for (let index = 0; index < text.length; index++) {
    const char = text[index]!;
    if (quote !== undefined) {
      if (char === quote) quote = undefined;
      else if (char === "\\" && quote === '"' && index + 1 < text.length) current += text[++index];
      else current += char;
      continue;
    }
    if (char === '"' || char === "'") {
      quote = char;
      has = true;
    } else if (char === "\\" && index + 1 < text.length) {
      current += text[++index];
      has = true;
    } else if (/\s/.test(char)) {
      if (has) words.push(current);
      current = "";
      has = false;
    } else {
      current += char;
      has = true;
    }
  }
  if (quote !== undefined) throw new Error("A quote is not closed.");
  if (has) words.push(current);
  return words;
}

interface AddOptions {
  model?: string;
  cwd?: string;
  tz?: string;
  allow: string[];
  budget?: number;
  maxTurns?: number;
  paused: boolean;
}

/** Read `add`'s words: the schedule is either one word or the leading words up to the prompt. */
export function parseAddArgs(words: string[]): { schedule: string; prompt: string; options: AddOptions } {
  const options: AddOptions = { allow: [], paused: false };
  const positional: string[] = [];
  for (let index = 0; index < words.length; index++) {
    const word = words[index]!;
    const value = (): string => {
      const next = words[++index];
      if (next === undefined) throw new Error(`${word} needs a value.`);
      return next;
    };
    switch (word) {
      case "--model":
        options.model = value().replace(/^experiential\//, "");
        break;
      case "--cwd":
        options.cwd = value();
        break;
      case "--tz":
        options.tz = value();
        break;
      case "--allow":
        options.allow.push(...value().split(",").map((tool) => tool.trim()).filter((tool) => tool !== ""));
        break;
      case "--budget": {
        const budget = Number(value().replace(/^\$/, ""));
        if (!Number.isFinite(budget) || budget <= 0 || budget > 1000) throw new Error("--budget is in USD, more than 0 and at most 1000.");
        options.budget = budget;
        break;
      }
      case "--max-turns": {
        const turns = Number(value());
        if (!Number.isInteger(turns) || turns < 1 || turns > 500) throw new Error("--max-turns is a whole number from 1 to 500.");
        options.maxTurns = turns;
        break;
      }
      case "--paused":
        options.paused = true;
        break;
      default:
        if (word.startsWith("--")) throw new Error(`Unknown option ${word}. See exp-code cron help.`);
        positional.push(word);
    }
  }
  if (positional.length < 2) throw new Error('Usage: exp-code cron add "<schedule>" "<prompt>" (quote each).');
  const prompt = positional[positional.length - 1]!;
  const schedule = positional.slice(0, -1).join(" ");
  if (prompt.trim() === "") throw new Error("The prompt is empty.");
  return { schedule, prompt, options };
}

function money(usd: number): string {
  return `$${usd < 0.01 && usd > 0 ? usd.toFixed(4) : usd.toFixed(2)}`;
}

/** One cron as lines for `list`. */
export function describeJob(job: CronJob, store: CronStore, now: number): string[] {
  const state = store.state(job.id);
  const plan = planCron(job, state, now);
  const running = store.runningHolder(job.id);
  const status = running !== undefined ? `running (process ${running.pid})` : job.paused ? "paused" : plan.next === undefined ? "no next run" : `next ${formatInstant(plan.next, job.timeZone, now)}`;
  const last = state.lastRun;
  const lastText = last === undefined ? "never ran" : `last ${formatInstant(last.startedAt, job.timeZone, now)}: ${last.status}, ${money(last.costUsd)}`;
  const prompt = job.prompt.length > 70 ? `${job.prompt.slice(0, 67)}...` : job.prompt;
  return [
    `${job.id}  ${describeCron(job.schedule)} (${job.schedule}, ${job.timeZone})  ${status}; ${lastText}`,
    `        "${prompt}" in ${job.cwd}${job.model === undefined ? "" : ` on ${job.model}`}; budget ${money(job.budgetUsd)}, ${job.maxTurns} turns${job.allowTools.length > 0 ? `; allows ${job.allowTools.join(",")}` : ""}`
  ];
}

/** One log entry as a line for `logs`. */
export function describeLogEntry(entry: CronLogEntry, timeZone: string): string {
  const when = new Date(entry.at).toLocaleString("en-US", { timeZone });
  switch (entry.kind) {
    case "missed":
      return `${when}  missed ${entry.count} earlier time${entry.count === 1 ? "" : "s"} (not run; only the newest runs)`;
    case "skipped":
      return `${when}  skipped: ${entry.reason}`;
    case "run": {
      const seconds = Math.round((entry.endedAt - entry.startedAt) / 1000);
      const head = `${when}  ${entry.trigger === "manual" ? "manual run" : "run"} ${entry.status} in ${seconds}s, ${entry.turns} model call${entry.turns === 1 ? "" : "s"}, ${money(entry.costUsd)}`;
      const lines = [head];
      if (entry.error) lines.push(`    ${entry.error}`);
      if (entry.summary) lines.push(`    ${entry.summary.split("\n")[0]!.slice(0, 160)}`);
      if (entry.sessionFile) lines.push(`    transcript: exp-code --session ${entry.sessionFile}`);
      return lines.join("\n");
    }
  }
}

function findJob(store: CronStore, id: string | undefined): CronJob {
  if (id === undefined) throw new Error("Name the cron by its id (exp-code cron list shows them).");
  const job = store.get(id);
  if (job === undefined) throw new Error(`No cron ${id}. exp-code cron list shows them.`);
  return job;
}

/** Run one `cron` subcommand. Returns the exit code; errors are printed through `out`. */
export async function executeCronCommand(words: string[], context: CronCommandContext): Promise<number> {
  const now = context.now ?? Date.now;
  const { store, out } = context;
  const [sub, ...rest] = words;
  if (sub !== undefined && context.refuse?.[sub] !== undefined) {
    out(context.refuse[sub]!);
    return 2;
  }
  try {
    switch (sub) {
      case undefined:
      case "list": {
        const jobs = store.list();
        if (jobs.length === 0) out("No crons yet. Add one: exp-code cron add \"every weekday at 9\" \"Summarize yesterday's commits\"");
        for (const job of jobs) for (const line of describeJob(job, store, now())) out(line);
        return 0;
      }
      case "add": {
        const { schedule, prompt, options } = parseAddArgs(rest);
        const spec = parseCronSpec(schedule);
        const timeZone = options.tz === undefined ? localTimeZone() : checkedTimeZone(options.tz);
        const job = store.add({
          schedule: spec.expression,
          timeZone,
          prompt,
          cwd: resolve(context.cwd, options.cwd ?? "."),
          ...(options.model === undefined ? {} : { model: options.model }),
          allowTools: options.allow,
          budgetUsd: options.budget ?? DEFAULT_BUDGET_USD,
          maxTurns: options.maxTurns ?? DEFAULT_MAX_TURNS,
          paused: options.paused
        });
        for (const line of describeJob(job, store, now())) out(line);
        out(`Added cron ${job.id}: ${spec.description}. It runs while an exp-code terminal UI is open; \`exp-code cron install\` also runs it when none is.`);
        return 0;
      }
      case "pause":
      case "resume": {
        const job = findJob(store, rest[0]);
        const paused = sub === "pause";
        store.save({ ...job, paused });
        // Times passed while paused are not caught up.
        if (!paused) store.saveState(job.id, { ...store.state(job.id), lastSlot: now() });
        out(`${paused ? "Paused" : "Resumed"} cron ${job.id}.`);
        return 0;
      }
      case "remove":
      case "rm": {
        const job = findJob(store, rest[0]);
        store.remove(job.id);
        out(`Removed cron ${job.id}.`);
        return 0;
      }
      case "run": {
        const job = findJob(store, rest[0]);
        if (context.runDeps === undefined) throw new Error("Running a cron is not available here.");
        out(`Running cron ${job.id} now...`);
        const outcome = await runLocked(job, now(), "manual", await context.runDeps());
        if (outcome.kind === "busy") {
          out(`Cron ${job.id} is already running (process ${outcome.pid}).`);
          return 1;
        }
        if (outcome.kind === "ran") {
          out(describeLogEntry({ kind: "run", at: now(), ...outcome.record }, job.timeZone));
          return outcome.record.status === "done" ? 0 : 1;
        }
        return 0;
      }
      case "logs":
      case "log": {
        let id: string | undefined;
        let count = 20;
        for (let index = 0; index < rest.length; index++) {
          if (rest[index] === "-n" || rest[index] === "--lines") count = Math.max(1, Number(rest[++index]) || 20);
          else id ??= rest[index];
        }
        const job = findJob(store, id);
        const entries = store.logs(job.id);
        if (entries.length === 0) out(`Cron ${job.id} has not run yet.`);
        for (const entry of entries.slice(-count)) out(describeLogEntry(entry, job.timeZone));
        return 0;
      }
      case "tick": {
        if (context.runDeps === undefined) throw new Error("Running crons is not available here.");
        const due = store.list().filter((job) => planCron(job, store.state(job.id), now()).due !== undefined);
        if (due.length === 0) return 0;
        const outcomes = await cronTick(await context.runDeps());
        for (const outcome of outcomes) {
          if (outcome.kind === "ran") out(`${new Date().toISOString()} cron ${outcome.id}: ${outcome.record.status}, ${money(outcome.record.costUsd)}${outcome.missed > 0 ? ` (${outcome.missed} earlier time(s) missed)` : ""}`);
          if (outcome.kind === "busy") out(`${new Date().toISOString()} cron ${outcome.id}: running in process ${outcome.pid}`);
        }
        return outcomes.some((outcome) => outcome.kind === "ran" && outcome.record.status === "error") ? 1 : 0;
      }
      case "install":
      case "uninstall": {
        if (context.install === undefined) throw new Error(`cron ${sub} is not available here.`);
        const lines = sub === "install" ? await installAgent(context.install) : await uninstallAgent(context.install);
        for (const line of lines) out(line);
        return 0;
      }
      case "help":
      case "--help":
      case "-h":
        out(CRON_HELP.trimEnd());
        return 0;
      default:
        out(`Unknown cron command "${sub}". See exp-code cron help.`);
        return 2;
    }
  } catch (error) {
    out(`exp-code cron: ${(error as Error).message}`);
    return 1;
  }
}
