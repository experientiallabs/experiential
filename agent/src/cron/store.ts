/**
 * Where crons live: `<EXP_CODE_HOME>/crons/`.
 *
 * - `jobs/<id>.json`: what a cron is (schedule, prompt, folder, model, tool allow list, limits).
 *   One file per cron, so `exp-code cron add` in one terminal and `/cron pause` in another never
 *   overwrite each other's crons.
 * - `state/<id>.json`: the newest scheduled time it handled and its last run.
 * - `logs/<id>.jsonl`: one line per run, missed run or skip, newest last.
 * - `locks/<id>.lock`: held while one process runs the cron, so two processes (two terminals, or a
 *   terminal and the background agent `exp-code cron install` registers) never run it twice.
 * - `sessions/<id>/`: each run's transcript, a normal session file (`exp-code --session <file>`).
 *
 * Every write goes to a temporary file first and is renamed into place, so a crash never leaves a
 * half-written file.
 */

import { randomBytes } from "node:crypto";
import { appendFileSync, mkdirSync, readdirSync, readFileSync, renameSync, rmSync, statSync, unlinkSync, writeFileSync } from "node:fs";
import { hostname } from "node:os";
import { join } from "node:path";
import { holderAlive, processStartTime } from "../cli/session-lock.js";

/** A scheduled prompt. */
export interface CronJob {
  id: string;
  /** Five-field cron expression. */
  schedule: string;
  /** IANA time zone the schedule's wall-clock times are in. */
  timeZone: string;
  prompt: string;
  /** Folder the run works in. */
  cwd: string;
  /** Gateway model alias; unset runs on the default model. */
  model?: string;
  /** Tools that need approval which this cron may use anyway (`*` for all). */
  allowTools: string[];
  /** Most a run may spend, in USD of gateway credits. */
  budgetUsd: number;
  /** Most model calls a run may make. */
  maxTurns: number;
  paused: boolean;
  createdAt: number;
}

/** How a run ended. */
export type CronRunStatus = "done" | "error" | "budget" | "turns" | "aborted";

/** One run of a cron. */
export interface CronRunRecord {
  /** The scheduled time it ran for (for `run <id>`, when it was asked). */
  slot: number;
  trigger: "schedule" | "manual";
  startedAt: number;
  endedAt: number;
  status: CronRunStatus;
  costUsd: number;
  turns: number;
  sessionFile?: string;
  error?: string;
  /** The start of the final answer. */
  summary?: string;
}

export interface CronState {
  /** The newest scheduled time this cron has handled (run, or logged as missed). */
  lastSlot?: number;
  lastRun?: CronRunRecord;
}

/** One line of a cron's log. */
export type CronLogEntry =
  | ({ kind: "run"; at: number } & CronRunRecord)
  | { kind: "missed"; at: number; count: number; slots: number[] }
  | { kind: "skipped"; at: number; slot: number; reason: string };

/** Who holds a cron's run lock. */
export interface CronLockHolder {
  pid: number;
  startedAt: number;
  host: string;
  since: number;
}

export const DEFAULT_BUDGET_USD = 1;
export const DEFAULT_MAX_TURNS = 30;
/** Log lines kept per cron; older ones are dropped when the log grows past twice this. */
export const MAX_LOG_LINES = 500;
/** Run transcripts kept per cron; the oldest are removed. */
export const MAX_SESSIONS = 50;

function atomicWrite(path: string, text: string): void {
  const temporary = `${path}.${process.pid}.${randomBytes(4).toString("hex")}.tmp`;
  writeFileSync(temporary, text, { mode: 0o600 });
  renameSync(temporary, path);
}

function readJson(path: string): unknown {
  try {
    return JSON.parse(readFileSync(path, "utf8"));
  } catch {
    return undefined;
  }
}

/** A job read from disk, checked field by field; undefined when the file is not a cron. */
export function parseJob(value: unknown): CronJob | undefined {
  if (value === null || typeof value !== "object") return undefined;
  const job = value as Record<string, unknown>;
  if (typeof job.id !== "string" || typeof job.schedule !== "string" || typeof job.prompt !== "string" || typeof job.cwd !== "string") return undefined;
  return {
    id: job.id,
    schedule: job.schedule,
    timeZone: typeof job.timeZone === "string" ? job.timeZone : "UTC",
    prompt: job.prompt,
    cwd: job.cwd,
    ...(typeof job.model === "string" && job.model !== "" ? { model: job.model } : {}),
    allowTools: Array.isArray(job.allowTools) ? job.allowTools.filter((tool): tool is string => typeof tool === "string") : [],
    budgetUsd: typeof job.budgetUsd === "number" && job.budgetUsd > 0 ? job.budgetUsd : DEFAULT_BUDGET_USD,
    maxTurns: typeof job.maxTurns === "number" && job.maxTurns >= 1 ? Math.floor(job.maxTurns) : DEFAULT_MAX_TURNS,
    paused: job.paused === true,
    createdAt: typeof job.createdAt === "number" ? job.createdAt : 0
  };
}

export interface CronStoreOptions {
  /** `<EXP_CODE_HOME>/crons`. */
  dir: string;
  /** Whether a lock holder is still running (tests). */
  alive?: (holder: CronLockHolder) => boolean;
  now?: () => number;
}

/** The crons of one exp-code home. */
export class CronStore {
  readonly dir: string;
  private readonly alive: (holder: CronLockHolder) => boolean;
  private readonly now: () => number;

  constructor(options: CronStoreOptions) {
    this.dir = options.dir;
    this.alive = options.alive ?? ((holder) => holderAlive({ ...holder, sessionFile: "" }));
    this.now = options.now ?? Date.now;
  }

  private path(kind: "jobs" | "state" | "logs" | "locks", id: string): string {
    const extension = kind === "logs" ? "jsonl" : kind === "locks" ? "lock" : "json";
    return join(this.dir, kind, `${id}.${extension}`);
  }

  private ensure(kind: string): string {
    const dir = join(this.dir, kind);
    mkdirSync(dir, { recursive: true, mode: 0o700 });
    return dir;
  }

  /** Every cron, oldest first. */
  list(): CronJob[] {
    let names: string[];
    try {
      names = readdirSync(join(this.dir, "jobs"));
    } catch {
      return [];
    }
    return names
      .filter((name) => name.endsWith(".json"))
      .map((name) => parseJob(readJson(join(this.dir, "jobs", name))))
      .filter((job): job is CronJob => job !== undefined)
      .sort((a, b) => a.createdAt - b.createdAt || a.id.localeCompare(b.id));
  }

  /** A cron by id, or by a unique prefix of its id. */
  get(id: string): CronJob | undefined {
    const exact = parseJob(readJson(this.path("jobs", id)));
    if (exact !== undefined) return exact;
    if (!/^[a-z0-9]+$/.test(id)) return undefined;
    const matches = this.list().filter((job) => job.id.startsWith(id));
    return matches.length === 1 ? matches[0] : undefined;
  }

  /** Add a new cron and return it with its id. */
  add(job: Omit<CronJob, "id" | "createdAt" | "paused"> & { paused?: boolean }): CronJob {
    this.ensure("jobs");
    let id = randomBytes(3).toString("hex");
    while (this.get(id) !== undefined) id = randomBytes(3).toString("hex");
    const created: CronJob = { ...job, id, paused: job.paused ?? false, createdAt: this.now() };
    this.save(created);
    return created;
  }

  save(job: CronJob): void {
    this.ensure("jobs");
    atomicWrite(this.path("jobs", job.id), `${JSON.stringify(job, null, 2)}\n`);
  }

  /** Remove a cron with its state, log and transcripts. */
  remove(id: string): void {
    for (const kind of ["jobs", "state", "logs", "locks"] as const) {
      try {
        unlinkSync(this.path(kind, id));
      } catch {
        // Not there.
      }
    }
    rmSync(this.sessionDir(id), { recursive: true, force: true });
  }

  state(id: string): CronState {
    const value = readJson(this.path("state", id));
    if (value === null || typeof value !== "object") return {};
    const state = value as CronState;
    return { ...(typeof state.lastSlot === "number" ? { lastSlot: state.lastSlot } : {}), ...(state.lastRun !== undefined ? { lastRun: state.lastRun } : {}) };
  }

  saveState(id: string, state: CronState): void {
    this.ensure("state");
    atomicWrite(this.path("state", id), `${JSON.stringify(state, null, 2)}\n`);
  }

  /** Append one log line, trimming the log when it grows past twice its limit. */
  log(id: string, entry: CronLogEntry): void {
    this.ensure("logs");
    const path = this.path("logs", id);
    appendFileSync(path, `${JSON.stringify(entry)}\n`, { mode: 0o600 });
    try {
      if (statSync(path).size < 64 * 1024) return;
      const lines = readFileSync(path, "utf8").split("\n").filter((line) => line !== "");
      if (lines.length > 2 * MAX_LOG_LINES) atomicWrite(path, `${lines.slice(-MAX_LOG_LINES).join("\n")}\n`);
    } catch {
      // A failed trim keeps the longer log.
    }
  }

  /** A cron's log, oldest first. */
  logs(id: string): CronLogEntry[] {
    let text: string;
    try {
      text = readFileSync(this.path("logs", id), "utf8");
    } catch {
      return [];
    }
    const entries: CronLogEntry[] = [];
    for (const line of text.split("\n")) {
      if (line.trim() === "") continue;
      try {
        entries.push(JSON.parse(line) as CronLogEntry);
      } catch {
        // A line cut short by a crash.
      }
    }
    return entries;
  }

  /** Where a cron's run transcripts are written. */
  sessionDir(id: string): string {
    return join(this.dir, "sessions", id);
  }

  /** Keep the newest {@link MAX_SESSIONS} run transcripts of a cron. */
  pruneSessions(id: string, keep: number = MAX_SESSIONS): void {
    const dir = this.sessionDir(id);
    let files: { path: string; mtime: number }[];
    try {
      files = readdirSync(dir)
        .filter((name) => name.endsWith(".jsonl"))
        .map((name) => ({ path: join(dir, name), mtime: statSync(join(dir, name)).mtimeMs }));
    } catch {
      return;
    }
    files.sort((a, b) => b.mtime - a.mtime);
    for (const file of files.slice(keep)) rmSync(file.path, { force: true });
  }

  /**
   * Take the run lock of a cron. Returns a release function, or the live holder when another
   * process is running it. A lock whose process is gone is replaced.
   */
  lock(id: string): { release: () => void } | { holder: CronLockHolder } {
    this.ensure("locks");
    const path = this.path("locks", id);
    const self: CronLockHolder = { pid: process.pid, startedAt: processStartTime(process.pid) ?? Math.round(Date.now() - process.uptime() * 1000), host: hostname(), since: this.now() };
    for (let attempt = 0; attempt < 2; attempt++) {
      try {
        writeFileSync(path, `${JSON.stringify(self)}\n`, { flag: "wx", mode: 0o600 });
        return {
          release: () => {
            const holder = readJson(path) as Partial<CronLockHolder> | undefined;
            if (holder?.pid === self.pid && holder.host === self.host) rmSync(path, { force: true });
          }
        };
      } catch (error) {
        if ((error as NodeJS.ErrnoException).code !== "EEXIST") throw error;
      }
      const holder = readJson(path) as CronLockHolder | undefined;
      if (holder !== undefined && typeof holder.pid === "number" && this.alive(holder)) return { holder };
      rmSync(path, { force: true });
    }
    const holder = readJson(path) as CronLockHolder | undefined;
    return { holder: holder ?? { ...self, pid: -1 } };
  }

  /** The live holder of a cron's run lock, if any. */
  runningHolder(id: string): CronLockHolder | undefined {
    const holder = readJson(this.path("locks", id)) as CronLockHolder | undefined;
    if (holder === undefined || typeof holder.pid !== "number") return undefined;
    return this.alive(holder) ? holder : undefined;
  }
}
