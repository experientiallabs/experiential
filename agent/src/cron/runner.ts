/**
 * Running crons: one run of one cron (`runCronRun`), and a tick that runs every cron that is due
 * (`cronTick`), from the terminal UI's scheduler or `exp-code cron tick`.
 *
 * A run holds the cron's lock (store.ts) for its whole length, so no other process starts it
 * twice; the tick re-reads the cron's state under the lock and skips a time another process has
 * already handled. A run stops when it spends its credit budget (checked after each model call,
 * so the last call can go past it) or makes its maximum number of model calls. Every run is
 * logged with its status, cost and transcript, and the transcripts are pruned to the newest 50.
 */

import type { AssistantMessage } from "@earendil-works/pi-ai";
import type { AgentSessionEvent } from "@earendil-works/pi-coding-agent";
import { planCron } from "./plan.js";
import type { CronSessionHandle } from "./session.js";
import type { CronJob, CronRunRecord, CronRunStatus, CronStore } from "./store.js";

/** What a run needs from its host. */
export interface CronRunDeps {
  store: CronStore;
  /** Build the session a run works in (session.ts's createCronSession, or a test double). */
  createSession: (job: CronJob, sessionDir: string) => Promise<CronSessionHandle>;
  /** Called once the session exists, before the prompt (the terminal UI shows it in its crons tab). */
  onSession?: (job: CronJob, handle: CronSessionHandle) => void | Promise<void>;
  /** Whether the host keeps the session (the terminal UI shows it in its crons tab); otherwise it is disposed after the run. */
  keepSession?: (handle: CronSessionHandle) => boolean;
  now?: () => number;
}

function lastAssistantText(messages: readonly unknown[]): string {
  for (let index = messages.length - 1; index >= 0; index -= 1) {
    const message = messages[index] as { role?: string; content?: unknown };
    if (message.role !== "assistant" || !Array.isArray(message.content)) continue;
    const text = message.content
      .filter((part): part is { type: "text"; text: string } => (part as { type?: string }).type === "text")
      .map((part) => part.text)
      .join("")
      .trim();
    if (text !== "") return text;
  }
  return "";
}

/**
 * Run one cron now, holding no lock (the caller holds it). Never throws for the run's own
 * failures: they are the record's status.
 */
export async function runCronRun(job: CronJob, slot: number, trigger: CronRunRecord["trigger"], deps: CronRunDeps): Promise<CronRunRecord> {
  const now = deps.now ?? Date.now;
  const startedAt = now();
  let costUsd = 0;
  let turns = 0;
  let stopped: CronRunStatus | undefined;
  let error: string | undefined;
  let handle: CronSessionHandle | undefined;
  try {
    handle = await deps.createSession(job, deps.store.sessionDir(job.id));
    const { session } = handle;
    session.subscribe((event: AgentSessionEvent) => {
      if (event.type !== "message_end" || event.message.role !== "assistant") return;
      const assistant = event.message as AssistantMessage;
      // The message a stop cuts short is not another model call.
      if (assistant.stopReason === "aborted" && stopped !== undefined) return;
      turns += 1;
      if (assistant.usage.cost.totalFromProvider) costUsd += assistant.usage.cost.total;
      error = assistant.stopReason === "error" ? (assistant.errorMessage ?? "The model call failed.") : undefined;
      if (assistant.stopReason === "aborted") stopped ??= "aborted";
      const more = assistant.stopReason === "toolUse";
      if (more && costUsd >= job.budgetUsd) {
        stopped ??= "budget";
        void session.abort();
      } else if (more && turns >= job.maxTurns) {
        stopped ??= "turns";
        void session.abort();
      }
    });
    await deps.onSession?.(job, handle);
    await session.prompt(job.prompt);
    const summary = lastAssistantText(session.messages).slice(0, 2000);
    const status: CronRunStatus = stopped ?? (error !== undefined ? "error" : "done");
    const detail =
      status === "budget" ? `Stopped after spending $${costUsd.toFixed(4)} of its $${job.budgetUsd.toFixed(2)} budget.` : status === "turns" ? `Stopped after ${turns} model calls (its limit).` : error;
    return {
      slot,
      trigger,
      startedAt,
      endedAt: now(),
      status,
      costUsd,
      turns,
      ...(session.sessionFile === undefined ? {} : { sessionFile: session.sessionFile }),
      ...(detail === undefined ? {} : { error: detail }),
      ...(summary === "" ? {} : { summary })
    };
  } catch (thrown) {
    const message = thrown instanceof Error ? thrown.message : String(thrown);
    const sessionFile = handle?.session.sessionFile;
    return { slot, trigger, startedAt, endedAt: now(), status: stopped ?? "error", costUsd, turns, error: message, ...(sessionFile === undefined ? {} : { sessionFile }) };
  } finally {
    if (handle !== undefined && deps.keepSession?.(handle) !== true) handle.session.dispose();
  }
}

/** The outcome of one cron in a tick. */
export type CronTickOutcome =
  | { id: string; kind: "ran"; record: CronRunRecord; missed: number }
  | { id: string; kind: "busy"; pid: number }
  | { id: string; kind: "idle" };

/**
 * Run a cron now under its lock and record the run. `slot` is the scheduled time (a manual run
 * passes the current time and leaves the schedule's state alone).
 */
export async function runLocked(job: CronJob, slot: number, trigger: CronRunRecord["trigger"], deps: CronRunDeps): Promise<CronTickOutcome> {
  const lock = deps.store.lock(job.id);
  if ("holder" in lock) return { id: job.id, kind: "busy", pid: lock.holder.pid };
  try {
    return await runUnderLock(job, slot, trigger, deps);
  } finally {
    lock.release();
  }
}

async function runUnderLock(job: CronJob, slot: number, trigger: CronRunRecord["trigger"], deps: CronRunDeps): Promise<CronTickOutcome> {
  const now = deps.now ?? Date.now;
  let missed = 0;
  if (trigger === "schedule") {
    // Another process may have run this time while we waited for the lock.
    const fresh = deps.store.get(job.id);
    if (fresh === undefined || fresh.paused) return { id: job.id, kind: "idle" };
    const plan = planCron(fresh, deps.store.state(job.id), now());
    if (plan.due === undefined || plan.due < slot) return { id: job.id, kind: "idle" };
    slot = plan.due;
    missed = plan.missedCount;
    if (plan.missedCount > 0) deps.store.log(job.id, { kind: "missed", at: now(), count: plan.missedCount, slots: plan.missed });
    // Mark the time as handled before running, so a crash mid-run never runs it again.
    deps.store.saveState(job.id, { ...deps.store.state(job.id), lastSlot: slot });
  }
  const record = await runCronRun(job, slot, trigger, deps);
  deps.store.log(job.id, { kind: "run", at: now(), ...record });
  deps.store.saveState(job.id, { ...deps.store.state(job.id), lastRun: record });
  deps.store.pruneSessions(job.id);
  return { id: job.id, kind: "ran", record, missed };
}

/** Run every cron that is due, one after another. */
export async function cronTick(deps: CronRunDeps): Promise<CronTickOutcome[]> {
  const now = deps.now ?? Date.now;
  const outcomes: CronTickOutcome[] = [];
  for (const job of deps.store.list()) {
    const plan = planCron(job, deps.store.state(job.id), now());
    if (plan.due === undefined) {
      outcomes.push({ id: job.id, kind: "idle" });
      continue;
    }
    outcomes.push(await runLocked(job, plan.due, "schedule", deps));
  }
  return outcomes;
}
