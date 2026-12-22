import { execFile } from "node:child_process";
import { randomUUID } from "node:crypto";
import { stat } from "node:fs/promises";
import { isAbsolute } from "node:path";
import type { CrewChat, CrewRoster } from "../../../crew-types.js";
import { conversationOf, type AutomationEngine } from "./engine.js";
import { formatInstant } from "./schedule.js";
import type { AutomationStore } from "./store.js";
import { CHECK_BACK_LIMITS, WAIT_LIMITS, type Wait, type WaitCondition } from "./types.js";

/** How each wait kind is checked. Injected for tests. */
export interface WaitProbes {
  url(url: string, text: string | undefined, signal: AbortSignal): Promise<boolean>;
  file(path: string): Promise<boolean>;
  /** Whether a process is still running, by pid or by name. */
  process(pid: number | undefined, name: string | undefined): Promise<boolean>;
  /** A file's modified time, or null when it is not there. */
  mtime?(path: string): Promise<number | null>;
}

export const localProbes: WaitProbes = {
  async url(url, text, signal) {
    const response = await fetch(url, { signal: AbortSignal.any([signal, AbortSignal.timeout(10_000)]), redirect: "follow" });
    if (!response.ok) return false;
    return !text || (await response.text()).slice(0, 2_000_000).includes(text);
  },
  async file(path) {
    try { await stat(path); return true; } catch { return false; }
  },
  async mtime(path) {
    try { return (await stat(path)).mtimeMs; } catch { return null; }
  },
  async process(pid, name) {
    if (pid !== undefined) {
      try { process.kill(pid, 0); return true; } catch (error) { return (error as NodeJS.ErrnoException).code === "EPERM"; }
    }
    const list = await new Promise<string>((resolve, reject) => execFile("ps", ["-A", "-o", "comm="], { timeout: 5000, maxBuffer: 4_000_000 }, (error, out) => error ? reject(new Error("Process waits need the ps command, which is unavailable here.")) : resolve(out)));
    return list.split("\n").some((line) => line.trim().split("/").at(-1) === name);
  },
};

const HOUR = 60 * 60_000;
/** URLs are checked at most every two minutes; files, processes and conversations every 30 seconds. */
const SLOW_MS = 2 * 60_000;

/** Whether a request wait holds, cannot hold any more (a request it needed failed), or still waits. */
export function requestVerdict(condition: Extract<WaitCondition, { kind: "request" }>): "held" | "failed" | "waiting" {
  const outcomes = condition.targets.map((target) => condition.ended?.[target.conversationId]);
  const good = (outcome: "succeeded" | "failed" | undefined) => outcome !== undefined && (condition.until === "settled" || outcome === "succeeded");
  if (condition.mode === "any") {
    if (outcomes.some(good)) return "held";
    return outcomes.every((outcome) => outcome !== undefined) ? "failed" : "waiting";
  }
  if (outcomes.every(good)) return "held";
  return outcomes.some((outcome) => outcome !== undefined && !good(outcome)) ? "failed" : "waiting";
}

/** Checks a wait from a tool call, or throws a readable error. */
export function checkedCondition(input: Record<string, unknown>, roster: CrewRoster): WaitCondition {
  switch (input.kind) {
    case "url-missing": return { ...checkedCondition({ ...input, kind: "url" }, roster), missing: true } as WaitCondition;
    case "file-missing": return { ...checkedCondition({ ...input, kind: "file" }, roster), missing: true } as WaitCondition;
    case "file-changed": return { ...checkedCondition({ ...input, kind: "file" }, roster), changed: true } as WaitCondition;
    case "process-running": return { ...checkedCondition({ ...input, kind: "process" }, roster), running: true } as WaitCondition;
    case "thread-idle": {
      const id = typeof input.thread === "string" && /^[\w-]{8,80}$/.test(input.thread) ? input.thread : "";
      if (!id) throw new Error("Name the thread (its id) whose work to wait for.");
      return { kind: "thread", conversationId: id };
    }
    case "url": {
      const url = typeof input.url === "string" ? input.url.trim() : "";
      let parsed: URL;
      try { parsed = new URL(url); } catch { throw new Error("Give the http or https address to watch."); }
      if (!/^https?:$/.test(parsed.protocol)) throw new Error("Only http and https addresses can be watched.");
      const text = typeof input.text === "string" && input.text.trim() ? input.text.trim().slice(0, 200) : undefined;
      return { kind: "url", url: parsed.href, ...(text ? { text } : {}) };
    }
    case "file": {
      if (typeof input.path !== "string" || !isAbsolute(input.path)) throw new Error("Give the full path of the file to wait for.");
      return { kind: "file", path: input.path };
    }
    case "process": {
      const pid = typeof input.pid === "number" && Number.isInteger(input.pid) && input.pid > 1 ? input.pid : undefined;
      const name = typeof input.process === "string" && /^[\w .+-]{1,64}$/.test(input.process) ? input.process : undefined;
      if (!pid && !name) throw new Error("Give the process id or its name.");
      return { kind: "process", ...(pid ? { pid } : {}), ...(name ? { name } : {}) };
    }
    case "conversation": {
      const bot = roster.bots.find((entry) => entry.id === input.bot || entry.name.toLowerCase() === String(input.bot ?? "").toLowerCase());
      if (!bot) throw new Error("Name the bot whose current work to wait for.");
      return { kind: "conversation", botId: bot.id };
    }
    case "request": {
      const ids = (Array.isArray(input.threads) ? input.threads : [input.thread]).filter((id): id is string => typeof id === "string" && /^[\w-]{8,80}$/.test(id));
      if (!ids.length || ids.length > 10) throw new Error("Name one to ten threads (their ids) whose requests to wait for.");
      const runId = typeof input.run_id === "string" && ids.length === 1 ? input.run_id : undefined;
      return { kind: "request", targets: [...new Set(ids)].map((conversationId) => ({ conversationId, ...(runId ? { runId } : {}) })),
        until: input.until === "settled" ? "settled" : "succeeded", mode: input.mode === "any" ? "any" : "all" };
    }
    default: throw new Error("Choose what to wait for: url, url-missing, file, file-missing, file-changed, process, process-running, conversation, thread-idle or request.");
  }
}

export function describeCondition(condition: WaitCondition, roster: CrewRoster): string {
  switch (condition.kind) {
    case "time": return "the time comes";
    case "url": return condition.missing ? (condition.text ? `${condition.url} no longer shows "${condition.text}"` : `${condition.url} stops answering`)
      : condition.text ? `${condition.url} shows "${condition.text}"` : `${condition.url} answers`;
    case "file": return condition.changed ? `${condition.path} changes` : condition.missing ? `${condition.path} is gone` : `${condition.path} exists`;
    case "process": return `process ${condition.pid ?? condition.name} ${condition.running ? "starts" : "ends"}`;
    case "thread": return "the thread has nothing running";
    case "conversation": return `${roster.bots.find((bot) => bot.id === condition.botId)?.name ?? "the bot"} finishes its current work`;
    case "request": return `${condition.mode === "any" && condition.targets.length > 1 ? "one of " : ""}${condition.targets.length === 1 ? "the request in thread" : `the requests in ${condition.targets.length} threads`} ${condition.until === "settled" ? "ends" : "succeeds"}`;
  }
}

/** Check-backs and waits: no model call happens until a condition holds or the wait times out. */
export class WaitWatcher {
  private readonly lastChecked = new Map<string, number>();
  private readonly checking = new Set<string>();
  private readonly abort = new AbortController();
  private timer?: ReturnType<typeof setInterval>;

  constructor(private readonly store: AutomationStore, private readonly engine: AutomationEngine, private readonly host: {
    now(): number; roster(): CrewRoster; working(conversationId: string): boolean; changed(): void; report(problem: string): void;
    /** GP-06: tells the person a wait is over (info), or that its follow-up could not start. */
    notify?(title: string, body: string, chat: CrewChat, kind: "info" | "failed"): void;
  }, private readonly probes: WaitProbes = localProbes) {}

  start(): void {
    this.timer = setInterval(() => void this.tick(), 15_000);
    this.timer.unref?.();
    void this.tick();
  }
  close(): void { clearInterval(this.timer); this.abort.abort(); }

  async add(input: { chat: CrewChat; botId: string; label: string; condition: WaitCondition; followUp: string; hours: number }): Promise<Wait> {
    const label = input.label.trim().slice(0, 120);
    if (!label) throw new Error("Name what you are waiting for.");
    const checkBack = input.condition.kind === "time";
    const maxHours = checkBack ? CHECK_BACK_LIMITS.maxDays * 24 : WAIT_LIMITS.maxHours;
    if (!(input.hours >= WAIT_LIMITS.minHours && input.hours <= maxHours)) throw new Error(checkBack ? `Check back between one minute and ${CHECK_BACK_LIMITS.maxDays} days from now.` : `A wait lasts from one minute to ${WAIT_LIMITS.maxHours} hours.`);
    if (checkBack && this.store.waits.filter((wait) => wait.condition.kind === "time" && wait.chat.kind === input.chat.kind && wait.chat.id === input.chat.id).length >= CHECK_BACK_LIMITS.perChat) {
      throw new Error(`This chat already has ${CHECK_BACK_LIMITS.perChat} check-backs. Cancel one first.`);
    }
    if (this.store.waits.filter((wait) => wait.botId === input.botId).length >= WAIT_LIMITS.perBot) throw new Error(`This bot already has ${WAIT_LIMITS.perBot} open waits. Cancel one first.`);
    if (this.store.waits.length >= WAIT_LIMITS.total) throw new Error(`There are already ${WAIT_LIMITS.total} open waits. Cancel one first.`);
    const now = this.host.now();
    const endsAt = input.condition.kind === "time" ? input.condition.at : now + Math.round(input.hours * HOUR);
    if (checkBack && (endsAt <= now || endsAt > now + maxHours * HOUR)) throw new Error(`Check back between one minute and ${CHECK_BACK_LIMITS.maxDays} days from now.`);
    // A file wait for a change keeps the time it was modified when the wait began.
    if (input.condition.kind === "file" && input.condition.changed && input.condition.baseline === undefined) input.condition.baseline = (await this.probes.mtime?.(input.condition.path)) ?? null;
    const wait: Wait = { id: randomUUID(), chat: input.chat, botId: input.botId, label, condition: input.condition, followUp: input.followUp.trim().slice(0, 2000), createdAt: now, endsAt, checks: 0 };
    this.store.waits.push(wait);
    await this.store.saveWaits();
    this.host.changed();
    return wait;
  }

  async cancel(id: unknown): Promise<Wait> {
    const wait = this.store.waits.find((entry) => entry.id === id);
    if (!wait) throw new Error("This wait has already ended.");
    this.store.waits = this.store.waits.filter((entry) => entry !== wait);
    await this.store.saveWaits();
    this.host.changed();
    return wait;
  }

  private async holds(wait: Wait, now: number): Promise<boolean> {
    const condition = wait.condition;
    switch (condition.kind) {
      case "time": return condition.at <= now;
      case "url": {
        const shows = await this.probes.url(condition.url, condition.text, this.abort.signal).catch((error: Error) => { if (condition.missing) return false; throw error; });
        return condition.missing ? !shows : shows;
      }
      case "file": {
        if (condition.changed) return ((await this.probes.mtime?.(condition.path)) ?? null) !== (condition.baseline ?? null);
        const there = await this.probes.file(condition.path);
        return condition.missing ? !there : there;
      }
      case "process": {
        const runs = await this.probes.process(condition.pid, condition.name);
        return condition.running ? runs : !runs;
      }
      case "thread": return !this.host.working(condition.conversationId);
      case "conversation": {
        const id = conversationOf(this.host.roster(), { kind: "bot", id: condition.botId });
        return !id || !this.host.working(id);
      }
      case "request": return requestVerdict(condition) === "held";
    }
  }

  /**
   * D-040: a run ended; a request wait naming its conversation hears how. One that holds starts its
   * follow-up now; a `succeeded` wait whose request failed ends without a turn.
   */
  async runEnded(conversationId: string, runId: string, status: string): Promise<void> {
    let changed = false;
    for (const wait of [...this.store.waits]) {
      const condition = wait.condition;
      if (condition.kind !== "request") continue;
      const target = condition.targets.find((entry) => entry.conversationId === conversationId && (!entry.runId || entry.runId === runId));
      if (!target || condition.ended?.[target.conversationId] || this.checking.has(wait.id)) continue;
      condition.ended = { ...condition.ended, [target.conversationId]: status === "complete" ? "succeeded" : "failed" };
      changed = true;
      const verdict = requestVerdict(condition);
      if (verdict === "held") await this.finish(wait, true, this.host.now());
      else if (verdict === "failed") {
        this.store.waits = this.store.waits.filter((entry) => entry.id !== wait.id);
        this.host.notify?.("Wait ended", `${wait.label}: a request it waited for did not succeed.`, wait.chat, "info");
      }
    }
    if (changed) { await this.store.saveWaits(); this.host.changed(); }
  }

  /** Checks each open wait that is due for a check, and starts the follow-up of those that hold or ended. */
  async tick(): Promise<void> {
    const now = this.host.now();
    let changed = false;
    await Promise.all(this.store.waits.map(async (wait) => {
      if (this.checking.has(wait.id)) return;
      const spacing = wait.condition.kind === "url" ? SLOW_MS : 0;
      if (wait.condition.kind !== "time" && now - (this.lastChecked.get(wait.id) ?? 0) < spacing) return;
      this.checking.add(wait.id);
      try {
        let held = false;
        try {
          held = await this.holds(wait, now);
          if (wait.problem) { delete wait.problem; changed = true; }
        } catch (error) {
          wait.problem = (error as Error).message.slice(0, 200);
          changed = true;
        }
        this.lastChecked.set(wait.id, now);
        if (wait.condition.kind !== "time") { wait.checks += 1; changed = true; }
        const timedOut = !held && now >= wait.endsAt;
        if (held || timedOut) { await this.finish(wait, held, now); changed = true; }
      } finally { this.checking.delete(wait.id); }
    }));
    if (changed) { await this.store.saveWaits(); this.host.changed(); }
  }

  private async finish(wait: Wait, held: boolean, now: number): Promise<void> {
    const roster = this.host.roster();
    const zone = Intl.DateTimeFormat().resolvedOptions().timeZone;
    const check = wait.condition.kind === "time";
    const head = check
      ? `You asked to check back now (${formatInstant(now, zone, now)}): ${wait.label}.`
      : held ? `The wait "${wait.label}" is over: ${describeCondition(wait.condition, roster)}.`
        : `The wait "${wait.label}" timed out after ${Math.round((wait.endsAt - wait.createdAt) / HOUR)} hours without ${describeCondition(wait.condition, roster)}.`;
    const prompt = [head, wait.followUp ? `Your note: ${wait.followUp}` : "", "Nobody is watching this turn. Tell the user what changed, or reply only NOTHING NEW."].filter(Boolean).join("\n\n");
    this.store.waits = this.store.waits.filter((entry) => entry.id !== wait.id);
    const run = await this.engine.followUp({ id: wait.id, name: wait.label, chat: wait.chat, cause: check ? "check-back" : "wait", dueAt: now, prompt });
    if (!run) {
      this.host.report(`The follow-up for "${wait.label}" could not start: its bot no longer exists.`);
      this.host.notify?.("Couldn't start a follow-up", wait.label, wait.chat, "failed");
    } else if (!check) this.host.notify?.(held ? "Wait is over" : "Wait timed out", `${wait.label}: ${describeCondition(wait.condition, roster)}`, wait.chat, "info");
  }
}
