import { execFile } from "node:child_process";
import { freemem, totalmem } from "node:os";
import type { CrewChat } from "../../shared.js";
import { cacheKinds } from "../crew/caches.js";
import { attachDecisionLog, DecisionLog, recordDecision, type Decision } from "../crew/decisions.js";
import { failureSignature, scanRuns, SCAN_WINDOW_MS, type HealthIssue, type RunFacts } from "../crew/health-scan.js";
import { runnerProcesses } from "../runner-processes.js";
import { startedInMs } from "../startup-timing.js";
import { defineCrewFeature, type CrewFeature, type CrewFeatureContext } from "./types.js";

/** One process of the app: Electron's own (from its metrics) and each bot's runner. */
export interface ProcessRow { pid: number; type: string; /** The bot or channel a runner works for. */ chat?: CrewChat; memoryKb: number; cpu: number }
export interface Performance {
  startedInMs: number | null;
  processes: ProcessRow[];
  memory: { freeMb: number; totalMb: number; /** Under 1 GB free (macOS keeps most memory in use as cache, so a share would read low all the time). */ pressure: boolean };
}
export interface BotCaches { botId: string; kinds: { id: string; bytes: number }[] }

export interface HealthApi {
  /** The issues found so far, newest first. */
  issues(): Promise<HealthIssue[]>;
  /** Scans the last half hour now; the list and how many were new. */
  scan(): Promise<{ issues: HealthIssue[]; added: number }>;
  clearIssues(): Promise<void>;
  decisions(): Promise<Decision[]>;
  performance(): Promise<Performance>;
  caches(): Promise<BotCaches[]>;
  /** Clears one kind of a bot's cache; refused while the bot works. */
  clearCache(botId: string, kind: string): Promise<BotCaches[]>;
}

export interface HealthFeatureOptions {
  /** Electron's process metrics; the app's own by default. */
  appMetrics?: () => Promise<{ pid: number; type: string; memory: { workingSetSize: number }; cpu: { percentCPUUsage: number } }[]>;
  /** Memory and CPU of other processes (the runners), by pid. */
  processStats?: (pids: number[]) => Promise<Map<number, { memoryKb: number; cpu: number }>>;
}

const psStats = (pids: number[]) => new Promise<Map<number, { memoryKb: number; cpu: number }>>((resolve) => {
  if (!pids.length) { resolve(new Map()); return; }
  execFile("ps", ["-o", "pid=,rss=,pcpu=", "-p", pids.join(",")], { timeout: 3000 }, (error, stdout) => {
    const stats = new Map<number, { memoryKb: number; cpu: number }>();
    if (!error) for (const line of stdout.split("\n")) {
      const [pid, rss, cpu] = line.trim().split(/\s+/).map(Number);
      if (pid && Number.isFinite(rss)) stats.set(pid, { memoryKb: rss!, cpu: Number.isFinite(cpu) ? cpu! : 0 });
    }
    resolve(stats);
  });
});

const ISSUES = "issues.json";
const DECISIONS = "decisions.json";

export function createHealthFeature(options: HealthFeatureOptions = {}): CrewFeature {
  const runs = new Map<string, RunFacts & { calls: Map<string, { name: string; args: unknown }> }>();
  let issues: HealthIssue[] = [];
  let context: CrewFeatureContext | null = null;
  let writing: Promise<unknown> = Promise.resolve();
  const save = (file: string, value: unknown) => { const ctx = context; if (!ctx) return; writing = writing.then(() => ctx.writeJson(file, value)).catch(() => {}); };
  const log = new DecisionLog((entries) => { save(DECISIONS, entries); context?.emit("decisions", null); });
  const prune = (now: number) => { for (const [id, run] of runs) if (run.endedAt !== undefined && now - run.endedAt > SCAN_WINDOW_MS) runs.delete(id); };
  const scan = () => {
    const now = Date.now();
    prune(now);
    const result = scanRuns([...runs.values()], issues, now);
    issues = result.issues;
    if (result.added) { save(ISSUES, issues); context?.emit("issues", result.added); }
    return result;
  };
  const botsOf = (ctx: CrewFeatureContext, botId: string) => {
    const bot = ctx.roster().bots.find((entry) => entry.id === botId);
    if (!bot) throw new Error("This bot no longer exists.");
    return bot;
  };
  const cachesOf = async (ctx: CrewFeatureContext): Promise<BotCaches[]> => Promise.all(ctx.roster().bots.map(async (bot) => ({
    botId: bot.id, kinds: await Promise.all(cacheKinds().map(async (kind) => ({ id: kind.id, bytes: await kind.size([bot.conversationId, ...bot.threads]).catch(() => 0) }))),
  })));

  return defineCrewFeature<HealthApi>({
    id: "health",
    title: "Health",
    async onReady(ctx) {
      context = ctx;
      const saved = await ctx.readJson<unknown>(ISSUES, []);
      issues = Array.isArray(saved) ? saved.filter((issue): issue is HealthIssue => !!issue && typeof (issue as HealthIssue).id === "string") : [];
      log.load(await ctx.readJson<unknown>(DECISIONS, []));
      attachDecisionLog(log);
    },
    onRunStart(run) { runs.set(run.runId, { ...run, startedAt: Date.now(), credits: 0, failures: {}, calls: new Map() }); },
    onRunEvents(run, events) {
      const facts = runs.get(run.runId);
      if (!facts) return;
      for (const event of events) {
        if (event.type === "tool_start") facts.calls.set(event.id, { name: event.name, args: event.args });
        else if (event.type === "tool_end" && event.isError) {
          const call = facts.calls.get(event.id);
          const signature = failureSignature(event.name, call?.args ?? null);
          const entry = facts.failures[signature] ?? { tool: event.name, count: 0 };
          facts.failures[signature] = { ...entry, count: entry.count + 1 };
        } else if (event.type === "turn" && typeof event.costUsd === "number") facts.credits += event.costUsd * 100;
        if (event.type === "tool_end") facts.calls.delete(event.id);
      }
    },
    onRunEnd(run) {
      const facts = runs.get(run.runId);
      if (!facts) return;
      facts.endedAt = Date.now();
      facts.status = run.status;
      facts.calls.clear();
      scan();
    },
    handlers: {
      issues: () => issues,
      scan: () => scan(),
      clearIssues: () => { issues = []; save(ISSUES, issues); },
      decisions: () => log.list(),
      performance: async () => {
        const metrics = await (options.appMetrics ?? (async () => (await import("electron")).app.getAppMetrics()))().catch(() => []);
        const runners = runnerProcesses();
        const stats = await (options.processStats ?? psStats)(runners.map((runner) => runner.pid));
        const ctx = context;
        const processes: ProcessRow[] = [
          ...metrics.map((metric) => ({ pid: metric.pid, type: metric.type.toLowerCase(), memoryKb: metric.memory.workingSetSize, cpu: Math.round(metric.cpu.percentCPUUsage * 10) / 10 })),
          ...runners.map((runner) => {
            const chat = ctx?.chatFor(runner.conversationId) ?? undefined;
            const stat = stats.get(runner.pid);
            return { pid: runner.pid, type: "runner", ...chat ? { chat } : {}, memoryKb: stat?.memoryKb ?? 0, cpu: stat?.cpu ?? 0 };
          }),
        ];
        const free = freemem(), total = totalmem();
        return { startedInMs: startedInMs(), processes, memory: { freeMb: Math.round(free / 1048576), totalMb: Math.round(total / 1048576), pressure: free < 1024 * 1048576 } };
      },
      caches: (ctx) => cachesOf(ctx),
      clearCache: async (ctx, botId, kindId) => {
        const bot = botsOf(ctx, String(botId));
        const kind = cacheKinds().find((entry) => entry.id === kindId);
        if (!kind) throw new Error("There is no such cache.");
        if ([bot.conversationId, ...bot.threads].some((id) => ctx.working(id))) throw new Error(`${bot.name} is working. Clear its cache when it is done.`);
        await kind.clear([bot.conversationId, ...bot.threads]);
        return cachesOf(ctx);
      },
    },
  });
}

export const health = createHealthFeature();
/** Re-exported for features that record a decision (routing, pauses, caps, approvals). */
export { recordDecision };
