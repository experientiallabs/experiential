import type { RunEndStatus } from "../../../../../src/runner/protocol.js";
import type { CrewChat } from "../../../shared.js";
import type { CapPeriod, SpendCap } from "./settings.js";

/** One run of a bot or channel, as the spend ledger keeps it. Credits: 1 credit = 1 cent. */
export interface RunRecord {
  runId: string;
  conversationId: string;
  chat: CrewChat;
  /** The bot the run is charged to: the bot itself, or the channel member that answered. */
  botId: string;
  startedAt: number;
  endedAt?: number;
  status?: RunEndStatus;
  credits: number;
  /**
   * Credits by the bot that spent them: the answering bot's own responses, and each teammate's share
   * of the work handed to it. Absent on runs saved before the split (all of it is `botId`'s).
   */
  byBot?: Record<string, number>;
  /** Credits by the model that answered. Absent on runs saved before the split (all of it is `models[0]`'s). */
  byModel?: Record<string, number>;
  /** Model responses in the run. */
  turns: number;
  /** Tokens of the answering bot's own responses, input and output. Absent on runs saved before tokens were kept. */
  tokens?: number;
  /** The models that answered, as the gateway named them. */
  models: string[];
}
/** What one bot used in each window. */
export interface BotSpend {
  botId: string; today: number; month: number; total: number; runs: number;
  /** This month's model responses and tokens of the bot's own runs (a teammate's delegated share has no count). */
  turns: number; tokens: number;
}
/** Where a cap stands. `resetsAt` is null for an all-time cap. */
export interface CapStatus { cap: SpendCap; spent: number; reached: boolean; ratio: number; resetsAt: number | null }

/** The most runs the ledger keeps; older ones leave the run list but their credits stay in the totals. */
export const MAX_RUNS = 5000;

/** The start of the window a cap counts, in local time. */
export function periodStart(period: CapPeriod, now: number): number {
  const date = new Date(now);
  if (period === "day") return new Date(date.getFullYear(), date.getMonth(), date.getDate()).getTime();
  if (period === "month") return new Date(date.getFullYear(), date.getMonth(), 1).getTime();
  return 0;
}
/** When a cap's window starts over: the next local midnight or the next month's first day. */
export function periodEnd(period: CapPeriod, now: number): number | null {
  const date = new Date(now);
  if (period === "day") return new Date(date.getFullYear(), date.getMonth(), date.getDate() + 1).getTime();
  if (period === "month") return new Date(date.getFullYear(), date.getMonth() + 1, 1).getTime();
  return null;
}
const dayKey = (at: number) => { const date = new Date(at); return `${date.getFullYear()}-${String(date.getMonth() + 1).padStart(2, "0")}-${String(date.getDate()).padStart(2, "0")}`; };

export interface LedgerData { version: 1; runs: RunRecord[]; /** Credits of runs dropped from `runs`, by bot and local day. */ archived: Record<string, Record<string, number>> }

/** Credits each bot used, run by run, from the gateway's charge on each model response. */
export class SpendLedger {
  private runs: RunRecord[] = [];
  private archived: LedgerData["archived"] = {};
  private readonly byRun = new Map<string, RunRecord>();

  load(data: unknown): void {
    const value = data as Partial<LedgerData> | null;
    this.runs = Array.isArray(value?.runs) ? value.runs.filter((run): run is RunRecord => !!run && typeof run.runId === "string" && typeof run.botId === "string" && typeof run.credits === "number" && typeof run.startedAt === "number") : [];
    this.archived = value?.archived && typeof value.archived === "object" ? value.archived : {};
    this.byRun.clear();
    for (const run of this.runs) this.byRun.set(run.runId, run);
  }
  data(): LedgerData { return { version: 1, runs: this.runs, archived: this.archived }; }

  begin(run: Omit<RunRecord, "credits" | "turns" | "models">): void {
    if (this.byRun.has(run.runId)) return;
    const record: RunRecord = { ...run, credits: 0, turns: 0, models: [] };
    this.runs.push(record);
    this.byRun.set(record.runId, record);
    while (this.runs.length > MAX_RUNS) {
      const old = this.runs.shift()!;
      this.byRun.delete(old.runId);
      for (const [bot, credits] of Object.entries(old.byBot ?? { [old.botId]: old.credits })) {
        const days = this.archived[bot] ??= {};
        days[dayKey(old.startedAt)] = (days[dayKey(old.startedAt)] ?? 0) + credits;
      }
      const channel = old.chat.kind === "channel" ? this.archived[`channel:${old.chat.id}`] ??= {} : null;
      if (channel) channel[dayKey(old.startedAt)] = (channel[dayKey(old.startedAt)] ?? 0) + old.credits;
    }
  }
  /**
   * One charge in dollars as the gateway reports it: a model response of the answering bot, or (with
   * `botId` and `turn: false`) a teammate's delegated task.
   */
  charge(runId: string, costUsd: number | null, model?: string, botId?: string, turn = true, tokens = 0): boolean {
    const run = this.byRun.get(runId);
    if (!run) return false;
    if (turn) run.turns += 1;
    if (tokens > 0) run.tokens = (run.tokens ?? 0) + tokens;
    if (model && !run.models.includes(model)) run.models = [...run.models, model].slice(-8);
    if (typeof costUsd === "number" && Number.isFinite(costUsd) && costUsd > 0) {
      const credits = costUsd * 100;
      const round = (value: number) => Math.round(value * 1e6) / 1e6;
      run.credits = round(run.credits + credits);
      const byBot = run.byBot ??= {};
      const bot = botId ?? run.botId;
      byBot[bot] = round((byBot[bot] ?? 0) + credits);
      if (model) { const byModel = run.byModel ??= {}; byModel[model] = round((byModel[model] ?? 0) + credits); }
    }
    return true;
  }
  end(runId: string, status: RunEndStatus, at: number): RunRecord | undefined {
    const run = this.byRun.get(runId);
    if (run && run.endedAt === undefined) { run.endedAt = at; run.status = status; }
    return run;
  }
  run(runId: string): RunRecord | undefined { return this.byRun.get(runId); }
  recent(limit = 200): RunRecord[] { return this.runs.slice(-limit).reverse(); }
  /** Runs that started in `[since, until)`, newest first. */
  between(since: number, until: number): RunRecord[] { return this.runs.filter((run) => run.startedAt >= since && run.startedAt < until).reverse(); }

  /** Credits used since `since`: by one bot (its own share of every run), or by every bot when `botId` is null. */
  spent(botId: string | null, since: number): number {
    let total = 0;
    for (const run of this.runs) {
      if (run.startedAt < since) continue;
      total += botId === null ? run.credits : run.byBot ? run.byBot[botId] ?? 0 : run.botId === botId ? run.credits : 0;
    }
    const start = dayKey(since);
    for (const [bot, days] of Object.entries(this.archived)) {
      if (bot.startsWith("channel:") || (botId !== null && bot !== botId)) continue;
      for (const [day, credits] of Object.entries(days)) if (since === 0 || day >= start) total += credits;
    }
    return Math.round(total * 1e4) / 1e4;
  }
  /** Credits a channel's runs used since `since`, every member's share included. */
  spentInChannel(channelId: string, since: number): number {
    let total = 0;
    for (const run of this.runs) if (run.chat.kind === "channel" && run.chat.id === channelId && run.startedAt >= since) total += run.credits;
    const start = dayKey(since);
    for (const [day, credits] of Object.entries(this.archived[`channel:${channelId}`] ?? {})) if (since === 0 || day >= start) total += credits;
    return Math.round(total * 1e4) / 1e4;
  }
  channelCapStatus(channelId: string, cap: SpendCap, now: number): CapStatus {
    const spent = this.spentInChannel(channelId, periodStart(cap.period, now));
    return { cap, spent, reached: spent >= cap.credits, ratio: Math.min(1, spent / cap.credits), resetsAt: periodEnd(cap.period, now) };
  }
  capStatus(botId: string | null, cap: SpendCap, now: number): CapStatus {
    const spent = this.spent(botId, periodStart(cap.period, now));
    return { cap, spent, reached: spent >= cap.credits, ratio: Math.min(1, spent / cap.credits), resetsAt: periodEnd(cap.period, now) };
  }
  spendByBot(botIds: string[], now: number): BotSpend[] {
    const today = periodStart("day", now), month = periodStart("month", now);
    return botIds.map((botId) => {
      const own = this.runs.filter((run) => run.botId === botId && run.startedAt >= month);
      return { botId, today: this.spent(botId, today), month: this.spent(botId, month), total: this.spent(botId, 0),
        runs: this.runs.filter((run) => run.botId === botId || (run.byBot?.[botId] ?? 0) > 0).length,
        turns: own.reduce((sum, run) => sum + run.turns, 0), tokens: own.reduce((sum, run) => sum + (run.tokens ?? 0), 0) };
    });
  }
  /** The run list as CSV, newest last, for a spreadsheet: every run, or those that started in `[since, until)`. */
  csv(names: (botId: string) => string, since = 0, until = Number.POSITIVE_INFINITY): string {
    const quote = (value: string) => /[",\n]/.test(value) ? `"${value.replace(/"/g, '""')}"` : value;
    const rows = [["started", "ended", "bot", "kind", "status", "credits", "responses", "models"].join(",")];
    for (const run of this.runs) {
      if (run.startedAt < since || run.startedAt >= until) continue;
      rows.push([new Date(run.startedAt).toISOString(), run.endedAt ? new Date(run.endedAt).toISOString() : "", quote(names(run.botId)), run.chat.kind,
        run.status ?? "running", run.credits.toFixed(4), String(run.turns), quote(run.models.join(" "))].join(","));
    }
    return `${rows.join("\n")}\n`;
  }
}
