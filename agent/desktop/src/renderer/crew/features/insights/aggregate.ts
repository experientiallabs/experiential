import type { RunRecord } from "../../../../main/crew-features/shell/ledger.js";
import type { RunEvent } from "../../../../shared.js";
import { teammateUsage } from "./trace.js";

/** What a run's events say beyond the ledger: tokens, tool calls, and credits by model. */
export interface RunFacts {
  inputTokens: number;
  outputTokens: number;
  /** Tool calls, hand-offs included. */
  tools: number;
  /** Credits and tokens per model, from the lead's responses and its teammates' reports. */
  byModel: Record<string, { credits: number; tokens: number }>;
}

/** One local day of the chart. */
export interface DayTotal { key: string; start: number; credits: number; tokens: number; runs: number }
export interface ShareRow { id: string; credits: number; tokens: number; runs: number }
/** Runs that used tools against runs that only chatted; `unknown` when a run's events could not be read. */
export interface RunMix { tools: { runs: number; credits: number }; chat: { runs: number; credits: number }; unknown: { runs: number; credits: number } }

export interface Insights {
  days: DayTotal[];
  total: { credits: number; tokens: number; runs: number };
  byBot: ShareRow[];
  byModel: ShareRow[];
  top: RunRecord[];
  mix: RunMix;
}

/** The facts of one run, from its events. */
export function runFacts(events: readonly RunEvent[]): RunFacts {
  const facts: RunFacts = { inputTokens: 0, outputTokens: 0, tools: 0, byModel: {} };
  const add = (model: string, credits: number, tokens: number) => {
    const entry = facts.byModel[model] ??= { credits: 0, tokens: 0 };
    entry.credits += credits; entry.tokens += tokens;
  };
  const subagents = new Map<string, string[]>();
  const outputs = new Map<string, string>();
  for (const event of events) {
    if (event.type === "turn") {
      const input = event.inputTokens + event.cachedInputTokens;
      facts.inputTokens += input; facts.outputTokens += event.outputTokens;
      add(event.model, event.costUsd && event.costUsd > 0 ? event.costUsd * 100 : 0, input + event.outputTokens);
    } else if (event.type === "tool_start") {
      facts.tools += 1;
      if (event.name === "subagent") {
        const tasks = Array.isArray(event.args.tasks) ? event.args.tasks as Array<{ model?: unknown }> : [];
        subagents.set(event.id, tasks.map((task) => typeof task.model === "string" ? task.model : ""));
      }
    } else if ((event.type === "tool_end" || event.type === "tool_update") && subagents.has(event.id)) outputs.set(event.id, event.output);
  }
  for (const [id, output] of outputs) {
    const models = [...output.matchAll(/^## Subagent \d+: .*\(([^,()]+), [a-z]+\)\s*$/gm)].map((match) => match[1]!);
    teammateUsage(output).forEach((usage, index) => {
      if (!usage) return;
      facts.inputTokens += usage.inputTokens; facts.outputTokens += usage.outputTokens;
      add(models[index] || subagents.get(id)?.[index] || "", usage.costUsd > 0 ? usage.costUsd * 100 : 0, usage.inputTokens + usage.outputTokens);
    });
  }
  return facts;
}

const dayKey = (at: number) => { const date = new Date(at); return `${date.getFullYear()}-${String(date.getMonth() + 1).padStart(2, "0")}-${String(date.getDate()).padStart(2, "0")}`; };
const round = (value: number) => Math.round(value * 1e4) / 1e4;

/**
 * Credits per local day over the last `days` days (today included), and the shares by bot, by model and by
 * kind of run. Credits by day, bot and kind are the ledger's; credits by model and every token count come
 * from the runs' events where they could be read.
 */
export function aggregate(runs: readonly RunRecord[], facts: ReadonlyMap<string, RunFacts>, now: number, days = 30): Insights {
  const today = new Date(now);
  const list: DayTotal[] = [];
  for (let back = days - 1; back >= 0; back -= 1) {
    const start = new Date(today.getFullYear(), today.getMonth(), today.getDate() - back).getTime();
    list.push({ key: dayKey(start), start, credits: 0, tokens: 0, runs: 0 });
  }
  const byDay = new Map(list.map((day) => [day.key, day]));
  const bots = new Map<string, ShareRow>(), models = new Map<string, ShareRow>();
  const mix: RunMix = { tools: { runs: 0, credits: 0 }, chat: { runs: 0, credits: 0 }, unknown: { runs: 0, credits: 0 } };
  const inWindow: RunRecord[] = [];
  const total = { credits: 0, tokens: 0, runs: 0 };
  for (const run of runs) {
    const day = byDay.get(dayKey(run.startedAt));
    if (!day) continue;
    inWindow.push(run);
    const fact = facts.get(run.runId);
    const tokens = fact ? fact.inputTokens + fact.outputTokens : 0;
    day.credits += run.credits; day.tokens += tokens; day.runs += 1;
    total.credits += run.credits; total.tokens += tokens; total.runs += 1;
    const bot = bots.get(run.botId) ?? { id: run.botId, credits: 0, tokens: 0, runs: 0 };
    bot.credits += run.credits; bot.tokens += tokens; bot.runs += 1; bots.set(run.botId, bot);
    const shares = fact && Object.keys(fact.byModel).length ? Object.entries(fact.byModel) : [[run.models[0] ?? "", { credits: run.credits, tokens }] as const];
    for (const [model, share] of shares) {
      const row = models.get(model) ?? { id: model, credits: 0, tokens: 0, runs: 0 };
      row.credits += share.credits; row.tokens += share.tokens; row.runs += 1; models.set(model, row);
    }
    const kind = !fact ? mix.unknown : fact.tools > 0 ? mix.tools : mix.chat;
    kind.runs += 1; kind.credits += run.credits;
  }
  const sorted = (rows: Iterable<ShareRow>) => [...rows].map((row) => ({ ...row, credits: round(row.credits) })).sort((a, b) => b.credits - a.credits || b.tokens - a.tokens || b.runs - a.runs);
  for (const day of list) day.credits = round(day.credits);
  for (const kind of [mix.tools, mix.chat, mix.unknown]) kind.credits = round(kind.credits);
  return {
    days: list, total: { ...total, credits: round(total.credits) },
    byBot: sorted(bots.values()), byModel: sorted(models.values()),
    top: inWindow.filter((run) => run.credits > 0).sort((a, b) => b.credits - a.credits).slice(0, 5),
    mix,
  };
}
