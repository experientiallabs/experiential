import { randomUUID } from "node:crypto";
import type { CrewFeatureContext } from "./types.js";

/** A swarm the bot proposed, waiting for the person's Run (as written or edited) or Cancel on its card. */
export interface SwarmPlan { id: string; conversationId: string; botId: string; task: string; instructions: string; items: string[]; parallel: number }
/** The person's answer: Run (with the parts and instructions they may have edited, and how many at once) or Cancel. */
export interface SwarmDecision { run: boolean; items?: unknown; instructions?: unknown; parallel?: unknown }
/** The most parts that run at once. */
export const MAX_PARALLEL = 8;
const FILE = "swarm.json";

const pending = new Map<string, { plan: SwarmPlan; answer(decision: SwarmDecision): void }>();

/** The plans waiting in a conversation, for a card drawn after a reload. */
export function plansOf(conversationId: string): SwarmPlan[] {
  return [...pending.values()].filter((entry) => entry.plan.conversationId === conversationId).map((entry) => structuredClone(entry.plan));
}

/** Shows the plan on the chat's card and waits for Run or Cancel; a stopped turn withdraws it. */
export function proposePlan(ctx: CrewFeatureContext, plan: Omit<SwarmPlan, "id">, signal: AbortSignal): Promise<{ plan: SwarmPlan; decision: SwarmDecision }> {
  const entry: SwarmPlan = { ...plan, id: randomUUID() };
  return new Promise((resolve, reject) => {
    const settle = () => { signal.removeEventListener("abort", stop); pending.delete(entry.id); ctx.emit("swarm-plan", { conversationId: entry.conversationId, id: entry.id, open: false }); };
    const stop = () => { settle(); reject(new Error("The swarm was stopped before it ran.")); };
    if (signal.aborted) { stop(); return; }
    signal.addEventListener("abort", stop, { once: true });
    pending.set(entry.id, { plan: entry, answer: (decision) => { settle(); resolve({ plan: entry, decision }); } });
    ctx.emit("swarm-plan", { conversationId: entry.conversationId, id: entry.id, open: true, plan: entry });
  });
}

/** The person's Run or Cancel on a waiting plan. */
export function decidePlan(id: unknown, decision: unknown): void {
  const entry = typeof id === "string" ? pending.get(id) : undefined;
  if (!entry) throw new Error("This swarm already started or was stopped.");
  const value = (decision ?? {}) as SwarmDecision;
  if (typeof value.run !== "boolean") throw new Error("Choose Run or Cancel.");
  entry.answer(value);
}

/** A bot's "at once" choice, kept with Crew's data so it survives a restart. */
export async function savedParallel(ctx: CrewFeatureContext, botId: string, fallback: number): Promise<number> {
  const saved = await ctx.readJson<Record<string, unknown>>(FILE, {});
  const value = saved[botId];
  return typeof value === "number" && Number.isInteger(value) && value >= 1 && value <= MAX_PARALLEL ? value : fallback;
}
export async function saveParallel(ctx: CrewFeatureContext, botId: string, parallel: number): Promise<void> {
  const saved = await ctx.readJson<Record<string, unknown>>(FILE, {});
  await ctx.writeJson(FILE, { ...saved, [botId]: parallel });
}

/** Runs `tasks` with at most `limit` at a time, each settled in its own place. */
export async function runPooled<T>(tasks: readonly (() => Promise<T>)[], limit: number): Promise<PromiseSettledResult<T>[]> {
  const results: PromiseSettledResult<T>[] = new Array(tasks.length);
  let next = 0;
  const worker = async () => {
    while (next < tasks.length) {
      const index = next++;
      try { results[index] = { status: "fulfilled", value: await tasks[index]!() }; }
      catch (reason) { results[index] = { status: "rejected", reason }; }
    }
  };
  await Promise.all(Array.from({ length: Math.max(1, Math.min(limit, tasks.length)) }, worker));
  return results;
}
