import { randomUUID } from "node:crypto";
import { crewAgentName, type CrewBot } from "../../shared.js";
import { COORDINATION_MODES, pausedBotIds, type Coordination, type Department, type HandOff } from "../../crew-departments.js";
import type { CrewFeatureContext, CrewRunPlan, CrewTool } from "./types.js";

const COORDINATION_FILE = "coordination.json";
const HANDOFFS_FILE = "handoffs.json";
const MAX_HANDOFFS = 200;
export const DEFAULT_COORDINATION: Coordination = { mode: "none", links: [] };

/** Reads the saved coordination setting, falling back to "each department works on its own". */
export async function readCoordination(ctx: CrewFeatureContext): Promise<Coordination> {
  const saved = await ctx.readJson<Partial<Coordination>>(COORDINATION_FILE, {});
  const mode = COORDINATION_MODES.includes(saved.mode as Coordination["mode"]) ? saved.mode as Coordination["mode"] : DEFAULT_COORDINATION.mode;
  const links = Array.isArray(saved.links) ? saved.links.filter((pair): pair is [string, string] => Array.isArray(pair) && pair.length === 2 && pair.every((id) => typeof id === "string")) : [];
  return { mode, links };
}

/** Checks and saves a coordination setting; links name existing departments, in pairs. */
export async function writeCoordination(ctx: CrewFeatureContext, value: unknown, departments: readonly Department[]): Promise<Coordination> {
  const next = (value ?? {}) as Partial<Coordination>;
  if (!COORDINATION_MODES.includes(next.mode as Coordination["mode"])) throw new Error("Choose how departments hand work to each other.");
  const ids = new Set(departments.map((entry) => entry.id));
  const links = Array.isArray(next.links) ? next.links : [];
  if (!links.every((pair) => Array.isArray(pair) && pair.length === 2 && pair[0] !== pair[1] && pair.every((id) => typeof id === "string" && ids.has(id)))) throw new Error("Link two different departments.");
  const saved: Coordination = { mode: next.mode as Coordination["mode"], links: links.map((pair) => [...pair].sort() as [string, string]) };
  await ctx.writeJson(COORDINATION_FILE, saved);
  return saved;
}

/** Whether two departments may coordinate: every pair when no links are set, else only linked pairs. */
function linked(coordination: Coordination, a: string, b: string): boolean {
  return !coordination.links.length || coordination.links.some(([x, y]) => (x === a && y === b) || (x === b && y === a));
}

/**
 * Why `from` may not hand work to `to` under the coordination rule, or null when it may. Bots in no
 * department share one implicit group with no chief.
 */
export function reachProblem(from: string, to: string, departments: readonly Department[], coordination: Coordination): string | null {
  if (from === to) return "a bot cannot hand work to itself";
  const home = (id: string) => departments.find((entry) => entry.botIds.includes(id));
  const a = home(from), b = home(to);
  const same = (a?.id ?? null) === (b?.id ?? null);
  const fromChief = !!a && a.chiefId === from, toChief = !!b && b.chiefId === to;
  switch (coordination.mode) {
    case "all": return null;
    case "none": return same ? null : "each department works on its own";
    case "chiefs":
      if (same) return null;
      if (!fromChief || !toChief) return "only department chiefs hand work to other departments";
      return linked(coordination, a!.id, b!.id) ? null : "these two departments are not linked";
    case "chief-coordinates":
      if (same && a) {
        if (fromChief || toChief) return null;
        return "bots hand work only to their department chief, who gives it out";
      }
      if (same) return null;
      if (fromChief && toChief) return linked(coordination, a!.id, b!.id) ? null : "these two departments are not linked";
      return "bots hand work only to their department chief, who gives it out";
  }
}

export async function readHandOffs(ctx: CrewFeatureContext): Promise<HandOff[]> {
  const saved = await ctx.readJson<unknown>(HANDOFFS_FILE, []);
  return Array.isArray(saved) ? saved as HandOff[] : [];
}

/** One writer for the hand-off log, so tool calls and run ends never lose each other's change. */
let writing: Promise<unknown> = Promise.resolve();
export function changeHandOffs(ctx: CrewFeatureContext, edit: (list: HandOff[]) => HandOff[]): Promise<void> {
  const next = writing.then(async () => {
    await ctx.writeJson(HANDOFFS_FILE, edit(await readHandOffs(ctx)).slice(-MAX_HANDOFFS));
    ctx.emit("handoffs");
  });
  writing = next.catch(() => {});
  return next;
}

/** A finished run of a bot's chat settles the hand-off that started it. */
export async function settleHandOff(ctx: CrewFeatureContext, runId: string, status: string): Promise<void> {
  if (!(await readHandOffs(ctx)).some((entry) => entry.runId === runId && entry.state === "working")) return;
  return changeHandOffs(ctx, (list) => list.map((entry) => entry.runId === runId && entry.state === "working"
    ? { ...entry, state: status === "complete" ? "done" : "failed", endedAt: Date.now() } : entry));
}

function findBot(bots: readonly CrewBot[], value: unknown): CrewBot | undefined {
  if (typeof value !== "string" || !value.trim()) return undefined;
  const wanted = value.trim().replace(/^@/, "").toLowerCase();
  return bots.find((bot) => bot.id === value || bot.name.toLowerCase() === wanted || crewAgentName(bot) === crewAgentName({ name: wanted }));
}

/**
 * `hand_off`: gives another bot a task in its own chat, within the coordination rule. It returns at
 * once; the other bot answers in its chat. A refusal starts with "Couldn't reach".
 */
export function handOffTool(plan: CrewRunPlan, ctx: CrewFeatureContext, departments: () => Promise<Department[]>): CrewTool {
  return {
    name: "hand_off",
    description: "Hands a task to another bot of the user's crew. The task runs in that bot's own chat; you get no answer back here, so hand off work that can finish on its own. Who you can reach depends on the user's coordination setting between departments.",
    parameters: {
      type: "object", required: ["bot", "task"],
      properties: {
        bot: { type: "string", description: "The bot's name or id." },
        task: { type: "string", description: "The complete, self-contained task, at most 4,000 characters." },
      },
    },
    run: async (args) => {
      const roster = ctx.roster();
      const target = findBot(roster.bots, args.bot);
      const task = typeof args.task === "string" ? args.task.trim() : "";
      if (!target) return `Couldn't reach "${String(args.bot ?? "")}": there is no bot of that name.`;
      if (!task || task.length > 4000) throw new Error("Write a task of 1 to 4,000 characters.");
      const list = await departments();
      const problem = reachProblem(plan.speaker.id, target.id, list, await readCoordination(ctx));
      if (problem) return `Couldn't reach ${target.name}: ${problem}.`;
      if (pausedBotIds(list).has(target.id)) return `Couldn't reach ${target.name}: its department is paused.`;
      const entry: HandOff = { id: randomUUID(), fromId: plan.speaker.id, toId: target.id, task: task.slice(0, 600), at: Date.now(), state: "working" };
      try {
        const conversation = await ctx.send({ kind: "bot", id: target.id }, `${plan.speaker.name} handed you this task:\n\n${task}`, undefined, { handOff: true });
        entry.runId = conversation.runs.at(-1);
      } catch (error) {
        return `Couldn't reach ${target.name}: ${(error as Error).message.replace(/\.$/, "")}.`;
      }
      await changeHandOffs(ctx, (current) => [...current, entry]);
      return `Handed to ${target.name}. It works on it in its own chat.`;
    },
  };
}
