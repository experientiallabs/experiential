import { isDefault, offGroups, parseToolSettings, TOOLS_FEATURE_ID, toolPolicyFor, type ToolBudget, type ToolSettings } from "../../crew-tools.js";
import type { CrewBot } from "../../shared.js";
import { toolsOffNote } from "../crew-prompts.js";
import { checkedId } from "../storage.js";
import { defineCrewFeature, type CrewFeatureContext } from "./types.js";

/** One connector as the Tools tab lists it. */
export interface ToolsConnector { id: string; name: string; connected: boolean }

export interface ToolsOverview {
  /** The saved settings, or null when they are damaged (`corrupt`). */
  settings: ToolSettings | null;
  corrupt: boolean;
  /** What the bot's last turn offered its model. */
  budget: ToolBudget | null;
  /** The last known definition size of every tool any bot was offered, by name. */
  sizes: Record<string, number>;
  connectors: ToolsConnector[];
}

export interface ToolsApi {
  overview(botId: string): Promise<ToolsOverview>;
  /** Saves a bot's tool settings; they apply from its next message. Null resets them. */
  save(botId: string, settings: ToolSettings | null): Promise<void>;
}

interface Budgets { bots: Record<string, ToolBudget>; sizes: Record<string, number> }
const BUDGETS = "budgets.json";
/** Bots whose last turn is remembered; the oldest are forgotten first. */
const KEPT_BUDGETS = 1000;

let writing: Promise<unknown> = Promise.resolve();
/** One change of the budgets file at a time. */
function changeBudgets(ctx: CrewFeatureContext, change: (budgets: Budgets) => void): Promise<void> {
  const next = writing.then(async () => {
    const budgets = await ctx.readJson<Budgets>(BUDGETS, { bots: {}, sizes: {} });
    change(budgets);
    const kept = Object.entries(budgets.bots).sort(([, a], [, b]) => b.at - a.at).slice(0, KEPT_BUDGETS);
    await ctx.writeJson(BUDGETS, { bots: Object.fromEntries(kept), sizes: budgets.sizes });
  });
  writing = next.catch(() => {});
  return next;
}

function botOf(ctx: CrewFeatureContext, id: unknown): CrewBot {
  const bot = ctx.roster().bots.find((entry) => entry.id === checkedId(id));
  if (!bot) throw new Error("This bot no longer exists.");
  return bot;
}

/** The bot's settings; a damaged saved selection refuses the run with a message the user can act on. */
function settingsOf(bot: CrewBot): ToolSettings {
  return parseToolSettings(bot.extensions[TOOLS_FEATURE_ID]);
}

/**
 * Per-bot tools: groups switched off, an advanced allow and exclude selection, connector access and
 * per-connector tool grants, a tool-call limit per message, and the last turn's tool budget.
 */
export const tools = defineCrewFeature<ToolsApi>({
  id: TOOLS_FEATURE_ID,
  title: "Tools",
  handlers: {
    overview: async (ctx, botId) => {
      const bot = botOf(ctx, botId);
      let settings: ToolSettings | null = null;
      try { settings = settingsOf(bot); } catch { settings = null; }
      const budgets = await ctx.readJson<Budgets>(BUDGETS, { bots: {}, sizes: {} });
      const statuses = await ctx.app.connectors().catch(() => []);
      return {
        settings, corrupt: settings === null, budget: budgets.bots[bot.id] ?? null, sizes: budgets.sizes,
        connectors: statuses.map((status) => ({ id: status.id, name: status.name, connected: Boolean(status.connectionId) })),
      };
    },
    save: async (ctx, botId, value) => {
      const bot = botOf(ctx, botId);
      let settings: ToolSettings;
      try { settings = parseToolSettings(value ?? undefined); }
      catch { throw new Error("These tool settings could not be saved: check the Allow and Exclude lists and the tool-call limit."); }
      await ctx.setExtension({ kind: "bot", id: bot.id }, isDefault(settings) ? undefined : settings);
    },
  },
  instructions: (plan) => {
    const off = offGroups(settingsOf(plan.speaker));
    return off.length ? toolsOffNote(plan.speaker, off.map((group) => group.label)) : undefined;
  },
  toolPolicy: (plan) => toolPolicyFor(settingsOf(plan.speaker)),
  onRunEnd: async (run, ctx) => {
    const botId = run.chat.kind === "bot" ? run.chat.id : ctx.app.roster.speakers(run.chat.id)[run.runId];
    if (!botId) return;
    const turn = (await ctx.app.history(run.conversationId)).find((entry) => entry.id === run.runId);
    const report = turn?.events.findLast((event) => event.type === "tools");
    if (report?.type !== "tools") return;
    await changeBudgets(ctx, (budgets) => {
      budgets.bots[botId] = { at: report.ts, tools: report.tools };
      for (const tool of report.tools) budgets.sizes[tool.name] = tool.chars;
    });
    ctx.emit("budget", { botId });
  },
  onRemoved: async (kind, record, ctx) => {
    if (kind === "bot") await changeBudgets(ctx, (budgets) => { delete budgets.bots[record.id]; });
  },
});
