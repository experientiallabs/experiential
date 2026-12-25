/**
 * Crew's cloud bots: a bot whose `extensions.cloud` names a cloud agent talks to it instead of a
 * local run (renderer: features/cloud). This host side links and unlinks a bot, hands Move to cloud
 * what a bot carries (its memory file and its recent conversation as text, since the API cannot
 * seed a conversation yet), and deletes the agent when its bot is removed, so nothing keeps a
 * machine (and its minutes) running for a bot that is gone.
 */
import { join } from "node:path";
import { CLOUD_FEATURE_ID, type CloudBotLink } from "../../cloud-types.js";
import type { CrewBot, CrewRoster, Turn } from "../../shared.js";
import { cloudSessionsNow } from "../cloud-sessions.js";
import { MemoryStore } from "./memory-store.js";
import { defineCrewFeature, type CrewRunPlan, type CrewTool } from "./types.js";

export interface CloudFeatureApi {
  /** Marks a bot as the cloud agent `agentId` (or, with null, back to a local bot). */
  link(botId: string, agentId: string | null): Promise<void>;
  /** What Move to cloud carries: the bot's memory file and its recent conversation as plain text. */
  carry(botId: string): Promise<{ memory: string; context: string }>;
}

/** The most recent conversation a first cloud message carries, at most this many characters. */
const CONTEXT_CHARS = 24_000;
/** The memory file sent along, at most this many characters (the API takes 100,000). */
const MEMORY_CHARS = 90_000;

export function linkOf(bot: Pick<CrewBot, "extensions"> | undefined): CloudBotLink | null {
  const value = bot?.extensions?.[CLOUD_FEATURE_ID] as Partial<CloudBotLink> | undefined;
  return value && typeof value.agentId === "string" && value.agentId !== "" ? { agentId: value.agentId } : null;
}

/** The turns' messages and answers as "Person: ...", "Bot: ...", newest kept, within `limit` characters. */
export function conversationText(turns: Turn[], botName: string, person: string, limit = CONTEXT_CHARS): string {
  const lines: string[] = [];
  for (const turn of turns) {
    const start = turn.events.find((event) => event.type === "run_start");
    const answer = turn.events.flatMap((event) => event.type === "text" ? [event.delta] : []).join("").trim();
    if (start?.type === "run_start" && start.prompt.trim()) lines.push(`${person}: ${start.prompt.trim()}`);
    if (answer) lines.push(`${botName}: ${answer}`);
  }
  let text = "";
  for (const line of lines.reverse()) {
    if (text.length + line.length + 2 > limit) break;
    text = text ? `${line}\n\n${text}` : line;
  }
  return text;
}

const idOf = (value: unknown, what: string): string => {
  if (typeof value !== "string" || !/^[A-Za-z0-9-]{1,80}$/.test(value)) throw new Error(`Choose a ${what}.`);
  return value;
};

/** The longest reply a teammate's cloud turn hands back to the asking bot. */
const REPLY_CHARS = 20_000;
export const ASK_TOOL = "cloud_bot_ask";

/** The cloud bots another bot may ask: linked, not archived, not paused, never the asker itself. */
export function askableCloudBots(roster: CrewRoster, speakerId: string): { bot: CrewBot; agentId: string }[] {
  return roster.bots.flatMap((bot) => {
    const link = linkOf(bot);
    return link && bot.id !== speakerId && bot.archivedAt === null && !bot.paused ? [{ bot, agentId: link.agentId }] : [];
  });
}

/** The tool a bot asks a cloud teammate with: the turn runs on the teammate's own cloud machine, never here. */
function askTool(plan: CrewRunPlan, roster: CrewRoster): CrewTool | null {
  const cloudBots = askableCloudBots(roster, plan.speaker.id);
  if (!cloudBots.length) return null;
  return {
    name: ASK_TOOL,
    description: `Asks a teammate that runs in the cloud (${cloudBots.map(({ bot }) => bot.name).join(", ")}) to do something, and returns its answer. `
      + "Its turn runs on its own cloud machine with its own conversation and memory, so say everything it needs in the message.",
    parameters: { type: "object", properties: {
      bot: { type: "string", description: "The cloud teammate's name." },
      message: { type: "string", description: "What to ask, with the context it needs." },
    }, required: ["bot", "message"], additionalProperties: false },
    readOnly: false,
    // It sends this chat's words to a machine Experiential runs, as every model call does: asked once per chat.
    approval: "first-use",
    run: async (args) => {
      const name = typeof args.bot === "string" ? args.bot.trim().toLowerCase() : "";
      const message = typeof args.message === "string" ? args.message.trim() : "";
      const target = cloudBots.find(({ bot }) => bot.name.toLowerCase() === name);
      if (!target) throw new Error(`No cloud teammate is called "${String(args.bot)}". Cloud teammates: ${cloudBots.map(({ bot }) => bot.name).join(", ")}.`);
      if (!message) throw new Error("Say what to ask.");
      const sessions = cloudSessionsNow();
      if (!sessions) throw new Error("Cloud sessions are not available right now.");
      const reply = await sessions.ask(target.agentId, `${plan.speaker.name} asks: ${message}`);
      return reply.trim().slice(0, REPLY_CHARS) || `${target.bot.name} finished without a written answer.`;
    },
  };
}

export const cloud = defineCrewFeature<CloudFeatureApi>({
  id: CLOUD_FEATURE_ID,
  title: "Cloud",
  handlers: {
    link: async (ctx, botId, agentId) => {
      const id = idOf(botId, "bot");
      if (!ctx.roster().bots.some((bot) => bot.id === id)) throw new Error("That bot is gone.");
      await ctx.setExtension({ kind: "bot", id }, agentId === null ? undefined : { agentId: idOf(agentId, "cloud agent") } satisfies CloudBotLink);
    },
    carry: async (ctx, botId) => {
      const id = idOf(botId, "bot");
      const bot = ctx.roster().bots.find((entry) => entry.id === id);
      if (!bot) throw new Error("That bot is gone.");
      const memory = await new MemoryStore(join(ctx.dataDir, "..", "memory")).read({ kind: "bot", id }, "MEMORY.md").then((file) => file.text, () => "");
      const turns = await ctx.history(bot.conversationId).catch(() => [] as Turn[]);
      return { memory: memory.slice(0, MEMORY_CHARS), context: conversationText(turns, bot.name, "Me") };
    },
  },
  tools: (plan, ctx) => { const tool = askTool(plan, ctx.roster()); return tool ? [tool] : []; },
  // A message for a cloud bot from anywhere but its cloud chat (an automation, the Bot API, a thread) runs
  // on its cloud machine, never here. Channels refuse cloud members, so a channel never reaches this.
  // Answers at once for every other bot, so a local message's start is never held a tick by this feature.
  holdSend: (plan) => {
    const link = linkOf(plan.speaker);
    if (!link) return false;
    if (plan.channel) throw new Error(`${plan.speaker.name} runs in the cloud and cannot answer in a channel.`);
    const sessions = cloudSessionsNow();
    if (!sessions) throw new Error("Cloud sessions are not available right now.");
    return sessions.api().send(link.agentId, plan.prompt).then((sent) => {
      if (!sent.ok) throw new Error(sent.error.message);
      return true;
    });
  },
  onRemoved: async (kind, record) => {
    if (kind !== "bot") return;
    const link = linkOf(record as CrewBot);
    if (link) await cloudSessionsNow()?.api().remove(link.agentId);
  },
});
