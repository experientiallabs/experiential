/**
 * Crew's cloud bots: a bot whose `extensions.cloud` names a cloud agent talks to it instead of a
 * local run (renderer: features/cloud). This host side links and unlinks a bot, hands Move to cloud
 * what a bot carries (its memory file and its recent conversation as text, since the API cannot
 * seed a conversation yet), and deletes the agent when its bot is removed, so nothing keeps a
 * machine (and its minutes) running for a bot that is gone.
 */
import { join } from "node:path";
import { CLOUD_FEATURE_ID, type CloudBotLink } from "../../cloud-types.js";
import type { CrewBot, Turn } from "../../shared.js";
import { cloudSessionsNow } from "../cloud-sessions.js";
import { MemoryStore } from "./memory-store.js";
import { defineCrewFeature } from "./types.js";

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
  onRemoved: async (kind, record) => {
    if (kind !== "bot") return;
    const link = linkOf(record as CrewBot);
    if (link) await cloudSessionsNow()?.api().remove(link.agentId);
  },
});
