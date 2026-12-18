import type { CrewBot, CrewChannel, CrewChannelDraft } from "../../shared.js";
import type { ChiefTeam } from "../crew.js";
import type { Department } from "../../crew-departments.js";
import type { CrewFeatureContext } from "./types.js";

/** A channel's lead plus at most seven members. */
const MAX_GROUP = 8;
export const EVERYONE = "everyone";
/** Which auto group a channel is: "everyone" or a department id (in `extensions.departments.auto`). */
export function autoKey(channel: CrewChannel): string | undefined {
  const value = (channel.extensions.departments as { auto?: unknown } | undefined)?.auto;
  return typeof value === "string" ? value : undefined;
}

/** The bots of an auto group, lead first: a department's bots (chief first), or every department's chief (else its first bot) and then bots in none,
 * or every bot when that makes fewer than two. */
export function groupBots(key: string, departments: readonly Department[], botIds: readonly string[]): string[] {
  if (key !== EVERYONE) {
    const department = departments.find((entry) => entry.id === key);
    if (!department) return [];
    return department.chiefId ? [department.chiefId, ...department.botIds.filter((id) => id !== department.chiefId)] : [...department.botIds];
  }
  const heads = departments.flatMap((entry) => entry.chiefId ? [entry.chiefId] : entry.botIds.slice(0, 1));
  const housed = new Set(departments.flatMap((entry) => entry.botIds));
  const group = [...heads, ...botIds.filter((id) => !housed.has(id))];
  // With fewer than two departments to bridge, Everyone is simply every bot.
  return group.length >= 2 ? group : [...new Set([...heads, ...botIds])];
}

/**
 * Creates or updates the auto group `key` ("everyone" or a department id). Resolves to the channel
 * and how many bots did not fit in it. A group needs two bots.
 */
export async function openGroup(ctx: CrewFeatureContext, key: string, departments: readonly Department[]): Promise<{ channelId: string; left: number }> {
  const roster = ctx.roster();
  const all = groupBots(key, departments, roster.bots.filter((bot) => !bot.hidden).map((bot) => bot.id));
  const department = departments.find((entry) => entry.id === key);
  if (key !== EVERYONE && !department) throw new Error("This department no longer exists.");
  if (all.length < 2) throw new Error(`${department ? department.name : "Everyone"} needs at least two bots for a group chat.`);
  const chosen = all.slice(0, MAX_GROUP);
  const existing = roster.channels.find((channel) => autoKey(channel) === key);
  const draft: CrewChannelDraft = {
    name: department?.name ?? "Everyone", leadId: chosen[0]!, memberIds: chosen.slice(1),
    instructions: existing?.instructions ?? (department ? department.instructions.slice(0, 4000) : "The group chat of every department. Coordinate across departments here."),
    folder: existing?.folder ?? { kind: "private" }, responder: existing?.responder ?? "lead",
  };
  const saved = await ctx.saveChannel(existing?.id ?? null, draft);
  if (!existing) await ctx.setExtension({ kind: "channel", id: saved.id }, { auto: key });
  return { channelId: saved.id, left: all.length - chosen.length };
}

/** Brings existing auto groups up to date after departments changed; a group that would drop below two bots is left as it is. */
export async function syncGroups(ctx: CrewFeatureContext, departments: readonly Department[]): Promise<void> {
  for (const channel of ctx.roster().channels) {
    const key = autoKey(channel);
    if (!key || (key !== EVERYONE && !departments.some((entry) => entry.id === key))) continue;
    const bots = groupBots(key, departments, ctx.roster().bots.filter((bot) => !bot.hidden).map((bot) => bot.id)).slice(0, MAX_GROUP);
    if (bots.length < 2 || (bots[0] === channel.leadId && bots.slice(1).join() === channel.memberIds.join())) continue;
    await openGroup(ctx, key, departments);
  }
}

/**
 * Who the crew's Chief of Staff hands work to when the crew has departments: each other active
 * department's chief (else its first bot), every bot of the chief's own department, and the bots in
 * none. Null without departments that hold one of `bots`, so the Chief of Staff keeps every bot.
 */
export function chiefTeamOf(chief: CrewBot, bots: readonly CrewBot[], departments: readonly Department[]): ChiefTeam | null {
  const byId = new Map(bots.map((bot) => [bot.id, bot]));
  const used = departments.filter((entry) => entry.botIds.some((id) => byId.has(id)));
  if (!used.length) return null;
  const roles: ChiefTeam["departments"] = {};
  const teammates: CrewBot[] = [];
  const add = (id: string, name: string, isChief: boolean) => {
    const bot = byId.get(id);
    if (!bot || roles[id]) return;
    roles[id] = { name, chief: isChief };
    teammates.push(bot);
  };
  for (const entry of used) {
    if (entry.paused) continue;
    if (entry.botIds.includes(chief.id)) { for (const id of entry.botIds) add(id, entry.name, false); continue; }
    const head = entry.chiefId && byId.has(entry.chiefId) ? entry.chiefId : entry.botIds.find((id) => byId.has(id));
    if (head) add(head, entry.name, head === entry.chiefId);
  }
  const housed = new Set(departments.flatMap((entry) => entry.botIds));
  for (const bot of bots) if (!housed.has(bot.id)) teammates.push(bot);
  return { teammates, departments: roles };
}
