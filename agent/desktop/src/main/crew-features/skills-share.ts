import type { CrewFeatureContext } from "./types.js";
import { departmentsOf, setGrant } from "./skills-departments.js";
import type { ChangeResult, SkillsService } from "./skills-service.js";
import { splitKey } from "./skills-service.js";

/**
 * Sharing a bot's learned skill with its department: the skill moves into the library and the
 * department is granted it, so every bot of the department has it (and no other bot).
 *
 * Conversations of the department's other bots that already have messages keep their skill list as
 * it was, so their prompt (and its cache) does not change; each is told about the skill once, in
 * the next turn's recalled context, instead.
 */

/** The bot's department for a bot-located skill key, or null when the bot is in none. */
export async function departmentForKey(ctx: CrewFeatureContext, key: string): Promise<{ botId: string; id: string; name: string } | null> {
  const { location } = splitKey(key);
  const match = /^bot:(.+)$/.exec(location);
  if (!match) return null;
  const department = (await departmentsOf(ctx)).find((entry) => entry.botIds.includes(match[1]!));
  return department ? { botId: match[1]!, id: department.id, name: department.name } : null;
}

export async function shareWithDepartment(ctx: CrewFeatureContext, service: SkillsService, key: unknown): Promise<ChangeResult> {
  if (typeof key !== "string") throw new Error("Choose a skill.");
  const department = await departmentForKey(ctx, key);
  if (!department) throw new Error("This bot is in no department.");
  const { name } = splitKey(key);
  await service.transfer([key], "library", "move");
  await setGrant(ctx, department.id, name, true);
  const roster = ctx.roster();
  const departments = await departmentsOf(ctx);
  const members = departments.find((entry) => entry.id === department.id)?.botIds ?? [];
  const busy: string[] = [];
  for (const bot of roster.bots) {
    if (!members.includes(bot.id) || bot.id === department.botId) continue;
    const history = await ctx.app.history?.(bot.conversationId).catch(() => []) ?? [];
    if (history.length) busy.push(bot.conversationId);
  }
  if (busy.length) {
    await service.store.update((state) => {
      for (const conversationId of busy) {
        state.deferred = { ...state.deferred, [conversationId]: [...new Set([...state.deferred[conversationId] ?? [], name])].sort() };
        state.shareNotes = { ...state.shareNotes, [conversationId]: [...new Set([...state.shareNotes[conversationId] ?? [], name])].sort() };
      }
    });
  }
  return { notice: `Shared ${name} with ${department.name}.`, keys: [`library/${name}`] };
}

/** The one-time note for a conversation that kept its skill list when a skill was shared; then it is forgotten. */
export async function takeShareNote(ctx: CrewFeatureContext, service: SkillsService, conversationId: string): Promise<string | undefined> {
  const state = await service.store.load();
  const names = state.shareNotes[conversationId] ?? [];
  if (!names.length) return undefined;
  await service.store.update((next) => { const copy = { ...next.shareNotes }; delete copy[conversationId]; next.shareNotes = copy; });
  const library = await service.store.entries(service.store.writable("library"));
  const parts = names.flatMap((name) => {
    const stored = library.get(name);
    return stored ? [`Skill "${name}": ${stored.draft.description}\n${stored.draft.instructions.slice(0, 4000)}`] : [];
  });
  return parts.length ? `Your department now shares ${parts.length === 1 ? "this skill" : "these skills"}. Follow ${parts.length === 1 ? "it" : "them"} when the task fits:\n\n${parts.join("\n\n")}` : undefined;
}
