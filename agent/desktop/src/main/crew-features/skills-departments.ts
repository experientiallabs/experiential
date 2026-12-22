import { dirname } from "node:path";
import type { Department } from "../../crew-departments.js";
import type { CrewRoster } from "../../shared.js";
import { readDepartmentsFile } from "./departments.js";
import { checkName } from "./skills-text.js";
import type { CrewFeatureContext } from "./types.js";

/**
 * Department grants: which library skills belong to which departments (`department-skills.json` in
 * the skills feature's folder).
 *
 * A granted library skill is DEPARTMENT-SCOPED: it reaches the bots of the departments that hold
 * it, and no other bot or channel. A bot's own choice still wins: taken off its list (unassigned)
 * or turned off, the granted skill stays out of that bot's runs. A channel counts as its lead's. A skill granted to no department is an
 * ordinary library skill again (every bot). An unreadable or damaged file grants nothing, so the
 * library behaves as if there were no grants at all.
 */

export const GRANTS_FILE = "department-skills.json";
export interface GrantsFile { version: 1; grants: Record<string, string[]> }

/** When a bot's learned skill is enabled: keep it to the bot, offer to share it, or share it at once. */
export type ShareLearned = "off" | "ask" | "auto";
export const SHARE_LEARNED: readonly ShareLearned[] = ["off", "ask", "auto"];

/** The grants on disk; anything unreadable grants nothing. */
export async function readGrants(ctx: CrewFeatureContext): Promise<Record<string, string[]>> {
  try {
    const saved = await ctx.readJson<Partial<GrantsFile> | null>(GRANTS_FILE, null);
    const grants = saved?.grants;
    if (!grants || typeof grants !== "object" || Array.isArray(grants)) return {};
    return Object.fromEntries(Object.entries(grants).flatMap(([id, names]) =>
      Array.isArray(names) ? [[id, [...new Set(names.filter((name): name is string => typeof name === "string"))].sort()]] : []));
  } catch { return {}; }
}

let writing: Promise<unknown> = Promise.resolve();
/** Changes the grants one at a time; drops departments that no longer exist and empty entries. */
export function changeGrants(ctx: CrewFeatureContext, edit: (grants: Record<string, string[]>, departments: Department[]) => void): Promise<Record<string, string[]>> {
  const next = writing.then(async () => {
    const departments = await departmentsOf(ctx);
    const grants = await readGrants(ctx);
    edit(grants, departments);
    const known = new Set(departments.map((entry) => entry.id));
    const kept = Object.fromEntries(Object.entries(grants).filter(([id, names]) => known.has(id) && names.length).map(([id, names]) => [id, [...new Set(names)].sort()]));
    await ctx.writeJson(GRANTS_FILE, { version: 1, grants: kept } satisfies GrantsFile);
    return kept;
  });
  writing = next.catch(() => {});
  return next;
}

/** Grants or takes back one library skill for one department. */
export function setGrant(ctx: CrewFeatureContext, departmentId: unknown, name: unknown, granted: boolean): Promise<Record<string, string[]>> {
  const skill = checkName(name);
  return changeGrants(ctx, (grants, departments) => {
    if (!departments.some((entry) => entry.id === departmentId)) throw new Error("This department no longer exists.");
    const id = departmentId as string;
    const names = new Set(grants[id] ?? []);
    if (granted) names.add(skill); else names.delete(skill);
    grants[id] = [...names];
  });
}

/** Renames a granted skill everywhere (the library skill was renamed). */
export function renameGrant(ctx: CrewFeatureContext, from: string, to: string): Promise<unknown> {
  return changeGrants(ctx, (grants) => { for (const id of Object.keys(grants)) grants[id] = grants[id]!.map((name) => name === from ? to : name); });
}

export function departmentsOf(ctx: CrewFeatureContext): Promise<Department[]> {
  return readDepartmentsFile(dirname(ctx.dataDir)).catch(() => []);
}

/** The bot whose department decides a conversation's grants: the bot itself, or a channel's lead. */
export function botOfConversation(roster: CrewRoster, conversationId: string): string | null {
  const bot = roster.bots.find((entry) => entry.conversationId === conversationId);
  if (bot) return bot.id;
  return roster.channels.find((entry) => entry.conversationId === conversationId)?.leadId ?? null;
}

/**
 * The library skills a conversation's runs leave out, after grants: `off` and `unassigned` are its
 * own switches. Pure.
 */
export function excludedWithGrants(input: { off: readonly string[]; unassigned: readonly string[]; botId: string | null; grants: Record<string, string[]>; departments: readonly Department[]; deferred?: readonly string[] }): Set<string> {
  const excluded = new Set([...input.off, ...input.unassigned, ...input.deferred ?? []]);
  const mine = input.botId ? input.departments.find((entry) => entry.botIds.includes(input.botId!))?.id : undefined;
  const known = new Set(input.departments.map((entry) => entry.id));
  for (const [id, names] of Object.entries(input.grants)) {
    if (!known.has(id)) continue;
    for (const name of names) {
      const granted = mine !== undefined && (input.grants[mine] ?? []).includes(name);
      if (!granted) excluded.add(name);
      else if (!input.off.includes(name) && !input.unassigned.includes(name) && !(input.deferred ?? []).includes(name)) excluded.delete(name);
    }
  }
  return excluded;
}

/** How many library skills each department grants, for the Finder's department rows. */
export function grantCounts(grants: Record<string, string[]>, library: ReadonlySet<string>): Record<string, number> {
  return Object.fromEntries(Object.entries(grants).map(([id, names]) => [id, names.filter((name) => library.has(name)).length]));
}
