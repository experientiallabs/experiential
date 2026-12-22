import type { Snapshot } from "./api.js";
import { folderOf, isSkillLocation, skillKeyOf, titleAt } from "./finder-model.js";
import { t } from "../../locales/use-locale.js";

/**
 * Where the Skill Finder has been: Back and Forward walk the Show choices, Up goes to the enclosing
 * place (a skill to its folder, a bot to its department, anything else to All folders). Pure.
 */

export interface History { entries: string[]; index: number }
export const startHistory = (location: string): History => ({ entries: [location], index: 0 });

/** Going somewhere new drops what was ahead, like a browser; the same place twice is one entry. */
export function go(history: History, location: string): History {
  if (history.entries[history.index] === location) return history;
  return { entries: [...history.entries.slice(0, history.index + 1), location], index: history.index + 1 };
}
export const canBack = (history: History) => history.index > 0;
export const canForward = (history: History) => history.index < history.entries.length - 1;
export const back = (history: History): History => (canBack(history) ? { ...history, index: history.index - 1 } : history);
export const forward = (history: History): History => (canForward(history) ? { ...history, index: history.index + 1 } : history);
export const here = (history: History) => history.entries[history.index]!;

/** The place enclosing a location, or null at All folders. */
export function parentOf(location: string, snapshot: Snapshot | null, departments: readonly { id: string; botIds: readonly string[] }[]): string | null {
  if (location === "root") return null;
  if (isSkillLocation(location)) return skillKeyOf(location).replace(/\/[^/]+$/, "");
  const botId = folderOf(snapshot, location)?.botId ?? (location.startsWith("bot:") ? location.slice(4) : undefined);
  const department = botId ? departments.find((entry) => entry.botIds.includes(botId)) : undefined;
  return department ? `dept:${department.id}` : "root";
}

/** The path from All folders down to a location, for the status bar's breadcrumb. */
export function trail(location: string, snapshot: Snapshot | null, departments: readonly { id: string; name: string; botIds: readonly string[] }[]): { location: string; label: string }[] {
  const crumbs: { location: string; label: string }[] = [];
  for (let at: string | null = location, guard = 0; at && guard < 6; at = parentOf(at, snapshot, departments), guard += 1) {
    const label = at.startsWith("dept:") ? departments.find((entry) => `dept:${entry.id}` === at)?.name ?? t("knowledge.skills.finder.fallbackTitle") : titleAt(snapshot, at);
    crumbs.unshift({ location: at, label });
  }
  return crumbs;
}
