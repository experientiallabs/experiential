import type { FinderFolder, SkillItem, Snapshot } from "./api.js";
import { t } from "../../locales/use-locale.js";

/**
 * What the Skill Finder shows at a location, kept apart from the components so it can be tested.
 * Locations: "root" (every folder), a folder ("library", "builtin", "bot:<id>", "channel:<id>",
 * "found:<key>") or one skill opened to its files ("skill:<folder>/<name>").
 */

/** A row of the canvas. In a bot's folder, library skills appear as "shared" rows switched per bot. */
export interface Row extends SkillItem { section: "own" | "shared"; forLocation?: string }
export type SortKey = "name" | "scope";

export const isSkillLocation = (location: string) => location.startsWith("skill:");
export const skillKeyOf = (location: string) => location.slice(6);

export function folderOf(snapshot: Snapshot | null, location: string): FinderFolder | undefined {
  const at = isSkillLocation(location) ? skillKeyOf(location).replace(/\/[^/]+$/, "") : location;
  return snapshot?.folders.find((folder) => folder.location === at);
}

/** The scope column: who has the skill, or where it was found. */
/** A path under the person's home as "~/…"; null for any other path (a temp or system folder). */
export function homeRelative(path: string | undefined): string | null {
  const match = path ? /^(?:\/Users|\/home)\/[^/]+(\/.*)?$/.exec(path) ?? /^[A-Za-z]:\\Users\\[^\\]+(\\.*)?$/.exec(path) : null;
  return match ? `~${match[1] ?? ""}` : null;
}

export function scopeLabel(item: SkillItem, snapshot: Snapshot): string {
  // Never the raw path (a temp folder reads as noise): the place's own name, else a home-relative path. The row's tooltip has the full path.
  if (item.origin === "found") return snapshot.folders.find((folder) => folder.location === item.location)?.label ?? homeRelative(item.source) ?? t("knowledge.skills.scope.thisComputer");
  if (item.origin === "builtin") return t("knowledge.skills.scope.builtin");
  if (item.location !== "library") return snapshot.folders.find((folder) => folder.location === item.location)?.label ?? "";
  const on = (item.availability ?? []).filter((entry) => entry.state === "on");
  const total = item.availability?.length ?? 0;
  if (!on.length) return t("knowledge.skills.scope.noBots");
  if (on.length === total) return t("knowledge.skills.scope.allBots");
  return on.length === 1 ? on[0]!.label : t("knowledge.skills.scope.bots", { count: on.length });
}

const matches = (item: SkillItem, words: string[]) => words.every((word) => `${item.name} ${item.description} ${item.source ?? ""}`.toLowerCase().includes(word));

export function rowsAt(snapshot: Snapshot | null, location: string, query: string, sort: { key: SortKey; descending: boolean }): Row[] {
  if (!snapshot || isSkillLocation(location)) return [];
  const words = query.toLowerCase().split(/\s+/).filter(Boolean);
  let rows: Row[];
  if (location === "root") rows = words.length ? snapshot.items.map((item) => ({ ...item, section: "own" as const })) : [];
  else {
    rows = snapshot.items.filter((item) => item.location === location).map((item) => ({ ...item, section: "own" as const }));
    if (location.startsWith("bot:") || location.startsWith("channel:")) {
      for (const item of snapshot.items) {
        if (item.location !== "library" || !item.on) continue;
        const state = item.availability?.find((entry) => entry.location === location)?.state;
        if (state && state !== "unassigned") rows.push({ ...item, section: "shared", on: state === "on", forLocation: location });
      }
    }
  }
  rows = rows.filter((item) => matches(item, words));
  const direction = sort.descending ? -1 : 1;
  const value = (row: Row) => sort.key === "name" ? row.name : scopeLabel(row, snapshot);
  return rows.sort((a, b) => (a.section === b.section ? 0 : a.section === "own" ? -1 : 1) || value(a).localeCompare(value(b)) * direction);
}

/** The parent of a location: a skill's folder, a folder's root. */
export function parentOf(location: string): string | null {
  if (isSkillLocation(location)) return skillKeyOf(location).replace(/\/[^/]+$/, "");
  return location === "root" ? null : "root";
}

export function titleAt(snapshot: Snapshot | null, location: string): string {
  if (location === "root") return t("knowledge.skills.finder.allFolders");
  if (isSkillLocation(location)) return skillKeyOf(location).split("/").at(-1)!;
  return folderOf(snapshot, location)?.label ?? t("knowledge.skills.finder.fallbackTitle");
}

/** The path shown in the status bar, each step a place to go or drop onto. */
export function crumbs(snapshot: Snapshot | null, location: string): { location: string; label: string }[] {
  const path: { location: string; label: string }[] = [];
  for (let at: string | null = location; at; at = parentOf(at)) path.unshift({ location: at, label: titleAt(snapshot, at) });
  return path;
}

/** The selection after a click: plain replaces, Cmd/Ctrl adds or removes, Shift extends from the anchor. */
export function nextSelection(keys: readonly string[], current: ReadonlySet<string>, anchor: string | null, key: string, mode: "replace" | "toggle" | "range"): Set<string> {
  if (mode === "toggle") { const next = new Set(current); if (next.has(key)) next.delete(key); else next.add(key); return next; }
  if (mode === "range" && anchor && keys.includes(anchor)) {
    const [from, to] = [keys.indexOf(anchor), keys.indexOf(key)].sort((a, b) => a - b);
    return new Set(keys.slice(from!, to! + 1));
  }
  return new Set([key]);
}
