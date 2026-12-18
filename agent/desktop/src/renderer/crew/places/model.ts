import { t } from "../locales/use-locale.js";
import type { CrewBot, CrewChannel, CrewFolder, CrewPlace, CrewPlaces, CrewRoster } from "../../../shared.js";

/** "all": no place is open and the sidebar lists every bot. */
export type PlaceChoice = string | "all";
export const PRIVATE_PLACE = "private";
/** Tiles the rail shows before "⋯". */
export const RAIL_SHOWN = 8;

/** The host marks a place whose folder is gone (`missing`); older hosts leave it out. */
export const isMissing = (place: CrewPlace) => (place as CrewPlace & { missing?: boolean }).missing === true;

/** One spelling per folder, as the host keeps it (no trailing separator). */
const trimPath = (path: string) => path.length > 1 ? path.replace(/[\\/]+$/, "") : path;

/** The listed place a folder belongs to, or null for a project folder that is not listed. */
export function placeIdOf(folder: CrewFolder, places: CrewPlaces): string | null {
  if (folder.kind === "private") return PRIVATE_PLACE;
  const path = trimPath(folder.path);
  return places.places.find((place) => place.path !== null && trimPath(place.path) === path)?.id ?? null;
}

/** The place a conversation's working folder is: a listed project folder, else the private place. */
export function placeOfWorkspace(workspace: string | undefined, places: CrewPlaces): CrewPlace {
  const path = workspace ? trimPath(workspace) : null;
  return places.places.find((place) => place.path !== null && path !== null && trimPath(place.path) === path)
    ?? places.places.find((place) => place.kind === "private")
    ?? { id: PRIVATE_PLACE, kind: "private", path: null, name: t("shellui.places.private"), color: null };
}

/** The folder a new thread in a place works in. */
export const folderOf = (place: CrewPlace): CrewFolder => place.kind === "project" && place.path ? { kind: "project", path: place.path } : { kind: "private" };

/** Bots whose new threads work in a place; every bot for "all". */
export function botsInPlace<T extends Pick<CrewBot, "settings">>(bots: readonly T[], places: CrewPlaces, placeId: PlaceChoice): T[] {
  return placeId === "all" ? [...bots] : bots.filter((bot) => placeIdOf(bot.settings.folder, places) === placeId);
}

/** Channels working in a place; every channel for "all". */
export function channelsInPlace<T extends Pick<CrewChannel, "folder">>(channels: readonly T[], places: CrewPlaces, placeId: PlaceChoice): T[] {
  return placeId === "all" ? [...channels] : channels.filter((channel) => placeIdOf(channel.folder, places) === placeId);
}

/** The roster as one place sees it. */
export function chatsInPlace(roster: CrewRoster, places: CrewPlaces, placeId: PlaceChoice): CrewRoster {
  return { bots: botsInPlace(roster.bots, places, placeId), channels: channelsInPlace(roster.channels, places, placeId) };
}

/** Which place the sidebar lists: every place when bots show together, else the open one. */
export const sidebarPlace = (places: CrewPlaces, placeId: PlaceChoice): PlaceChoice => places.together ? "all" : placeId;

/** Whether the sidebar groups bots under place headers. */
export const groupsShown = (places: CrewPlaces) => places.together && places.places.length >= 2;

/** Each place with its bots, in rail order. Bots of an unlisted folder go with the private place. */
export function groupByPlace<T extends Pick<CrewBot, "settings">>(bots: readonly T[], places: CrewPlaces): { place: CrewPlace; bots: T[] }[] {
  const groups = places.places.map((place) => ({ place, bots: [] as T[] }));
  const byId = new Map(groups.map((group) => [group.place.id, group]));
  const fallback = byId.get(PRIVATE_PLACE) ?? groups[0];
  for (const bot of bots) (byId.get(placeIdOf(bot.settings.folder, places) ?? "") ?? fallback)?.bots.push(bot);
  return groups;
}

/** Up to two letters: the first of the first two words ("Main app" is "MA"), else the first letter. */
export function placeInitials(name: string): string {
  const words = name.trim().split(/[\s._-]+/).filter(Boolean);
  const letters = words.length > 1 ? [...words[0]!][0]! + [...words[1]!][0]! : [...(words[0] ?? "?")][0]!;
  return letters.toUpperCase();
}

/** The tiles the rail shows: all of them up to `RAIL_SHOWN`, else the first ones and the open one. */
export function shownPlaces(places: readonly CrewPlace[], open: PlaceChoice): { shown: CrewPlace[]; more: boolean } {
  if (places.length <= RAIL_SHOWN) return { shown: [...places], more: false };
  const first = places.slice(0, RAIL_SHOWN - 1);
  const active = places.find((place) => place.id === open);
  const last = active && !first.includes(active) ? active : places[RAIL_SHOWN - 1]!;
  return { shown: [...first, last], more: true };
}

const fold = (text: string) => text.normalize("NFKD").replace(/\p{M}/gu, "").toLowerCase();

/** Places whose name (or folder) holds every typed word, in rail order. */
export function matchingPlaces(places: readonly CrewPlace[], query: string): CrewPlace[] {
  const words = fold(query).split(/\s+/).filter(Boolean);
  return places.filter((place) => { const text = fold(`${place.name} ${place.path ?? ""}`); return words.every((word) => text.includes(word)); });
}

/** What a place is doing, for its tile's title and the "all places" list; null when quiet. */
export function placeStatus(place: CrewPlace, working: number, attention: boolean): string | null {
  if (isMissing(place)) return t("shellui.places.missing");
  if (attention) return t("shellui.places.needsYou");
  if (working) return t("shellui.places.working", { count: working });
  return null;
}

/** A tile's title: its name and what it is doing. */
export function placeLabel(place: CrewPlace, working: number, attention: boolean): string {
  const status = placeStatus(place, working, attention);
  return status ? `${place.name}: ${status}` : place.name;
}

/** The clash error for a name another place already has (any case), else null. */
export function nameClash(places: readonly CrewPlace[], name: string, except?: string): string | null {
  const wanted = name.trim().toLowerCase();
  return places.some((place) => place.id !== except && place.name.toLowerCase() === wanted) ? t("shellui.places.nameClash") : null;
}

/** Strips Electron's IPC wrapper from an error message. */
export const problemText = (error: unknown) => (error as Error).message.replace(/^Error invoking remote method '[^']+': (Error: )?/, "");
