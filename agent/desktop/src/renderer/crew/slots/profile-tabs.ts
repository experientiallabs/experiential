import { defineSlot } from "./registry.js";
import type { CrewChatKind } from "../../../shared.js";
import type { ProfilePlace, ProfileTab } from "./types.js";

/**
 * Crew's bot and channel pages. A feature calls `profileTabs.register(...)` from its own file and
 * says where the page belongs (`place`): the panel, the settings or the Workspace.
 */
export const profileTabs = defineSlot<ProfileTab>("profile tab");

/** The pages of one kind of chat that live in one place, in order. */
export function profilePages(kind: CrewChatKind, place: ProfilePlace): ProfileTab[] {
  return profileTabs.entries().filter((entry) => entry.place === place && entry.appliesTo.includes(kind));
}

/** The panel's own tabs, which no feature registers. */
export const builtInPanelTabs = ["activity", "threads", "files"] as const;

// Settings pages the open panel shows as live tabs right now (Screen while the bot uses a computer).
const live = new Set<string>();
/** For the panels: which settings pages are live panel tabs at the moment. */
export function setLivePanelTabs(ids: readonly string[]): void {
  live.clear();
  for (const id of ids) live.add(id);
}

/**
 * Where `openProfileTab(id)` goes for a chat of this kind: a panel tab, a settings section or a work
 * view. "about" is the settings' overview. Null when nothing of that id applies.
 */
export function profileRoute(id: string, kind: CrewChatKind): ProfilePlace | null {
  if (kind === "bot" && (builtInPanelTabs as readonly string[]).includes(id)) return "panel";
  if (id === "about") return "settings";
  const entry = profileTabs.entries().find((candidate) => candidate.id === id && candidate.appliesTo.includes(kind));
  if (!entry) return null;
  return entry.place === "settings" && live.has(id) ? "panel" : entry.place;
}

type OpenListener = (id: string) => void;
const openListeners = new Set<OpenListener>();
/**
 * Opens a page of the open chat wherever it lives: a panel tab (shown), a settings section, or a work
 * view. Features call it from menu items, cards and header marks.
 */
export function openProfileTab(id: string): void {
  for (const listener of openListeners) listener(id);
}
/** For the window: hears `openProfileTab`. Returns the unsubscribe. */
export function onOpenProfileTab(listener: OpenListener): () => void {
  openListeners.add(listener);
  return () => { openListeners.delete(listener); };
}
