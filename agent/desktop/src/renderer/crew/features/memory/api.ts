import { openProfileTab } from "../../slots/profile-tabs.js";
import { useEffect, useRef } from "react";
import type { MemoryApi, MemoryOwner } from "../../../../main/crew-features/memory.js";
import { crewFeature, useCrewFeatureEvent } from "../../view.js";
import { t } from "../../locales/use-locale.js";

export type { MemoryOwner };
export const memoryApi = crewFeature<MemoryApi>("memory");

/** Errors from the host arrive wrapped by Electron's invoke; show only the message. */
export const problemOf = (error: unknown): string => (error as Error).message.replace(/^Error invoking remote method '[^']+': (Error: )?/, "");

export const keyOf = (owner: MemoryOwner): string => (owner.kind === "person" ? "person" : `${owner.kind}:${owner.id}`);

/** Calls `reload` whenever this owner's memory changes in the host (a bot saved a note, an undo). */
export function useMemoryChanged(owner: MemoryOwner, reload: () => void): void {
  const key = keyOf(owner);
  const current = useRef(reload);
  current.current = reload;
  useCrewFeatureEvent("memory", "changed", (payload) => { if ((payload as { owner?: string } | undefined)?.owner === key) current.current(); });
  useEffect(() => { current.current(); }, [key]);
}

const relative = new Intl.RelativeTimeFormat(undefined, { numeric: "auto" });
const clock = new Intl.DateTimeFormat(undefined, { hour: "numeric", minute: "2-digit" });
const day = new Intl.DateTimeFormat(undefined, { month: "short", day: "numeric" });
/** "just now", "12 minutes ago", "3:40 PM", "Dec 2": short, in the viewer's own time zone. */
export function when(iso: string, now = Date.now()): string {
  const at = Date.parse(iso);
  const minutes = Math.round((now - at) / 60_000);
  if (minutes < 1) return t("knowledge.justNow");
  if (minutes < 60) return relative.format(-minutes, "minute");
  return new Date(at).toDateString() === new Date(now).toDateString() ? clock.format(at) : day.format(at);
}
/** A YYYY-MM-DD day as "Dec 17". */
export const dayLabel = (value: string): string => day.format(new Date(`${value}T12:00:00`));

/** Opens a chat's Memory section of its settings in the right-hand panel, showing the panel first when it is hidden. */
export function openMemoryTab(tab: "memory" | "team-memory"): void {
  openProfileTab(tab);
}

/** A bot's notes file the Memory section opens at once, asked for by the chat menu's Memory. */
let pendingNotes: { botId: string; path: string } | null = null;

/** Opens a bot's Memory section on one conversation's notes (`threads/<conversation>.md`). */
export function openConversationNotes(botId: string, conversationId: string): void {
  pendingNotes = { botId, path: `threads/${conversationId}.md` };
  openProfileTab("memory");
}

/** The notes file asked for this bot, once. */
export function takePendingNotes(botId: string): string | null {
  if (pendingNotes?.botId !== botId) return null;
  const { path } = pendingNotes;
  pendingNotes = null;
  return path;
}
