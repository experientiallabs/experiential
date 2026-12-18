import type { CrewBot, CrewSnooze, CrewThreadFolder, CrewThreadMeta } from "../../../shared.js";
import { t } from "../locales/use-locale.js";

/** The bot fields folders read. */
export type FolderedBot = Pick<CrewBot, "folders" | "threadMeta">;

export const foldersOf = (bot: FolderedBot): CrewThreadFolder[] => bot.folders;
export const metaOf = (bot: FolderedBot, conversationId: string): CrewThreadMeta => bot.threadMeta[conversationId] ?? {};

/** The icons a folder offers, by name; `FolderIcon` draws each as a lucide glyph. */
export const FOLDER_ICONS = ["folder", "briefcase", "home", "inbox", "lightbulb", "rocket", "palette", "flask", "book", "sprout", "star", "wrench"] as const;
export type FolderIconName = typeof FOLDER_ICONS[number];
export const DEFAULT_FOLDER_ICON: FolderIconName = "folder";
export const FOLDER_NAME_MAX = 80;

/** A stored icon as one of the offered names; anything else (an old emoji) draws as the plain folder. */
export function folderIconName(icon: string | undefined): FolderIconName {
  return (FOLDER_ICONS as readonly string[]).includes(icon ?? "") ? icon as FolderIconName : DEFAULT_FOLDER_ICON;
}

/** Whether a snooze still hides its thread: before its time, or until the thread changes after it started. */
export function isSnoozed(snooze: CrewSnooze | undefined, updatedAt: number, now: number): boolean {
  if (!snooze) return false;
  return "until" in snooze ? now < snooze.until : updatedAt <= snooze.since;
}

/** When the next timed snooze of these ends, or null. The sidebar re-renders then. */
export function nextWake(metas: readonly (CrewThreadMeta | undefined)[], now: number): number | null {
  let soonest: number | null = null;
  for (const meta of metas) {
    const snooze = meta?.snooze;
    if (snooze && "until" in snooze && snooze.until > now && (soonest === null || snooze.until < soonest)) soonest = snooze.until;
  }
  return soonest;
}

export type SnoozeChoice = "activity" | "evening" | "morning";
export const snoozeChoices: readonly SnoozeChoice[] = ["activity", "evening", "morning"];
/** A snooze choice in the window's language. */
export const snoozeLabel = (choice: SnoozeChoice) => t(`shellui.snooze.${choice}`);

/** The snooze a choice makes: 6 PM today (tomorrow once it is past), or 9 AM tomorrow, in local time. */
export function snoozeFor(choice: SnoozeChoice, now: number): CrewSnooze {
  const at = (hour: number, days: number) => { const date = new Date(now); date.setDate(date.getDate() + days); date.setHours(hour, 0, 0, 0); return date.getTime(); };
  switch (choice) {
    case "activity": return { untilActivity: true, since: now };
    case "evening": { const today = at(18, 0); return { until: today > now ? today : at(18, 1) }; }
    case "morning": return { until: at(9, 1) };
  }
}

/** A thread as folder grouping needs it. */
export interface Groupable { id: string; main: boolean }

/**
 * Splits a bot's listed threads into loose ones (the main thread always, and threads with no or an
 * unknown folder) and each folder's, in the bot's folder order. Empty folders stay listed.
 */
export function groupThreads<T extends Groupable>(bot: FolderedBot, entries: readonly T[]): { loose: T[]; folders: { folder: CrewThreadFolder; threads: T[] }[] } {
  const folders = foldersOf(bot).map((folder) => ({ folder, threads: [] as T[] }));
  const byId = new Map(folders.map((group) => [group.folder.id, group]));
  const loose: T[] = [];
  for (const entry of entries) {
    const group = entry.main ? undefined : byId.get(metaOf(bot, entry.id).folder ?? "");
    if (group) group.threads.push(entry); else loose.push(entry);
  }
  return { loose, folders };
}

/** What a collapsed folder still shows of its threads. */
export interface FolderMarks { waiting: boolean; working: boolean; unread: boolean }
export function folderMarks(statuses: readonly { working: boolean; waiting: number; queued: boolean; awaitingApproval: boolean; unread: boolean }[]): FolderMarks {
  return {
    waiting: statuses.some((status) => status.awaitingApproval || status.waiting > 0 || status.queued),
    working: statuses.some((status) => status.working),
    unread: statuses.some((status) => status.unread),
  };
}

const COLLAPSED_KEY = "crew.sidebar.folders.collapsed";
/** Collapsed folders, as `<bot id>:<folder id>`, kept on this computer. */
export function loadCollapsed(): Set<string> {
  try { return new Set(JSON.parse(localStorage.getItem(COLLAPSED_KEY) ?? "[]") as string[]); } catch { return new Set(); }
}
export function saveCollapsed(collapsed: ReadonlySet<string>): void {
  try { localStorage.setItem(COLLAPSED_KEY, JSON.stringify([...collapsed])); } catch { /* kept for this session only */ }
}
