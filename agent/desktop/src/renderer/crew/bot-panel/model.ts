import { t } from "../locales/use-locale.js";
import type { Conversation, CrewBot, CrewChat, CrewQueueItem } from "../../../shared.js";

/** Why a waiting message has not started, in plain words. */
export function queueReasonText(item: Pick<CrewQueueItem, "reason" | "problem">, botName: string, limit: number | null, archived = false): string {
  switch (item.reason) {
    // The bot's state is said once in its row and panel; the queue only names it.
    case "paused": return archived ? t("shellui.threads.archived") : t("shellui.app.paused");
    case "cap": return t("shellui.queue.cap", { name: botName });
    case "stopped": return t("shellui.queue.stopped");
    case "busy": return t("shellui.queue.busy");
    case "limit": return limit ? t("shellui.queue.limit", { count: limit }) : t("shellui.queue.limitAny");
    case "failed": return t("shellui.queue.failed", { problem: item.problem?.trim() || t("shellui.queue.somethingWrong") });
  }
}

/** What a waiting message can do: hand it over now (busy, limit), try again (failed). A paused bot's message waits for Resume. */
export function queueActions(item: Pick<CrewQueueItem, "reason">): { sendNow: boolean; retry: boolean } {
  return { sendNow: item.reason === "busy" || item.reason === "limit" || item.reason === "stopped", retry: item.reason === "failed" };
}

/** The message on one line, for labels. */
export function oneLine(text: string, max = 80): string {
  const line = text.replace(/\s+/g, " ").trim();
  return line.length > max ? `${line.slice(0, max - 1)}…` : line;
}

export interface ThreadRow { conversationId: string; chat: CrewChat; title: string; updatedAt: number; main: boolean; archived: boolean }

/** The host's title for a conversation that has not been named yet. */
const UNNAMED = "New conversation";
/**
 * A bot's main conversation by what it is about: its first message's summary (the title the host
 * gives it), else the bot's own name. Never a bare "Main".
 */
export function mainThreadTitle(bot: Pick<CrewBot, "name">, conversation?: { title?: string }): string {
  const title = conversation?.title?.trim();
  return title && title !== UNNAMED ? title : bot.name;
}

/** The chat a bot's conversation opens: its main conversation carries no thread. */
export function threadChat(bot: Pick<CrewBot, "id" | "conversationId">, conversationId: string): CrewChat {
  return conversationId === bot.conversationId ? { kind: "bot", id: bot.id } : { kind: "bot", id: bot.id, thread: conversationId };
}

/** A bot's conversations: the main one first, then threads newest first; archived threads apart, newest first. */
export function botThreads(bot: Pick<CrewBot, "id" | "name" | "conversationId" | "threads">, conversations: readonly Conversation[]): { open: ThreadRow[]; archived: ThreadRow[] } {
  const byId = new Map(conversations.map((entry) => [entry.id, entry]));
  const row = (id: string): ThreadRow => {
    const conversation = byId.get(id), main = id === bot.conversationId;
    return { conversationId: id, chat: threadChat(bot, id), title: main ? mainThreadTitle(bot, conversation) : conversation?.title?.trim() || t("shellui.threads.new"),
      updatedAt: conversation?.updatedAt ?? 0, main, archived: !main && conversation?.archived === true };
  };
  const newest = (a: ThreadRow, b: ThreadRow) => b.updatedAt - a.updatedAt;
  const threads = [...new Set(bot.threads)].filter((id) => id !== bot.conversationId).map(row);
  return {
    open: [row(bot.conversationId), ...threads.filter((entry) => !entry.archived).sort(newest)],
    archived: threads.filter((entry) => entry.archived).sort(newest),
  };
}

/** Threads whose title holds every word of the query, ignoring case. */
export function filterThreads(rows: readonly ThreadRow[], query: string): ThreadRow[] {
  const words = query.toLowerCase().split(/\s+/).filter(Boolean);
  return words.length ? rows.filter((entry) => words.every((word) => entry.title.toLowerCase().includes(word))) : [...rows];
}

/** The bot's most recently changed conversations that are not working now, newest first. */
export function recentThreads(rows: readonly ThreadRow[], working: (row: ThreadRow) => boolean, count = 3): ThreadRow[] {
  return rows.filter((entry) => entry.updatedAt > 0 && !working(entry)).sort((a, b) => b.updatedAt - a.updatedAt).slice(0, count);
}

/** The thread limit a bot runs at: its own, else the app's default. */
export function threadLimitOf(bot: Pick<CrewBot, "settings"> | undefined, fallback: number | null): number | null {
  return bot?.settings.threadLimit ?? fallback;
}

/** Why a thread cannot be picked for a bulk action, or null when it can. */
export function unselectableReason(row: Pick<ThreadRow, "main">, running: boolean): string | null {
  if (row.main) return t("shellui.threads.mainLocked");
  if (running) return t("shellui.threads.runningLocked");
  return null;
}

/**
 * Shift-click: every selectable id between the anchor and the clicked one (in list order) takes the
 * clicked one's new state. Without an anchor in the list, only the clicked one changes.
 */
export function rangeSelect(order: readonly string[], selected: ReadonlySet<string>, anchor: string | null, id: string, selectable: (id: string) => boolean): Set<string> {
  const next = new Set(selected);
  const on = !selected.has(id);
  const from = anchor === null ? -1 : order.indexOf(anchor), to = order.indexOf(id);
  const [low, high] = from < 0 || to < 0 ? [to, to] : [Math.min(from, to), Math.max(from, to)];
  for (const entry of low < 0 ? [id] : order.slice(low, high + 1)) {
    if (!selectable(entry)) continue;
    if (on) next.add(entry); else next.delete(entry);
  }
  return next;
}

export const THIRTY_DAYS_MS = 30 * 24 * 60 * 60 * 1000;
/** Threads last changed more than 30 days ago. */
export const olderThan30Days = (row: Pick<ThreadRow, "updatedAt">, now: number) => row.updatedAt > 0 && now - row.updatedAt > THIRTY_DAYS_MS;
