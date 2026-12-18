import type { Conversation, CrewBot, CrewChat, CrewQueueItem } from "../../../shared.js";

/** Why a waiting message has not started, in plain words. */
export function queueReasonText(item: Pick<CrewQueueItem, "reason" | "problem">, botName: string, limit: number | null, archived = false): string {
  switch (item.reason) {
    case "paused": return `Waiting: ${botName} is ${archived ? "archived" : "paused"}`;
    case "busy": return "Waiting for the current reply";
    case "limit": return limit ? `Waiting for a free slot (${limit} ${limit === 1 ? "thread" : "threads"} at once)` : "Waiting for a free slot";
    case "failed": return `Could not start: ${item.problem?.trim() || "something went wrong"}`;
  }
}

/** What a waiting message can do: hand it over now (busy, limit), try again (failed). A paused bot's message waits for Resume. */
export function queueActions(item: Pick<CrewQueueItem, "reason">): { sendNow: boolean; retry: boolean } {
  return { sendNow: item.reason === "busy" || item.reason === "limit", retry: item.reason === "failed" };
}

/** The message on one line, for labels. */
export function oneLine(text: string, max = 80): string {
  const line = text.replace(/\s+/g, " ").trim();
  return line.length > max ? `${line.slice(0, max - 1)}…` : line;
}

export interface ThreadRow { conversationId: string; chat: CrewChat; title: string; updatedAt: number; main: boolean; archived: boolean }

/** The chat a bot's conversation opens: its main conversation carries no thread. */
export function threadChat(bot: Pick<CrewBot, "id" | "conversationId">, conversationId: string): CrewChat {
  return conversationId === bot.conversationId ? { kind: "bot", id: bot.id } : { kind: "bot", id: bot.id, thread: conversationId };
}

/** A bot's conversations: the main one first, then threads newest first; archived threads apart, newest first. */
export function botThreads(bot: Pick<CrewBot, "id" | "conversationId" | "threads">, conversations: readonly Conversation[]): { open: ThreadRow[]; archived: ThreadRow[] } {
  const byId = new Map(conversations.map((entry) => [entry.id, entry]));
  const row = (id: string): ThreadRow => {
    const conversation = byId.get(id), main = id === bot.conversationId;
    return { conversationId: id, chat: threadChat(bot, id), title: main ? "Main" : conversation?.title?.trim() || "New thread",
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
