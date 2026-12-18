import type { ThreadSummary } from "../../../../crew-rooms.js";
import { currentLocale, t } from "../../locales/use-locale.js";

/** A feed item: a thread, or a fold of closed threads with nothing pending. */
export type FeedItem = { kind: "thread"; thread: ThreadSummary } | { kind: "closed"; threads: ThreadSummary[] };

/** Threads oldest first; archived ones only when shown; runs of closed, quiet threads folded. */
export function feedItems(threads: readonly ThreadSummary[], showArchived: boolean, openFolds: boolean): FeedItem[] {
  const items: FeedItem[] = [];
  const sorted = threads.filter((thread) => showArchived || !thread.archivedAt).sort((a, b) => a.createdAt - b.createdAt);
  for (const thread of sorted) {
    const quiet = !!thread.closedAt && !thread.working && !thread.waiting && !thread.unread;
    const last = items.at(-1);
    if (quiet && !openFolds) {
      if (last?.kind === "closed") last.threads.push(thread); else items.push({ kind: "closed", threads: [thread] });
    } else items.push({ kind: "thread", thread });
  }
  return items;
}

export const repliesLabel = (count: number) => count === 0 ? t("teams.feed.noReplies") : t("teams.feed.replies", { count });
export const closedLabel = (count: number) => t("teams.feed.closedThreads", { count });

/** "just now", "5 minutes ago", "yesterday". */
export function whenLabel(at: number, now = Date.now()): string {
  const seconds = Math.round((at - now) / 1000);
  if (Math.abs(seconds) < 45) return t("teams.feed.justNow");
  const relative = new Intl.RelativeTimeFormat(currentLocale(), { numeric: "auto" });
  const minutes = Math.round(seconds / 60);
  if (Math.abs(minutes) < 60) return relative.format(minutes, "minute");
  const hours = Math.round(minutes / 60);
  if (Math.abs(hours) < 24) return relative.format(hours, "hour");
  return relative.format(Math.round(hours / 24), "day");
}

/** The mark a feed row carries: waiting for the user outranks unread. */
export function rowMark(thread: Pick<ThreadSummary, "waiting" | "unread">): "waiting" | "unread" | null {
  return thread.waiting ? "waiting" : thread.unread ? "unread" : null;
}

/** Whether the feed has room for a thread beside it: the feed keeps 420px beside a 360px thread. */
export const fitsBeside = (width: number) => width >= 420 + 360;
