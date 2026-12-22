import type { Conversation, CrewBot, CrewChannel, CrewChatKind, CrewMove, CrewRoster } from "../../../shared.js";
import type { CrewChatStatus } from "../shell.js";
import { t } from "../locales/use-locale.js";
import { mainThreadTitle } from "../bot-panel/model.js";

/** The second line of a row: what needs the person first, then what the bot is doing, then who it is. */
export function rowLine(status: CrewChatStatus, fallback: string): string {
  if (status.awaitingApproval) return t("crew.sidebar.lineApproval");
  // Pause wins over work: a turn that is still finishing reads "Pausing", never "Working" beside "Paused".
  if (status.paused) return status.working ? t("shellui.row.pausing") : t("shellui.app.paused");
  // Work shown alone would hide a message waiting behind it: the line names both.
  if (status.working) return status.queued || status.waiting > 0 ? t("roster.row.workingQueued", { step: status.step || t("shellui.status.working") }) : status.step || t("shellui.status.working");
  if (status.queued) return t("crew.sidebar.lineQueued");
  if (status.waiting > 0) return t("shellui.app.waiting", { count: status.waiting });
  if (status.failed) return t("shellui.row.failed");
  return fallback;
}

/**
 * The tone of a row's line: a request for the person, a failure, a message queued to start (it will
 * run by itself), or none. Paused reads muted: nothing starts until the person resumes it.
 */
export function rowTone(status: CrewChatStatus, line: string): "approval" | "failed" | "queued" | undefined {
  if (status.awaitingApproval) return "approval";
  if (status.paused) return undefined;
  if (status.failed && line === t("shellui.row.failed")) return "failed";
  return !status.working && (status.queued || status.waiting > 0) ? "queued" : undefined;
}

/** The words a row's accessible name adds to the record's name ("Nova, working"). */
export function rowLabelSuffix(status: CrewChatStatus): string {
  if (status.awaitingApproval) return t("crew.sidebar.labelApproval");
  if (status.paused) return t("shellui.row.labelPaused");
  if (status.working) return `${t("crew.sidebar.labelWorking")}${status.queued || status.waiting > 0 ? t("crew.sidebar.labelQueued") : ""}`;
  if (status.queued || status.waiting > 0) return t("crew.sidebar.labelQueued");
  return status.unread ? t("crew.sidebar.labelNewReply") : "";
}

/** One of a bot's conversations as the sidebar lists it. */
export interface ThreadEntry { id: string; title: string; main: boolean; updatedAt: number }

/** A bot's conversations: the main one first (named by what it is about), then its threads, archived ones left out. */
export function threadsOf(bot: CrewBot, conversations: readonly Conversation[]): ThreadEntry[] {
  const byId = new Map(conversations.map((conversation) => [conversation.id, conversation]));
  const rest = bot.threads.filter((id) => id !== bot.conversationId && !byId.get(id)?.archived)
    .map((id) => ({ id, title: byId.get(id)?.title.trim() || t("shellui.threads.new"), main: false, updatedAt: byId.get(id)?.updatedAt ?? 0 }));
  return [{ id: bot.conversationId, title: mainThreadTitle(bot, byId.get(bot.conversationId)), main: true, updatedAt: byId.get(bot.conversationId)?.updatedAt ?? 0 }, ...rest];
}

/** What a search leaves: matching bots and channels, and for each bot the threads whose titles match. */
export interface SearchResult { bots: Set<string>; channels: Set<string>; threads: Map<string, Set<string>> }

const normalize = (text: string) => text.normalize("NFKD").replace(/\p{M}/gu, "").toLowerCase();

/**
 * Filters the roster by a query over bot names and roles, channel names, and conversation titles.
 * A bot that matches only by a thread stays listed with that thread. Null for an empty query.
 */
export function searchRoster(roster: CrewRoster, conversations: readonly Conversation[], query: string): SearchResult | null {
  const words = normalize(query).split(/\s+/).filter(Boolean);
  if (!words.length) return null;
  const hit = (...texts: (string | undefined)[]) => {
    const haystack = normalize(texts.filter(Boolean).join(" "));
    return words.every((word) => haystack.includes(word));
  };
  const title = new Map(conversations.map((conversation) => [conversation.id, conversation.title]));
  const result: SearchResult = { bots: new Set(), channels: new Set(), threads: new Map() };
  for (const bot of roster.bots) {
    const threads = new Set(threadsOf(bot, conversations).filter((entry) => !entry.main && hit(entry.title)).map((entry) => entry.id));
    if (threads.size) result.threads.set(bot.id, threads);
    if (threads.size || hit(bot.name, bot.role) || hit(title.get(bot.conversationId))) result.bots.add(bot.id);
  }
  for (const channel of roster.channels) if (hit(channel.name, title.get(channel.conversationId))) result.channels.add(channel.id);
  return result;
}

/** Bots the sidebar lists, in the host's order: not archived; hidden ones only when shown. */
export function listedBots(bots: readonly CrewBot[]): { visible: CrewBot[]; hidden: CrewBot[]; archived: CrewBot[] } {
  const active = bots.filter((bot) => bot.archivedAt === null);
  return { visible: active.filter((bot) => !bot.hidden), hidden: active.filter((bot) => bot.hidden), archived: bots.filter((bot) => bot.archivedAt !== null) };
}

/** Alt+Up/Down: the move that swaps a row with its neighbour in the list it is shown in; null at an end. */
export function stepMove(kind: CrewChatKind, ids: readonly string[], id: string, delta: -1 | 1): CrewMove | null {
  const index = ids.indexOf(id);
  const target = ids[index + delta];
  if (index < 0 || target === undefined) return null;
  return { kind, id, target, edge: delta < 0 ? "before" : "after" };
}

/** Which half of a row the pointer is over. */
export function dropEdge(top: number, height: number, y: number): "before" | "after" {
  return y < top + height / 2 ? "before" : "after";
}

/** The move a drop makes; null when the row would land where it already is. */
export function dropMove(kind: CrewChatKind, ids: readonly string[], id: string, target: string, edge: "before" | "after"): CrewMove | null {
  const from = ids.indexOf(id), to = ids.indexOf(target);
  if (from < 0 || to < 0 || from === to) return null;
  if (edge === "before" && to === from + 1) return null;
  if (edge === "after" && to === from - 1) return null;
  return { kind, id, target, edge };
}

/** The position a moved row ends at (1-based), for the screen reader announcement. */
export function positionAfter(ids: readonly string[], move: CrewMove): number {
  const rest = ids.filter((id) => id !== move.id);
  const at = rest.indexOf(move.target);
  return (move.edge === "before" ? at : at + 1) + 1;
}

/** A channel's subtitle: its lead and members by name. */
export function channelMembers(channel: CrewChannel, bots: readonly CrewBot[]): string {
  const name = (id: string) => bots.find((bot) => bot.id === id)?.name;
  return [name(channel.leadId), ...channel.memberIds.filter((id) => id !== channel.leadId).map(name)].filter(Boolean).join(", ");
}
