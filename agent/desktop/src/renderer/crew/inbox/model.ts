import { approvalPhrase } from "../tool-phrase.js";
import { plainText } from "../plain-text.js";
import { looksLikeWireError, plainError } from "../chat/ending/classify.js";
import { t } from "../locales/use-locale.js";
import type { Conversation, CrewChat, CrewInboxItem, CrewInboxKind, CrewRoster, ToolApproval } from "../../../shared.js";

/** How long an opened item stays on screen, with the window focused, before it counts as read. */
export const READ_AFTER_MS = 2000;
/** The most finished conversations listed below the inbox. */
export const FINISHED_LIMIT = 10;

/** Kinds that wait on the user; `finished` is activity. */
export function needsYou(kind: CrewInboxKind): boolean { return kind !== "finished"; }

/** The word a row leads with. */
export function reasonWord(kind: CrewInboxKind): string {
  switch (kind) {
    case "asked": return t("shellui.inbox.reason.asked");
    case "approval": return t("shellui.inbox.reason.approval");
    case "messaged": return t("shellui.inbox.reason.messaged");
    case "failed": return t("shellui.inbox.reason.failed");
    case "finished": return t("shellui.inbox.reason.finished");
  }
}

export const waitingItems = (items: readonly CrewInboxItem[]) => items.filter((item) => !item.done && needsYou(item.kind));
export const unreadItems = (items: readonly CrewInboxItem[]) => items.filter((item) => !item.done && !item.read);
/** A count for a quiet badge: "9+" past nine. */
export const countLabel = (count: number) => count > 9 ? "9+" : String(count);

/** The panel's headline and its one-line hint. */
export function headlineCopy(waiting: number, unread: number): { title: string; hint: string } {
  if (waiting > 0) return { title: t("shellui.inbox.headline.waiting", { count: waiting }), hint: t("shellui.inbox.headline.waitingHint") };
  if (unread > 0) return { title: t("shellui.inbox.headline.unread", { count: unread }), hint: t("shellui.inbox.headline.unreadHint") };
  return { title: t("shellui.inbox.headline.clear"), hint: t("shellui.inbox.headline.clearHint") };
}

/** The bot or channel a conversation belongs to. */
export function chatOfConversation(roster: CrewRoster, conversationId: string): CrewChat | null {
  for (const bot of roster.bots) {
    if (bot.conversationId === conversationId) return { kind: "bot", id: bot.id };
    if (bot.threads.includes(conversationId)) return { kind: "bot", id: bot.id, thread: conversationId };
  }
  const channel = roster.channels.find((entry) => entry.conversationId === conversationId);
  return channel ? { kind: "channel", id: channel.id } : null;
}

const firstSeen = new Map<string, number>();
/** Tool requests waiting for a decision, as inbox items. They live in the window, not in the saved inbox. */
export function approvalItems(reviews: readonly ToolApproval[], roster: CrewRoster, now = Date.now()): CrewInboxItem[] {
  const items: CrewInboxItem[] = [];
  for (const review of reviews) {
    const chat = chatOfConversation(roster, review.conversationId);
    if (!chat) continue;
    if (!firstSeen.has(review.id)) firstSeen.set(review.id, now);
    const botId = chat.kind === "bot" ? chat.id : roster.channels.find((entry) => entry.id === chat.id)?.leadId ?? "";
    items.push({
      id: `approval:${review.id}`, kind: "approval", chat, conversationId: review.conversationId, botId, reviewId: review.id,
      request: { provider: review.provider, tool: review.tool, ...review.sensitive ? { sensitive: review.sensitive } : {} },
      // What the bot wants, in words: the app's name, or the tool described (never its raw id).
      headline: t("shellui.inbox.wantsTool", { action: approvalPhrase(t, review) }),
      text: JSON.stringify(review.arguments, null, 2).slice(0, 4000), at: firstSeen.get(review.id)!, read: false, done: false,
    });
  }
  return items;
}

/**
 * An item in the words a person reads: Markdown as plain text, and a failure's wire error ("402
 * (invalid_request_error): ...") as its plain headline and cause. The raw text stays in `details`.
 */
export function itemWords(item: Pick<CrewInboxItem, "kind" | "headline" | "text">): { headline: string; text: string; details: string | null } {
  if (item.kind === "failed" && (looksLikeWireError(item.headline) || looksLikeWireError(item.text))) {
    const plain = plainError(item.text || item.headline);
    return { headline: plain.title, text: plain.cause.replaceAll("{name}", t("crew.app.theBot")).replaceAll("{model}", t("chatui.end.thisModel")), details: item.text || item.headline };
  }
  if (item.kind === "approval") return { headline: item.headline, text: item.text, details: null };
  return { headline: plainText(item.headline), text: plainText(item.text), details: null };
}

/** Every word of the query appears in the sender, the conversation, the headline, the text or the choices. */
export function matchesSearch(item: CrewInboxItem, query: string, names: { sender: string; conversation: string }): boolean {
  const words = query.toLowerCase().split(/\s+/).filter(Boolean);
  if (!words.length) return true;
  const haystack = [names.sender, names.conversation, item.headline, item.text, ...(item.options ?? [])].join("\n").toLowerCase();
  return words.every((word) => haystack.includes(word));
}

/** The groups the panel lists: waiting on the user first, then activity. Newest first in each. */
export function groupItems(items: readonly CrewInboxItem[]): { forYou: CrewInboxItem[]; activity: CrewInboxItem[]; done: CrewInboxItem[] } {
  const sorted = [...items].sort((a, b) => b.at - a.at);
  return {
    forYou: sorted.filter((item) => !item.done && needsYou(item.kind)),
    activity: sorted.filter((item) => !item.done && !needsYou(item.kind)),
    done: sorted.filter((item) => item.done),
  };
}

/** Where the reading view goes after an item is settled: the next one, else the previous one, else the list. */
export function nextAfter(ids: readonly string[], current: string): string | null {
  const index = ids.indexOf(current);
  if (index < 0) return ids[0] ?? null;
  return ids[index + 1] ?? ids[index - 1] ?? null;
}

/** What the user sends to answer a question: the chosen option, then the note. */
export function answerText(option: string | null, note: string): string {
  return [option?.trim(), note.trim()].filter(Boolean).join("\n\n");
}

export type ConversationStatus = "working" | "waiting" | "unread" | "read";
/** One conversation listed below the inbox: a bot's thread or main conversation, or a channel's. */
export interface ConversationRow {
  chat: CrewChat;
  conversationId: string;
  /** "bot:<id>" or "channel:<id>", for the owner filter. */
  owner: string;
  ownerName: string;
  title: string;
  status: ConversationStatus;
  pinned: boolean;
  updatedAt: number;
}

/** Every open conversation of the roster, newest first. `statusOf` reads the window's live status. */
export function conversationRows(roster: CrewRoster, conversations: readonly Conversation[], statusOf: (chat: CrewChat) => ConversationStatus): ConversationRow[] {
  const byId = new Map(conversations.map((conversation) => [conversation.id, conversation]));
  const rows: ConversationRow[] = [];
  for (const bot of roster.bots) {
    if (bot.archivedAt) continue;
    for (const id of [bot.conversationId, ...bot.threads]) {
      const conversation = byId.get(id);
      if (conversation?.archived) continue;
      const chat: CrewChat = id === bot.conversationId ? { kind: "bot", id: bot.id } : { kind: "bot", id: bot.id, thread: id };
      const title = id === bot.conversationId ? bot.name : conversation?.title || t("shellui.inbox.newConversation");
      rows.push({ chat, conversationId: id, owner: `bot:${bot.id}`, ownerName: bot.name, title, status: statusOf(chat), pinned: bot.pinned, updatedAt: conversation?.updatedAt ?? bot.createdAt });
    }
  }
  for (const channel of roster.channels) {
    const conversation = byId.get(channel.conversationId);
    const chat: CrewChat = { kind: "channel", id: channel.id };
    rows.push({ chat, conversationId: channel.conversationId, owner: `channel:${channel.id}`, ownerName: `#${channel.name}`, title: `#${channel.name}`, status: statusOf(chat), pinned: channel.pinned, updatedAt: conversation?.updatedAt ?? channel.createdAt });
  }
  return rows.sort((a, b) => b.updatedAt - a.updatedAt);
}

export type StatusFilter = "any" | "working" | "waiting" | "read";
/** Applies the two filters of the conversation list. `owner` is "all" or a row's owner key. */
export function filterRows(rows: readonly ConversationRow[], owner: string, status: StatusFilter): ConversationRow[] {
  return rows.filter((row) => (owner === "all" || row.owner === owner) && (status === "any" || row.status === status));
}
