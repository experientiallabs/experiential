import { randomUUID } from "node:crypto";
import type { CrewChat } from "../../../shared.js";
import type { NotifyRule, ShellSettings } from "./settings.js";

/**
 * done: a run finished with a reply. needs-you: a bot waits for an approval or an answer.
 * failed: a run ended in an error. spend: a spend cap was reached. info: anything else a feature reports.
 */
export const noticeKinds = ["done", "needs-you", "failed", "spend", "info"] as const;
export type NoticeKind = typeof noticeKinds[number];
/** What any Crew feature asks the shell to tell the person. */
export interface CrewNotice { kind: NoticeKind; title: string; body: string; chat?: CrewChat }
export interface FeedEntry extends CrewNotice {
  id: string;
  at: number;
  read: boolean;
  /** Whether a system banner was raised (false: the chat was open, or the settings kept it quiet). */
  shown: boolean;
}
export interface NotifierDeps {
  settings(): ShellSettings;
  /** The bot's or channel's own rule. */
  rule(chat: CrewChat): NotifyRule;
  /** The window has focus and shows this chat. */
  visible(chat: CrewChat): boolean;
  /** Raises a system banner; null when the system has none. */
  show(banner: { title: string; body: string; silent: boolean }, onClick: () => void): { close(): void } | null;
  /** Brings the window forward and opens the chat. */
  open(chat: CrewChat | null): void;
  changed(): void;
}

export const MAX_FEED = 200;
const keyOf = (chat: CrewChat) => `${chat.kind}:${chat.id}`;
const clean = (text: string, limit: number) => text.replace(/[\p{Cc}\p{Cf}]/gu, " ").replace(/\s+/g, " ").trim().slice(0, limit);

/** Decides which notices raise a banner, keeps the feed, and routes clicks to their chat. */
export class CrewNotifier {
  private entries: FeedEntry[] = [];
  /** One banner per bot or channel: a newer one replaces the older. */
  private readonly banners = new Map<string, { close(): void }>();
  constructor(private readonly deps: NotifierDeps) {}

  load(feed: unknown): void {
    this.entries = Array.isArray(feed) ? feed.filter((entry): entry is FeedEntry => !!entry && typeof entry.id === "string" && typeof entry.at === "number").slice(-MAX_FEED) : [];
  }
  feed(): FeedEntry[] { return [...this.entries].reverse(); }
  unreadCount(): number { return this.entries.filter((entry) => !entry.read).length; }

  /** Whether this notice may raise a banner, by the app's settings and the chat's rule. */
  allowed(notice: CrewNotice): boolean {
    const settings = this.deps.settings().notifications;
    if (!settings.enabled) return false;
    const kind = { done: settings.done, "needs-you": settings.needsYou, failed: settings.failed, spend: settings.spend, info: true }[notice.kind];
    if (!kind) return false;
    if (!notice.chat) return true;
    const rule = this.deps.rule(notice.chat);
    if (rule === "off") return false;
    if (rule === "needs-you") return notice.kind === "needs-you" || notice.kind === "spend";
    return true;
  }

  notify(input: CrewNotice): FeedEntry | null {
    const notice: CrewNotice = { kind: input.kind, title: clean(input.title, 120) || "Crew", body: clean(input.body, 240), ...(input.chat ? { chat: { kind: input.chat.kind, id: input.chat.id } } : {}) };
    if (notice.kind === "done" && !notice.body) return null;
    if (notice.chat && this.deps.rule(notice.chat) === "off") return null;
    // The open chat is where the person already looks; a spend notice still shows, as it stops work.
    const visible = !!notice.chat && this.deps.visible(notice.chat);
    const banner = this.allowed(notice) && (!visible || notice.kind === "spend");
    const entry: FeedEntry = { ...notice, id: randomUUID(), at: Date.now(), read: visible, shown: false };
    if (banner) {
      const key = notice.chat ? keyOf(notice.chat) : `app:${notice.kind}`;
      this.banners.get(key)?.close();
      const handle = this.deps.show({ title: notice.title, body: notice.body, silent: !this.deps.settings().notifications.sound }, () => this.open(entry.id));
      if (handle) { this.banners.set(key, handle); entry.shown = true; } else this.banners.delete(key);
    }
    // With the feed off, banners still show; nothing is kept for the Inbox.
    if (!this.deps.settings().notifications.feed) { if (banner) this.deps.changed(); return entry; }
    this.entries.push(entry);
    if (this.entries.length > MAX_FEED) this.entries.splice(0, this.entries.length - MAX_FEED);
    this.deps.changed();
    return entry;
  }

  /** A banner or a feed row was chosen: open its chat and read it. */
  open(id: string): void {
    const entry = this.entries.find((candidate) => candidate.id === id);
    if (!entry) return;
    this.deps.open(entry.chat ?? null);
    if (entry.chat) this.markRead(entry.chat); else if (!entry.read) { entry.read = true; this.deps.changed(); }
  }
  /** Opening a chat reads its notices and takes its banner away. */
  markRead(chat: CrewChat): void {
    let changed = false;
    for (const entry of this.entries) {
      if (!entry.read && entry.chat && keyOf(entry.chat) === keyOf(chat)) { entry.read = true; changed = true; }
    }
    this.banners.get(keyOf(chat))?.close();
    this.banners.delete(keyOf(chat));
    if (changed) this.deps.changed();
  }
  /**
   * A bot read these notices (notifications_mark_read). Only the ones that inform (done, info) are
   * marked: a needs-you, a failure or a spend cap waits for the person. Returns how many changed.
   */
  markReadBy(ids: readonly string[]): number {
    let count = 0;
    for (const entry of this.entries) {
      if (!entry.read && ids.includes(entry.id) && (entry.kind === "done" || entry.kind === "info")) { entry.read = true; count += 1; }
    }
    if (count) this.deps.changed();
    return count;
  }
  markAllRead(): void {
    for (const entry of this.entries) entry.read = true;
    this.deps.changed();
  }
  clear(): void {
    this.entries = [];
    this.deps.changed();
  }
  closeAll(): void {
    for (const banner of this.banners.values()) banner.close();
    this.banners.clear();
  }
}
