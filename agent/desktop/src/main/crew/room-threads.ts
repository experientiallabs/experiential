import type { CrewChannel, Turn } from "../../shared.js";
import type { RoomThread, ThreadSummary } from "../../crew-rooms.js";
import type { CrewGateway } from "../crew-features/types.js";
import { passed, visibleText } from "./room-prompts.js";

/** What the thread list needs from the app. */
export interface ThreadHost {
  load(channelId: string): Promise<RoomThread[] | null>;
  save(channelId: string, threads: RoomThread[]): Promise<void>;
  newConversation(project?: string): Promise<{ id: string }>;
  forkConversation(conversationId: string): Promise<{ id: string }>;
  deleteConversation(conversationId: string): Promise<void>;
  history(conversationId: string): Promise<Turn[]>;
  changed(channelId: string): void;
  now(): number;
}

export const MAX_THREADS = 200;
const TITLE_LENGTH = 48;
const clip = (value: string, limit: number) => value.length > limit ? `${value.slice(0, limit - 1).trimEnd()}…` : value;
/** A thread's title from its first line: one line, at most 48 characters. */
export function firstLineTitle(text: string): string {
  return clip(text.replace(/^\/goal\s+/i, "").replace(/\s+/g, " ").trim(), TITLE_LENGTH);
}

/** The threads of every channel: the channel's own conversation (its main thread) and the ones started beside it. */
export class RoomThreads {
  private readonly lists = new Map<string, RoomThread[]>();
  /** Thread conversation, then its channel: answers "whose conversation is this" without waiting. */
  private readonly owners = new Map<string, string>();
  private writing: Promise<unknown> = Promise.resolve();
  constructor(private readonly host: ThreadHost) {}

  /** Loads the lists of these channels, so their threads are known before any run ends. */
  async preload(channelIds: string[]): Promise<void> {
    for (const id of channelIds) await this.loaded(id);
  }
  private async loaded(channelId: string): Promise<RoomThread[]> {
    let list = this.lists.get(channelId);
    if (!list) {
      list = await this.host.load(channelId) ?? [];
      this.lists.set(channelId, list);
      for (const thread of list) this.owners.set(thread.conversationId, channelId);
    }
    return list;
  }
  /** The channel a thread conversation belongs to (not its main conversation, which the roster knows). */
  owner(conversationId: string): string | null { return this.owners.get(conversationId) ?? null; }
  /** A loaded thread's title, without waiting (null when the list is not loaded or it has none). */
  cachedTitle(channelId: string, conversationId: string): string | null {
    return this.lists.get(channelId)?.find((thread) => thread.conversationId === conversationId)?.title || null;
  }

  private change<T>(channelId: string, action: (list: RoomThread[]) => T | Promise<T>): Promise<T> {
    const result = this.writing.then(async () => {
      const list = await this.loaded(channelId);
      const value = await action(list);
      await this.host.save(channelId, list);
      this.host.changed(channelId);
      return value;
    });
    this.writing = result.catch(() => {});
    return result;
  }
  private main(channel: CrewChannel, list: RoomThread[]): RoomThread {
    let main = list.find((thread) => thread.conversationId === channel.conversationId);
    if (!main) {
      main = { conversationId: channel.conversationId, title: "", createdAt: channel.createdAt, lastAt: channel.createdAt, pinned: false, unread: false };
      list.unshift(main);
    }
    return main;
  }
  /** Every thread of a channel, the main one first. */
  async list(channel: CrewChannel): Promise<RoomThread[]> {
    const list = await this.loaded(channel.id);
    if (!list.some((thread) => thread.conversationId === channel.conversationId)) await this.change(channel.id, (current) => { this.main(channel, current); });
    return structuredClone(list);
  }
  async get(channel: CrewChannel, conversationId: string): Promise<RoomThread> {
    const thread = (await this.list(channel)).find((entry) => entry.conversationId === conversationId);
    if (!thread) throw new Error("This thread no longer exists.");
    return thread;
  }
  /** Checks that a conversation is one of the channel's threads; the main thread when absent. */
  async conversation(channel: CrewChannel, conversationId: string | undefined): Promise<string> {
    if (conversationId === undefined || conversationId === channel.conversationId) return channel.conversationId;
    if (this.owners.get(conversationId) !== channel.id) throw new Error("This thread no longer exists.");
    return conversationId;
  }

  async create(channel: CrewChannel, seed?: string[]): Promise<RoomThread> {
    const list = await this.loaded(channel.id);
    if (list.length >= MAX_THREADS) throw new Error(`“${channel.name}” has ${MAX_THREADS} threads. Delete some before starting another.`);
    const conversation = await this.host.newConversation(channel.folder.kind === "project" ? channel.folder.path : undefined);
    const now = this.host.now();
    const thread: RoomThread = { conversationId: conversation.id, title: "", createdAt: now, lastAt: now, pinned: false, unread: false, ...(seed?.length ? { seed } : {}) };
    this.owners.set(thread.conversationId, channel.id);
    await this.change(channel.id, (current) => { this.main(channel, current); current.push(thread); });
    return thread;
  }

  async update(channel: CrewChannel, conversationId: string, change: (thread: RoomThread) => void): Promise<RoomThread> {
    return this.change(channel.id, (list) => {
      this.main(channel, list);
      const thread = list.find((entry) => entry.conversationId === conversationId);
      if (!thread) throw new Error("This thread no longer exists.");
      change(thread);
      return structuredClone(thread);
    });
  }

  async fork(channel: CrewChannel, conversationId: string): Promise<RoomThread> {
    const source = await this.get(channel, conversationId);
    const copy = await this.host.forkConversation(conversationId);
    const now = this.host.now();
    const thread: RoomThread = { conversationId: copy.id, title: source.title ? clip(`${source.title} (copy)`, 80) : "", ...(source.title ? { titledBy: "user" as const } : {}),
      createdAt: now, lastAt: now, pinned: false, unread: false };
    this.owners.set(thread.conversationId, channel.id);
    await this.change(channel.id, (list) => { list.push(thread); });
    return thread;
  }

  /** Deletes threads and their conversations; never the main thread. */
  async remove(channel: CrewChannel, conversationIds: string[]): Promise<number> {
    const doomed = (await this.list(channel)).filter((thread) => conversationIds.includes(thread.conversationId) && thread.conversationId !== channel.conversationId);
    for (const thread of doomed) await this.host.deleteConversation(thread.conversationId);
    await this.change(channel.id, (list) => {
      for (const thread of doomed) {
        list.splice(list.findIndex((entry) => entry.conversationId === thread.conversationId), 1);
        this.owners.delete(thread.conversationId);
      }
    });
    return doomed.length;
  }
  /** A removed channel takes its threads with it. */
  async forget(channelId: string): Promise<void> {
    for (const thread of await this.loaded(channelId)) {
      if (this.owners.get(thread.conversationId) === channelId) await this.host.deleteConversation(thread.conversationId).catch(() => {});
      this.owners.delete(thread.conversationId);
    }
    this.lists.set(channelId, []);
    await this.host.save(channelId, []);
  }

  /** The feed's view of each thread: first line, replies, the last two, who works in it. */
  async summaries(channel: CrewChannel, extra: (conversationId: string) => { working?: string; origins: Record<string, string>; botOf: Record<string, string> }): Promise<ThreadSummary[]> {
    const list = await this.list(channel);
    return Promise.all(list.map(async (thread) => {
      const turns = await this.host.history(thread.conversationId).catch(() => [] as Turn[]);
      const { working, origins, botOf } = extra(thread.conversationId);
      const start = turns[0]?.events.find((event) => event.type === "run_start");
      const replies = turns.flatMap((turn) => {
        const text = turn.events.flatMap((event) => event.type === "text" ? [event.delta] : []).join("");
        return passed(text) ? [] : [{ botId: botOf[turn.id], text: clip(visibleText(text).replace(/\s+/g, " "), 200), at: turn.events.at(-1)?.ts ?? thread.lastAt }];
      });
      const first = start?.type === "run_start" && start.prompt.trim() ? start.prompt : thread.seed?.[0] ?? thread.title;
      return {
        ...thread, main: thread.conversationId === channel.conversationId, firstLine: clip(first.replace(/^\/goal\s+/i, "").replace(/\s+/g, " ").trim(), 200),
        startedBy: turns[0] && origins[turns[0].id] && origins[turns[0].id] !== "user" ? botOf[turns[0].id] ?? "user" : "user",
        replies: replies.length, last: replies.slice(-2).map(({ botId, text, at }) => ({ ...(botId ? { botId } : {}), text, at })),
        ...(working ? { working } : {}), waiting: false,
      };
    }));
  }
}

/**
 * A thread title from a small gateway model: up to 12 lines of 300 characters, 1,500 in all, within
 * 30 seconds. A model that answers KEEP leaves the current title. Null on any failure.
 */
export async function modelTitle(gateway: CrewGateway, model: string, lines: readonly string[], current: string, fetcher: typeof fetch = fetch): Promise<string | null> {
  let budget = 1500;
  const excerpt: string[] = [];
  for (const line of lines.slice(0, 12)) {
    const clipped = clip(line.replace(/\s+/g, " ").replace(/\b(?:sk|xpl|ghp|gho|xox[bp])[-_][A-Za-z0-9_-]{8,}\b/g, "[key]"), 300);
    if (clipped.length > budget) break;
    budget -= clipped.length;
    excerpt.push(clipped);
  }
  const abort = new AbortController();
  const timer = setTimeout(() => abort.abort(), 30_000);
  try {
    const response = await fetcher(`${gateway.baseUrl.replace(/\/+$/, "")}/chat/completions`, {
      method: "POST", signal: abort.signal, headers: { "content-type": "application/json", authorization: `Bearer ${gateway.apiKey}` },
      body: JSON.stringify({ model, stream: true, temperature: 0, max_tokens: 30, messages: [
        { role: "system", content: `Name this group-chat thread in at most 6 plain words, no quotes or trailing period.${current ? ` Its title is "${current}"; answer KEEP if it still fits.` : ""} Answer with the title only.` },
        { role: "user", content: excerpt.join("\n") },
      ] }),
    });
    if (!response.ok) return null;
    const body = await response.text();
    let text = "";
    for (const line of body.split("\n")) {
      const data = line.startsWith("data:") ? line.slice(5).trim() : "";
      if (!data || data === "[DONE]") continue;
      try { text += (JSON.parse(data) as { choices?: { delta?: { content?: string } }[] }).choices?.[0]?.delta?.content ?? ""; } catch { /* ignore a broken chunk */ }
    }
    if (!body.trimStart().startsWith("data:")) {
      try { text = (JSON.parse(body) as { choices?: { message?: { content?: string } }[] }).choices?.[0]?.message?.content ?? ""; } catch { return null; }
    }
    const title = text.replace(/^["'“]|["'”.]$/g, "").replace(/\s+/g, " ").trim();
    if (!title) return null;
    if (/^keep$/i.test(title)) return current || null;
    return clip(title, TITLE_LENGTH);
  } catch { return null; } finally { clearTimeout(timer); }
}
