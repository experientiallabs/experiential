import { randomUUID } from "node:crypto";
import type { CrewBot, CrewChat, CrewSnooze, CrewThreadFolder } from "../../shared.js";
import type { CrewRosterStore } from "../crew.js";
import { checkedFolderEntry, isMeta, MAX_FOLDERS } from "../crew-roster.js";

export interface FolderHost {
  roster: CrewRosterStore;
  title(conversationId: string): string;
  /** First user message and answer of a conversation, for naming it. */
  excerpt(conversationId: string): Promise<string>;
  /** A short completion through the gateway on a model. */
  complete(model: string, prompt: string): Promise<string>;
  rename(conversationId: string, title: string): Promise<void>;
  confirm(message: string, detail: string, action: string): Promise<boolean>;
  isWorking(conversationId: string): boolean;
}

/** The thread a chat names, checked to be one of its bot's threads (not the main conversation). */
function threadOf(roster: CrewRosterStore, chat: CrewChat): { bot: CrewBot; id: string } {
  if (chat?.kind !== "bot" || typeof chat.thread !== "string") throw new Error("Choose a thread.");
  const bot = roster.bot(chat.id);
  if (!bot.threads.includes(chat.thread)) throw new Error("This thread no longer exists.");
  return { bot, id: chat.thread };
}
const checkedChats = (chats: unknown): CrewChat[] => {
  if (!Array.isArray(chats) || chats.length > 500) throw new Error("Choose the threads.");
  return chats as CrewChat[];
};

/** Thread folders, per-thread meta (folder, snooze) and actions on many threads at once. */
export class CrewFolders {
  constructor(private readonly host: FolderHost) {}

  saveFolder(botId: string, value: unknown): Promise<CrewThreadFolder> {
    const entry = checkedFolderEntry(value);
    const id = (value as { id?: unknown })?.id;
    let saved!: CrewThreadFolder;
    return this.host.roster.updateBot(botId, (bot) => {
      if (id === undefined) {
        if (bot.folders.length >= MAX_FOLDERS) throw new Error(`A bot has at most ${MAX_FOLDERS} folders.`);
        saved = { id: randomUUID(), ...entry };
        bot.folders = [...bot.folders, saved];
      } else {
        if (typeof id !== "string" || !bot.folders.some((folder) => folder.id === id)) throw new Error("This folder no longer exists.");
        saved = { id, ...entry };
        bot.folders = bot.folders.map((folder) => folder.id === id ? saved : folder);
      }
    }).then(() => saved);
  }
  /** Deletes a folder and keeps its threads (they leave the folder). */
  async removeFolder(botId: string, folderId: unknown): Promise<void> {
    await this.host.roster.updateBot(botId, (bot) => {
      bot.folders = bot.folders.filter((folder) => folder.id !== folderId);
      for (const meta of Object.values(bot.threadMeta)) if (meta.folder === folderId) delete meta.folder;
    });
  }
  /** Moves a folder `by` places (Move up/down is one; a drag moves it to where it was dropped), clamped to the list. */
  async moveFolder(botId: string, folderId: unknown, by: unknown): Promise<void> {
    if (typeof by !== "number" || !Number.isInteger(by) || by === 0 || Math.abs(by) > 1000) throw new Error("Invalid move.");
    await this.host.roster.updateBot(botId, (bot) => {
      const at = bot.folders.findIndex((folder) => folder.id === folderId);
      if (at < 0) return;
      const to = Math.max(0, Math.min(bot.folders.length - 1, at + by));
      if (to === at) return;
      const folders = [...bot.folders];
      const [moved] = folders.splice(at, 1);
      folders.splice(to, 0, moved!);
      bot.folders = folders;
    });
  }
  async setThreadMeta(chat: CrewChat, value: unknown): Promise<void> {
    const { bot, id } = threadOf(this.host.roster, chat);
    const change = (value ?? {}) as { folder?: unknown; snooze?: unknown; pinned?: unknown; done?: unknown };
    await this.host.roster.updateBot(bot.id, (record) => {
      const meta = { ...record.threadMeta[id] };
      if (change.folder !== undefined) {
        if (change.folder === null) delete meta.folder;
        else if (typeof change.folder === "string" && record.folders.some((folder) => folder.id === change.folder)) meta.folder = change.folder;
        else throw new Error("This folder no longer exists.");
      }
      if (change.pinned !== undefined) {
        if (typeof change.pinned !== "boolean") throw new Error("Invalid thread setting.");
        if (change.pinned) meta.pinned = true; else delete meta.pinned;
      }
      if (change.snooze !== undefined) {
        if (change.snooze === null) delete meta.snooze;
        else meta.snooze = change.snooze as CrewSnooze;
      }
      for (const flag of ["pinned", "done"] as const) {
        if (change[flag] === undefined) continue;
        if (typeof change[flag] !== "boolean") throw new Error("Invalid thread setting.");
        if (change[flag]) meta[flag] = true; else delete meta[flag];
      }
      if (!isMeta(meta)) throw new Error("Invalid thread setting.");
      const next = { ...record.threadMeta };
      if (Object.keys(meta).length) next[id] = meta; else delete next[id];
      record.threadMeta = next;
    });
  }
  /** New activity in a thread ends a snooze "until new activity" and brings a done thread back to the open list. */
  async activity(conversationId: string): Promise<void> {
    const chat = this.host.roster.chatFor(conversationId);
    if (!chat?.thread) return;
    const bot = this.host.roster.bot(chat.id);
    const meta = bot.threadMeta[conversationId];
    const snooze = meta?.snooze;
    if ((snooze && "untilActivity" in snooze) || meta?.done) await this.setThreadMeta(chat, { ...snooze && "untilActivity" in snooze ? { snooze: null } : {}, ...meta?.done ? { done: false } : {} });
  }

  async archiveThreads(chats: unknown): Promise<number> {
    let count = 0;
    for (const chat of checkedChats(chats)) {
      const { id } = threadOf(this.host.roster, chat);
      if (this.host.isWorking(id)) continue;
      await this.host.roster.archiveThread(chat, true);
      count += 1;
    }
    return count;
  }
  async deleteThreads(chats: unknown): Promise<number> {
    const list = checkedChats(chats).filter((chat) => !this.host.isWorking(threadOf(this.host.roster, chat).id));
    if (!list.length) return 0;
    if (!await this.host.confirm(`Delete ${list.length} ${list.length === 1 ? "thread" : "threads"}?`, "This permanently deletes these conversations and the files in their folders.", "Delete")) return 0;
    let count = 0;
    for (const chat of list) if (await this.host.roster.deleteThread(chat, true)) count += 1;
    return count;
  }
  /** Titles threads by their first message and answer, through the gateway on each bot's model. */
  async nameThreads(chats: unknown): Promise<number> {
    let count = 0;
    for (const chat of checkedChats(chats)) {
      const { bot, id } = threadOf(this.host.roster, chat);
      const excerpt = await this.host.excerpt(id);
      if (!excerpt.trim()) continue;
      const answer = await this.host.complete(bot.model, `Give this conversation a short title of 2 to 6 words. Reply with the title only, no quotes.\n\n${excerpt.slice(0, 4000)}`);
      const title = answer.trim().split("\n")[0]!.replace(/^["'“”]+|["'“”.]+$/g, "").slice(0, 80).trim();
      if (!title || title === this.host.title(id)) continue;
      await this.host.rename(id, title);
      count += 1;
    }
    return count;
  }
}

