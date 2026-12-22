import { createHash, randomUUID } from "node:crypto";
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import type { CrewChat, CrewInboxItem, CrewInboxKind, RunEvent } from "../../shared.js";
import { plainText } from "../../renderer/crew/plain-text.js";
import { writeJson } from "../storage.js";

/** The most items the inbox keeps; the oldest go first. */
export const MAX_INBOX = 500;
/** Event keys remembered so a replayed run does not post its items again. */
const MAX_SEEN = 2000;
/** The longest answer kept while a run streams; only its first line is shown. */
const MAX_ANSWER = 4000;
const MAX_HEADLINE = 200;
const MAX_TEXT = 4000;

/** The parts of the app the inbox reads. Injected so it can be tested without Electron. */
export interface CrewInboxHost {
  /** The bot chat or channel a conversation belongs to, or null when it is not Crew's. */
  chatFor(conversationId: string): CrewChat | null;
  /** The bot that answered a run of a channel, or null when unknown. */
  speakerOf(conversationId: string, runId: string): string | null;
  changed(items: CrewInboxItem[]): void;
}

/** What a bot tool posts when it writes to the user. */
export interface CrewInboxPost { chat: CrewChat; conversationId: string; botId: string; headline: string; text?: string; kind?: "messaged" | "failed" }

const kinds: readonly CrewInboxKind[] = ["asked", "approval", "messaged", "failed", "finished"];

function isChat(value: unknown): value is CrewChat {
  const chat = value as CrewChat;
  return !!chat && typeof chat === "object" && (chat.kind === "bot" || chat.kind === "channel") && typeof chat.id === "string"
    && (chat.thread === undefined || typeof chat.thread === "string");
}
function isItem(value: unknown): value is CrewInboxItem {
  const item = value as CrewInboxItem;
  return !!item && typeof item === "object" && typeof item.id === "string" && kinds.includes(item.kind) && isChat(item.chat)
    && typeof item.conversationId === "string" && typeof item.botId === "string" && typeof item.headline === "string"
    && typeof item.text === "string" && Number.isFinite(item.at) && typeof item.read === "boolean" && typeof item.done === "boolean"
    && (item.options === undefined || (Array.isArray(item.options) && item.options.every((option) => typeof option === "string")));
}

/** The first line of text that says something, as plain words (no Markdown marks, a table row as its cells). */
export function firstLine(text: string): string {
  for (const raw of plainText(text).split("\n")) {
    const line = raw.trim();
    if (line) return line.length > MAX_HEADLINE ? `${line.slice(0, MAX_HEADLINE - 3)}...` : line;
  }
  return "";
}

/** A stable id for an event's item, so a replayed event names the same item. */
function stableId(key: string): string {
  const hex = createHash("sha256").update(key).digest("hex");
  return `${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20, 32)}`;
}

interface RunReading { answer: string; fresh: boolean; error: string | null; code?: string }

/**
 * What waits for the user across every bot: questions bots asked, turns that failed, answers that
 * finished, and messages bots wrote to the user. Tool approvals are live in the window and are not
 * kept here. Saved to `<root>/inbox.json` after each change.
 */
export class CrewInbox {
  private items: CrewInboxItem[] = [];
  private seen: string[] = [];
  private readonly seenSet = new Set<string>();
  /** The answer of each streaming run so far, by `conversation:run`. */
  private readonly runs = new Map<string, RunReading>();
  private writing: Promise<unknown> = Promise.resolve();
  constructor(private readonly root: string, private readonly host: CrewInboxHost) {}

  async load(): Promise<void> {
    try {
      const saved = JSON.parse(await readFile(join(this.root, "inbox.json"), "utf8")) as { items?: unknown; seen?: unknown };
      if (Array.isArray(saved.items)) this.items = saved.items.filter(isItem).sort((a, b) => a.at - b.at).slice(-MAX_INBOX);
      if (Array.isArray(saved.seen)) for (const key of saved.seen) if (typeof key === "string") this.remember(key);
    } catch { /* No saved inbox, or a damaged one: it starts empty. */ }
  }

  /** Newest first. */
  list(): CrewInboxItem[] { return structuredClone([...this.items].reverse()); }

  private remember(key: string): void {
    if (this.seenSet.has(key)) return;
    this.seen.push(key);
    this.seenSet.add(key);
    while (this.seen.length > MAX_SEEN) this.seenSet.delete(this.seen.shift()!);
  }

  private save(): Promise<void> {
    const items = this.list();
    this.host.changed(items);
    const snapshot = { items: [...this.items], seen: [...this.seen] };
    const write = this.writing.then(() => writeJson(join(this.root, "inbox.json"), snapshot));
    this.writing = write.catch(() => {});
    return write;
  }

  private add(item: CrewInboxItem): void {
    this.items.push(item);
    this.items.sort((a, b) => a.at - b.at);
    if (this.items.length > MAX_INBOX) this.items.splice(0, this.items.length - MAX_INBOX);
  }

  /** Reads a batch of a run's events; posts questions, failures and finished answers. */
  events(conversationId: string, runId: string, events: RunEvent[]): void {
    const chat = this.host.chatFor(conversationId);
    if (!chat) return;
    const key = `${conversationId}:${runId}`;
    const reading = this.runs.get(key) ?? { answer: "", fresh: true, error: null };
    this.runs.set(key, reading);
    let changed = false;
    const botId = () => chat.kind === "bot" ? chat.id : this.host.speakerOf(conversationId, runId) ?? "";
    for (const event of events) {
      switch (event.type) {
        case "text":
          if (reading.fresh) { reading.answer = ""; reading.fresh = false; }
          if (reading.answer.length < MAX_ANSWER) reading.answer = (reading.answer + event.delta).slice(0, MAX_ANSWER);
          break;
        case "tool_start": case "tool_end": case "turn":
          reading.fresh = true;
          break;
        case "error":
          reading.error = event.message;
          // The runner's code says what went wrong in no language; the window words it in its own.
          if (event.code) reading.code = event.code;
          break;
        case "question": {
          const seen = `${key}:question:${event.id}`;
          if (this.seenSet.has(seen)) break;
          this.remember(seen);
          this.add({
            id: stableId(seen), kind: "asked", chat, conversationId, botId: botId(), headline: firstLine(event.question) || "A question",
            text: event.question.slice(0, MAX_TEXT), options: event.options.slice(0, 9), at: event.ts, read: false, done: false,
            ...(reading.answer.trim() ? { context: reading.answer.trim().slice(0, MAX_TEXT) } : {}),
          });
          changed = true;
          break;
        }
        case "run_end": {
          this.runs.delete(key);
          const seen = `${key}:end`;
          if (this.seenSet.has(seen)) break;
          if (event.status === "error") {
            this.remember(seen);
            const problem = reading.error ?? "The turn ended with an error.";
            this.add({ id: stableId(seen), kind: "failed", chat, conversationId, botId: botId(), headline: firstLine(problem) || "The turn ended with an error.", text: problem.slice(0, MAX_TEXT), ...(reading.code ? { code: reading.code } : {}), at: event.ts, read: false, done: false });
            changed = true;
          } else if (event.status === "complete" && chat.kind === "bot" && firstLine(reading.answer)) {
            this.remember(seen);
            const older = this.items.find((item) => item.kind === "finished" && item.conversationId === conversationId);
            if (older && older.at > event.ts) break;
            this.items = this.items.filter((item) => !(item.kind === "finished" && item.conversationId === conversationId));
            this.add({ id: stableId(seen), kind: "finished", chat, conversationId, botId: chat.id, headline: firstLine(reading.answer), text: reading.answer.trim().slice(0, MAX_TEXT), at: event.ts, read: false, done: false });
            changed = true;
          }
          break;
        }
        default: break;
      }
    }
    if (changed) void this.save().catch(() => {});
  }

  /** A new run in a conversation answers its open questions there. */
  started(conversationId: string): void {
    let changed = false;
    for (const item of this.items) {
      if (item.conversationId === conversationId && item.kind === "asked" && !item.done) { item.done = true; item.read = true; changed = true; }
    }
    if (changed) void this.save().catch(() => {});
  }

  /** A message a bot wrote to the user, or (`failed`) a problem the app found with a bot's work. */
  post(item: CrewInboxPost): CrewInboxItem {
    const text = (item.text ?? item.headline).slice(0, MAX_TEXT);
    const posted: CrewInboxItem = {
      id: randomUUID(), kind: item.kind ?? "messaged", chat: item.chat, conversationId: item.conversationId, botId: item.botId,
      headline: firstLine(item.headline) || firstLine(text) || "A message", text, at: Date.now(), read: false, done: false,
    };
    this.add(posted);
    void this.save().catch(() => {});
    return structuredClone(posted);
  }

  read(id: string, read: boolean): void {
    const item = this.items.find((entry) => entry.id === id);
    if (!item || item.read === read) return;
    item.read = read;
    void this.save().catch(() => {});
  }

  readAll(): void {
    const unread = this.items.filter((item) => !item.read);
    if (!unread.length) return;
    for (const item of unread) item.read = true;
    void this.save().catch(() => {});
  }

  done(id: string): void {
    const item = this.items.find((entry) => entry.id === id);
    if (!item || item.done) return;
    item.done = true;
    item.read = true;
    void this.save().catch(() => {});
  }

  /** Drops the items of a deleted conversation or bot. */
  forget(which: { conversationId?: string; botId?: string }): void {
    const kept = this.items.filter((item) => !((which.conversationId && item.conversationId === which.conversationId)
      || (which.botId && (item.botId === which.botId || (item.chat.kind === "bot" && item.chat.id === which.botId)))));
    if (kept.length === this.items.length) return;
    this.items = kept;
    void this.save().catch(() => {});
  }

  /** Resolves when every change so far is on disk. */
  flush(): Promise<unknown> { return this.writing; }
}
