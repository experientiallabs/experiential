import type { Conversation, CrewChat, CrewSearchHit, CrewSearchResult, RunEvent, Turn } from "../../shared.js";
import { plainText } from "../../renderer/crew/plain-text.js";

/** Index bounds: past either, the oldest conversations' messages are dropped. */
export const SEARCH_MAX_MESSAGES = 50_000;
export const SEARCH_MAX_CHARS = 30 * 1024 * 1024;
export const SEARCH_MIN_QUERY = 2;
export const SEARCH_DEFAULT_LIMIT = 40;
export const SEARCH_MAX_LIMIT = 100;
const SNIPPET_BEFORE = 60;
const SNIPPET_AFTER = 90;
/** A tool's main argument is cut here; a pasted file in a command is not worth indexing whole. */
const MAX_TOOL_ARGUMENT = 500;
/** Conversations read from disk at once while building. */
const BUILD_BATCH = 8;

/** What the index reads. Injected so it can be tested without Electron or files. */
export interface CrewSearchSource {
  conversations(): Conversation[];
  history(conversationId: string): Promise<Turn[]>;
  chatFor(conversationId: string): CrewChat | null;
}
export interface CrewSearchLimits { maxMessages?: number; maxChars?: number }

interface Message {
  runId: string;
  kind: CrewSearchHit["kind"];
  /** Whitespace collapsed to single spaces. */
  text: string;
  /** `text` case- and accent-folded, for matching. */
  folded: string;
  at: number;
}
interface RunState {
  lastSeq: number;
  finished: boolean;
  messages: Message[];
  /** The bot's answer still being written (until a tool call, a user message or the model's turn ends). */
  open: { message: Message; raw: string } | null;
}
interface Indexed { runs: Map<string, RunState>; messages: number; chars: number }

const MARKS = /\p{M}/gu;
const ASCII = /^[\x00-\x7f]*$/;
const foldChar = (char: string) => char.normalize("NFD").replace(MARKS, "").toLowerCase();

/** `text` case- and accent-folded. */
export function fold(text: string): string {
  return ASCII.test(text) ? text.toLowerCase() : foldWithMap(text).folded;
}
/** The folded text, and for each folded position the index in `text` of the character it came from. */
export function foldWithMap(text: string): { folded: string; from: number[] } {
  let folded = "";
  const from: number[] = [];
  for (let index = 0; index < text.length;) {
    const point = text.codePointAt(index)!;
    const char = String.fromCodePoint(point);
    const out = point < 0x80 ? char.toLowerCase() : foldChar(char);
    folded += out;
    for (let count = 0; count < out.length; count += 1) from.push(index);
    index += char.length;
  }
  return { folded, from };
}

const tidy = (text: string) => text.replace(/\s+/g, " ").trim();
const SKILL_PREFIX = /^\/skill:\S+(\s+|$)/;
const ARGUMENT_KEYS = ["path", "file_path", "filePath", "command", "pattern", "query", "url", "agent", "task", "prompt"];

/**
 * A tool call as one line: its main argument (a path, a command, a card's title). The tool's id is
 * never indexed: a result shows it with the tool mark, and an id is not words a person searches for.
 */
export function toolLine(name: string, args: Record<string, unknown> | undefined): string {
  const values = args && typeof args === "object" ? args : {};
  let argument = ARGUMENT_KEYS.map((key) => values[key]).find((value): value is string => typeof value === "string" && value.trim() !== "");
  argument ??= Object.values(values).find((value): value is string => typeof value === "string" && value.trim() !== "");
  void name;
  return tidy((argument ?? "").slice(0, MAX_TOOL_ARGUMENT));
}

function message(runId: string, kind: Message["kind"], raw: string, at: number): Message | null {
  // A reply is indexed (and its snippet shown) as plain words, never its Markdown marks or table pipes.
  const text = tidy(kind === "bot" ? plainText(raw) : raw);
  return text ? { runId, kind, text, folded: fold(text), at } : null;
}

/** Folds a run's events after `state.lastSeq` into its messages. */
function readEvents(runId: string, state: RunState, events: readonly RunEvent[]): void {
  const close = () => {
    if (!state.open) return;
    const done = message(runId, "bot", state.open.raw, state.open.message.at);
    const at = state.messages.indexOf(state.open.message);
    if (done && at >= 0) state.messages[at] = done; else if (done) state.messages.push(done); else if (at >= 0) state.messages.splice(at, 1);
    state.open = null;
  };
  const add = (entry: Message | null) => { if (entry) state.messages.push(entry); };
  for (const event of events) {
    if (typeof event?.seq !== "number" || event.seq <= state.lastSeq) continue;
    state.lastSeq = event.seq;
    switch (event.type) {
      case "run_start": close(); add(message(runId, "user", event.prompt.replace(SKILL_PREFIX, ""), event.ts)); break;
      case "user_message": close(); add(message(runId, "user", event.text, event.ts)); break;
      case "text":
        if (state.open) state.open.raw += event.delta;
        else {
          const placeholder: Message = { runId, kind: "bot", text: "", folded: "", at: event.ts };
          state.open = { message: placeholder, raw: event.delta };
          state.messages.push(placeholder);
        }
        break;
      case "tool_start": close(); add(message(runId, "tool", toolLine(event.name, event.args), event.ts)); break;
      case "question": close(); add(message(runId, "bot", event.question, event.ts)); break;
      case "turn": close(); break;
      case "run_end": close(); state.finished = true; break;
      default: break;
    }
  }
  // An answer still being written is searchable as far as it goes; the next refresh extends it.
  if (state.open) {
    const current = message(runId, "bot", state.open.raw, state.open.message.at) ?? { ...state.open.message };
    const at = state.messages.indexOf(state.open.message);
    if (at >= 0) state.messages[at] = current;
    state.open.message = current;
  }
}

function measure(indexed: Indexed): void {
  let messages = 0, chars = 0;
  for (const run of indexed.runs.values()) for (const entry of run.messages) { if (!entry.text) continue; messages += 1; chars += entry.text.length; }
  indexed.messages = messages;
  indexed.chars = chars;
}

/** The snippet around the first match of any word, with the match's span inside it. */
export function snippetOf(text: string, words: readonly string[]): { snippet: string; match: [number, number] } {
  const { folded, from } = foldWithMap(text);
  let first = -1, length = 0;
  for (const word of words) {
    const at = folded.indexOf(word);
    if (at >= 0 && (first < 0 || at < first)) { first = at; length = word.length; }
  }
  if (first < 0) return { snippet: text.slice(0, SNIPPET_BEFORE + SNIPPET_AFTER), match: [0, 0] };
  const start = from[first]!;
  const lastFrom = from[first + length - 1]!;
  const end = lastFrom + String.fromCodePoint(text.codePointAt(lastFrom)!).length;
  let left = Math.max(0, start - SNIPPET_BEFORE), right = Math.min(text.length, end + SNIPPET_AFTER);
  // Never cut a surrogate pair in half.
  if (left > 0 && /[\udc00-\udfff]/.test(text[left]!)) left -= 1;
  if (right < text.length && /[\ud800-\udbff]/.test(text[right - 1]!)) right += 1;
  const lead = left > 0 ? "…" : "";
  const snippet = lead + text.slice(left, right) + (right < text.length ? "…" : "");
  return { snippet, match: [start - left + lead.length, end - left + lead.length] };
}

/**
 * Full-text search over Crew's saved conversations, in memory. `build` reads every conversation
 * once, newest first; `refresh` folds in only what a conversation's unfinished runs added since.
 * Past the bounds the oldest conversations' messages are dropped.
 */
export class CrewSearch {
  private readonly index = new Map<string, Indexed>();
  /** One read of a conversation at a time; `forget` bumps the epoch so a read in flight is dropped. */
  private readonly chains = new Map<string, Promise<void>>();
  private readonly epochs = new Map<string, number>();
  private readonly maxMessages: number;
  private readonly maxChars: number;
  private messages = 0;
  private chars = 0;
  /** The bounds made the index drop messages. */
  private dropped = false;
  constructor(private readonly source: CrewSearchSource, limits: CrewSearchLimits = {}) {
    this.maxMessages = limits.maxMessages ?? SEARCH_MAX_MESSAGES;
    this.maxChars = limits.maxChars ?? SEARCH_MAX_CHARS;
  }

  /** How much the index holds now. */
  size(): { conversations: number; messages: number; chars: number } {
    return { conversations: this.index.size, messages: this.messages, chars: this.chars };
  }

  private over(): boolean { return this.messages > this.maxMessages || this.chars > this.maxChars; }

  private exclusive(conversationId: string, action: () => Promise<void>): Promise<void> {
    const next = (this.chains.get(conversationId) ?? Promise.resolve()).then(action);
    const settled = next.catch(() => {});
    this.chains.set(conversationId, settled);
    void settled.then(() => { if (this.chains.get(conversationId) === settled) this.chains.delete(conversationId); });
    return next;
  }

  /** Reads a conversation's runs that are not finished (all of them the first time). */
  private read(conversationId: string, keep: boolean): Promise<void> {
    const epoch = this.epochs.get(conversationId) ?? 0;
    return this.exclusive(conversationId, async () => {
      if ((this.epochs.get(conversationId) ?? 0) !== epoch) return;
      const turns = await this.source.history(conversationId);
      if ((this.epochs.get(conversationId) ?? 0) !== epoch) return;
      const before = this.index.get(conversationId);
      const indexed: Indexed = before ?? { runs: new Map(), messages: 0, chars: 0 };
      const seen = new Set<string>();
      for (const turn of turns) {
        seen.add(turn.id);
        let state = indexed.runs.get(turn.id);
        if (state?.finished) continue;
        if (turn.loadError || !Array.isArray(turn.events)) continue;
        state ??= { lastSeq: 0, finished: false, messages: [], open: null };
        indexed.runs.set(turn.id, state);
        readEvents(turn.id, state, turn.events);
      }
      for (const runId of [...indexed.runs.keys()]) if (!seen.has(runId)) indexed.runs.delete(runId);
      this.messages -= indexed.messages;
      this.chars -= indexed.chars;
      measure(indexed);
      this.messages += indexed.messages;
      this.chars += indexed.chars;
      this.index.set(conversationId, indexed);
      this.enforce(keep ? conversationId : null);
    });
  }

  /** Drops the oldest conversations (never `keep`, by default the newest), then `keep`'s oldest messages, until within bounds. */
  private enforce(keep: string | null): void {
    if (!this.over()) return;
    this.dropped = true;
    const updated = new Map(this.source.conversations().map((entry) => [entry.id, entry.updatedAt]));
    const ordered = [...this.index.keys()].sort((a, b) => (updated.get(a) ?? 0) - (updated.get(b) ?? 0));
    // Without a conversation to keep, the newest one stays (trimmed if it alone is too big).
    keep ??= ordered.at(-1) ?? null;
    for (const id of ordered.filter((entry) => entry !== keep)) {
      if (!this.over()) return;
      this.drop(id);
    }
    const indexed = keep === null ? undefined : this.index.get(keep);
    if (!indexed) return;
    // Runs stay with their read position, so trimmed messages are never read again.
    for (const run of indexed.runs.values()) {
      while (this.over() && run.messages.length) {
        const [gone] = run.messages.splice(0, 1);
        if (run.open?.message === gone) run.open = null;
        if (!gone!.text) continue;
        indexed.messages -= 1; indexed.chars -= gone!.text.length;
        this.messages -= 1; this.chars -= gone!.text.length;
      }
      if (!this.over()) return;
    }
  }

  private drop(conversationId: string): void {
    const indexed = this.index.get(conversationId);
    if (!indexed) return;
    this.index.delete(conversationId);
    this.messages -= indexed.messages;
    this.chars -= indexed.chars;
  }

  /** Indexes every saved conversation, newest first, until the bounds are reached. */
  async build(): Promise<void> {
    const conversations = [...this.source.conversations()].sort((a, b) => b.updatedAt - a.updatedAt);
    for (let start = 0; start < conversations.length; start += BUILD_BATCH) {
      // A damaged conversation is left out; the others are still indexed.
      await Promise.all(conversations.slice(start, start + BUILD_BATCH).map((entry) => this.read(entry.id, false).catch(() => {})));
      // Everything left is older than what the bounds already had to drop.
      if (this.dropped) return;
    }
  }

  /** Folds in what changed in one conversation since it was last read. Never throws. */
  async refresh(conversationId: string): Promise<void> {
    await this.read(conversationId, true).catch(() => {});
  }

  forget(conversationId: string): void {
    this.epochs.set(conversationId, (this.epochs.get(conversationId) ?? 0) + 1);
    this.drop(conversationId);
  }

  /**
   * Messages holding every word of `query` (case and accents ignored), newest first, at most
   * `limit` (1 to 100, default 40); `more` when more matched. Queries under 2 characters find nothing.
   */
  search(query: string, options: { limit?: number; conversationId?: string } = {}): CrewSearchResult {
    const trimmed = typeof query === "string" ? query.trim() : "";
    if (trimmed.length < SEARCH_MIN_QUERY) return { hits: [], more: false };
    const limit = Math.min(SEARCH_MAX_LIMIT, Math.max(1, Math.floor(Number.isFinite(options.limit) ? options.limit! : SEARCH_DEFAULT_LIMIT)));
    const words = [...new Set(fold(trimmed).split(/\s+/).filter(Boolean))];
    const found: { conversationId: string; entry: Message; order: number }[] = [];
    let order = 0;
    const scan = (conversationId: string, indexed: Indexed) => {
      for (const run of indexed.runs.values()) for (const entry of run.messages) {
        order += 1;
        if (entry.text && words.every((word) => entry.folded.includes(word))) found.push({ conversationId, entry, order });
      }
    };
    if (options.conversationId !== undefined) {
      const indexed = this.index.get(options.conversationId);
      if (indexed) scan(options.conversationId, indexed);
    } else for (const [id, indexed] of this.index) scan(id, indexed);
    // Newest first; within one moment, later in the conversation first.
    found.sort((a, b) => b.entry.at - a.entry.at || b.order - a.order);
    const titles = new Map(this.source.conversations().map((entry) => [entry.id, entry.title]));
    const hits = found.slice(0, limit).map(({ conversationId, entry }): CrewSearchHit => ({
      conversationId, runId: entry.runId, kind: entry.kind, ...snippetOf(entry.text, words), at: entry.at,
      chat: this.source.chatFor(conversationId), title: titles.get(conversationId) ?? "",
    }));
    return { hits, more: found.length > limit };
  }
}
