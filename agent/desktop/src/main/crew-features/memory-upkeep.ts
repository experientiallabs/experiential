import { readFile } from "node:fs/promises";
import { join } from "node:path";
import type { CrewBot } from "../../shared.js";
import { gatewayChat, helperModel, parseJsonAnswer, type ChatMessage } from "./gateway-chat.js";
import { localDay, redactSecrets, writeTextAtomic } from "./knowledge-io.js";
import { MEMORY_MAX_CHARS, entriesOf, joinLines, linesOf, parseEntry } from "./memory-entries.js";
import { ARCHIVE_FILE, MEMORY_FILE, addEntry, capacityOf, tidyFile, tidyText, type TidySummary } from "./memory-ops.js";
import { propose } from "./memory-proposals.js";
import { removedFacts, wasRemoved } from "./memory-forget.js";
import { conversationsOf, recentTurns, type SessionTurn } from "./memory-sessions.js";
import { topicSlug, type MemoryOwner, type MemoryStore } from "./memory-store.js";
import type { CrewFeatureContext } from "./types.js";

/**
 * Memory upkeep: after a bot goes quiet, one helper-model call notices lasting facts in its recent
 * turns; once a day a tidy-up archives expired notes, merges duplicates, crosses out notes a newer
 * one contradicts, looks across its recent chats, and files detail into topics. Bounded per bot
 * (a minimum gap and a daily cap), never while signed out or while the bot works.
 */

export interface MemoryExtension { enabled?: boolean; upkeep?: boolean; aboutMe?: boolean }
export interface UpkeepSettings { model: string | null; learnFromGroups: boolean }
export interface UpkeepState {
  tidy?: TidySummary;
  noticed?: { at: string; count: number };
  calls?: { day: string; count: number };
  lastCall?: number;
  lastError?: string | null;
  /** The model the last call used, and the one it wanted when that was unavailable. */
  used?: string;
  wanted?: string;
  nightlyDay?: string;
  dreamAt?: string;
}
interface Pending { botId: string; conversationId: string; runId: string; at: number }

const QUIET_MS = 2 * 60_000;
const MIN_GAP_MS = 5 * 60_000;
const DAILY_CAP = 30;
const TURNS_PER_CALL = 6;
const CAPTURE_CHARS = 24_000;
const PENDING_MAX = 50;
const ORGANIZE_SHARE = 0.7;
const ORGANIZE_MAX = 20;
const DREAM_DAYS = 7;
const DREAM_PER_CHAT = 4_000;
const DREAM_TOTAL = 40_000;
const NIGHT_HOUR = 3;
const START_DELAY_MS = 60_000;
const TICK_MS = 10 * 60_000;
/** Notes upkeep never moves out of MEMORY.md: rules and health. */
const KEEP = /\b(always|never|must|don't|do not|allerg\w*|diet\w*|vegetarian|vegan|halal|kosher|health|medication|pregnan\w*)\b/i;

export const extensionOf = (bot: CrewBot): MemoryExtension => (bot.extensions.memory as MemoryExtension | undefined) ?? {};
export const upkeepOn = (bot: CrewBot): boolean => extensionOf(bot).enabled !== false && extensionOf(bot).upkeep !== false;

const normal = (text: string) => text.toLowerCase().replace(/[“”"'‘’`]/g, "").replace(/\s+/g, " ").trim();

/**
 * A noticed fact must quote the user word for word, carry no number, path or address the quote
 * lacks, and hold nothing shaped like a secret. Returns why it fails, or null.
 */
export function factProblem(fact: { text?: unknown; quote?: unknown }, userText: string): string | null {
  if (typeof fact.text !== "string" || !fact.text.trim() || fact.text.length > 300) return "no text";
  if (typeof fact.quote !== "string" || fact.quote.trim().length < 4) return "no quote";
  if (!normal(userText).includes(normal(fact.quote))) return "quote not found";
  if (redactSecrets(fact.text) !== fact.text || redactSecrets(fact.quote) !== fact.quote) return "secret";
  const quote = normal(fact.quote);
  for (const token of fact.text.match(/https?:\/\/\S+|[\w.-]*\/[\w./-]+|\d[\d.,:]*/g) ?? []) if (!quote.includes(normal(token).replace(/[.,]$/, ""))) return `"${token}" is not in the quote`;
  return null;
}

/** A gateway failure as one plain sentence for the panel. */
export function describeFailure(error: unknown): string {
  const message = (error as Error)?.message ?? String(error);
  if (/TimeoutError|timed? ?out|aborted/i.test(`${(error as Error)?.name} ${message}`)) return "The upkeep model took too long to answer.";
  if (/\((401|403)\)/.test(message)) return "The gateway refused the key. Sign in again.";
  if (/\(402\)/.test(message)) return "Out of credits. Upkeep resumes when you add credits.";
  if (/\(429\)/.test(message)) return "The upkeep model is rate limited right now.";
  if (/\((404|400)\)/.test(message)) return "The upkeep model is unavailable.";
  return message.slice(0, 200);
}

export class MemoryUpkeep {
  private readonly timers = new Map<string, NodeJS.Timeout>();
  private ticker: NodeJS.Timeout | null = null;
  private readonly working = new Set<string>();

  constructor(private readonly ctx: CrewFeatureContext, private readonly store: MemoryStore, private readonly busy: (botId: string) => boolean) {}

  async settings(): Promise<UpkeepSettings> {
    return { model: null, learnFromGroups: false, ...await this.ctx.readJson<Partial<UpkeepSettings>>("settings.json", {}) };
  }
  async saveSettings(change: Partial<UpkeepSettings>): Promise<UpkeepSettings> {
    const next = { ...await this.settings(), ...change };
    await this.ctx.writeJson("settings.json", next);
    return next;
  }

  private statePath(botId: string) { return join(this.store.dir({ kind: "bot", id: botId }), "upkeep.json"); }
  async state(botId: string): Promise<UpkeepState> {
    try { return JSON.parse(await readFile(this.statePath(botId), "utf8")) as UpkeepState; } catch { return {}; }
  }
  private async setState(botId: string, change: Partial<UpkeepState>): Promise<UpkeepState> {
    const next = { ...await this.state(botId), ...change };
    await writeTextAtomic(this.statePath(botId), JSON.stringify(next));
    return next;
  }

  private bot(botId: string): CrewBot | undefined { return this.ctx.roster().bots.find((bot) => bot.id === botId); }
  private changed(owner: MemoryOwner) { this.ctx.emit("changed", { owner: owner.kind === "person" ? "person" : `${owner.kind}:${owner.id}` }); }

  // The capture queue: finished turns waiting to be read. It is a file, so it survives a restart.
  private async pending(): Promise<Pending[]> { return this.ctx.readJson<Pending[]>("capture-pending.json", []); }
  private async setPending(rows: Pending[]): Promise<void> { await this.ctx.writeJson("capture-pending.json", rows.slice(-PENDING_MAX)); }

  /** A finished turn joins the queue; the bot's upkeep runs once it has been quiet a while. */
  async turnEnded(bot: CrewBot, conversationId: string, runId: string, inChannel: boolean): Promise<void> {
    if (!upkeepOn(bot) || (inChannel && !(await this.settings()).learnFromGroups)) return;
    const rows = await this.pending();
    if (!rows.some((row) => row.runId === runId)) rows.push({ botId: bot.id, conversationId, runId, at: Date.now() });
    await this.setPending(rows);
    this.schedule(bot.id, rows.filter((row) => row.botId === bot.id).length >= TURNS_PER_CALL ? 0 : QUIET_MS);
  }

  private schedule(botId: string, delay: number): void {
    clearTimeout(this.timers.get(botId));
    const timer = setTimeout(() => {
      this.timers.delete(botId);
      void this.capture(botId, false).catch(() => {});
    }, delay);
    timer.unref?.();
    this.timers.set(botId, timer);
  }

  start(): void {
    const first = setTimeout(() => void this.tick().catch(() => {}), START_DELAY_MS);
    first.unref?.();
    this.ticker = setInterval(() => void this.tick().catch(() => {}), TICK_MS);
    this.ticker.unref?.();
  }
  stop(): void {
    if (this.ticker) clearInterval(this.ticker);
    for (const timer of this.timers.values()) clearTimeout(timer);
    this.timers.clear();
  }

  /** Catches up on queued turns and runs each bot's nightly tidy-up once a day, after 3 am. */
  async tick(now = new Date()): Promise<void> {
    for (const row of await this.pending()) if (!this.timers.has(row.botId)) this.schedule(row.botId, 0);
    for (const bot of this.ctx.roster().bots) {
      if (!upkeepOn(bot) || this.busy(bot.id)) continue;
      const state = await this.state(bot.id);
      // A bot met for the first time starts its nightly schedule tomorrow.
      if (!state.nightlyDay) { await this.setState(bot.id, { nightlyDay: localDay(now) }); continue; }
      if (state.nightlyDay !== localDay(now) && now.getHours() >= NIGHT_HOUR) await this.nightly(bot.id, "Nightly tidy-up").catch(() => {});
    }
  }

  /** One helper-model call, within the per-bot gap and daily cap. Null when it may not run. */
  private async ask(bot: CrewBot, messages: ChatMessage[], force: boolean): Promise<Record<string, unknown> | null> {
    const gateway = await this.ctx.app.gateway();
    if (!gateway) return null;
    const state = await this.state(bot.id);
    const day = localDay();
    const calls = state.calls?.day === day ? state.calls.count : 0;
    if (calls >= DAILY_CAP) return null;
    if (!force && state.lastCall && Date.now() - state.lastCall < MIN_GAP_MS) { this.schedule(bot.id, MIN_GAP_MS - (Date.now() - state.lastCall)); return null; }
    const settings = await this.settings();
    await this.setState(bot.id, { calls: { day, count: calls + 1 }, lastCall: Date.now() });
    try {
      const model = await helperModel(gateway, settings.model ?? undefined, bot.model);
      const answer = await gatewayChat(gateway, { model, messages, json: true, maxTokens: 1_500 });
      await this.setState(bot.id, { lastError: null, used: model, ...(settings.model && settings.model !== model ? { wanted: settings.model } : { wanted: undefined }) });
      const parsed = parseJsonAnswer(answer);
      return parsed && typeof parsed === "object" ? parsed as Record<string, unknown> : null;
    } catch (error) {
      await this.setState(bot.id, { lastError: describeFailure(error) });
      return null;
    }
  }

  /** Reads the bot's queued turns and files the facts worth keeping. */
  async capture(botId: string, force: boolean): Promise<number> {
    const bot = this.bot(botId);
    const rows = await this.pending();
    const mine = rows.filter((row) => row.botId === botId);
    if (!bot || !upkeepOn(bot) || !mine.length || this.working.has(botId)) return 0;
    if (this.busy(botId)) { this.schedule(botId, QUIET_MS); return 0; }
    this.working.add(botId);
    try {
      const turns: SessionTurn[] = [];
      for (const conversationId of new Set(mine.map((row) => row.conversationId))) {
        const ids = new Set(mine.filter((row) => row.conversationId === conversationId).map((row) => row.runId));
        turns.push(...(await recentTurns(this.ctx, bot, [conversationId])).filter((turn) => ids.has(turn.id)));
      }
      const batch = turns.sort((a, b) => a.at - b.at).slice(-TURNS_PER_CALL);
      let transcript = batch.map((turn) => `[${turn.chat}] User: ${turn.prompt}\n${turn.speaker}: ${turn.reply.slice(0, 2_000)}`).join("\n\n");
      if (transcript.length > CAPTURE_CHARS) transcript = transcript.slice(-CAPTURE_CHARS);
      if (!batch.length) { await this.setPending(rows.filter((row) => row.botId !== botId)); return 0; }
      const answer = await this.ask(bot, this.captureMessages(bot, transcript, (await this.store.read({ kind: "bot", id: botId }, MEMORY_FILE)).text, (await this.store.list({ kind: "bot", id: botId }, "topics")).map((topic) => topic.name)), force);
      if (!answer) return 0;
      await this.setPending((await this.pending()).filter((row) => !mine.some((done) => done.runId === row.runId)));
      const count = await this.file(bot, answer.facts, batch.map((turn) => turn.prompt).join("\n"), 0);
      await this.setState(botId, { noticed: { at: new Date().toISOString(), count } });
      if (capacityOf((await this.store.read({ kind: "bot", id: botId }, MEMORY_FILE)).text).chars > MEMORY_MAX_CHARS * ORGANIZE_SHARE) await this.organize(bot, force);
      this.changed({ kind: "bot", id: botId });
      return count;
    } finally { this.working.delete(botId); }
  }

  private captureMessages(bot: CrewBot, transcript: string, memory: string, topics: string[]): ChatMessage[] {
    return [{
      role: "system",
      content: [
        `You keep the long-term memory of ${bot.name}, one of the user's bots. Read the recent conversation and list lasting facts worth remembering: the user's preferences, people, projects, decisions, ongoing work.`,
        "Only facts the USER stated. Copy the exact supporting words from a User line into quote. Skip what MEMORY.md already says, small talk, one-off requests, and anything like a password, key or token.",
        "core: true for a short fact every future conversation needs; false for detail, which goes into a topic file (name it in topic). about_person: true for a lasting fact about the user themself. until: YYYY-MM-DD for a temporary fact, else empty.",
        'Answer with JSON only: {"facts":[{"text":"...","quote":"...","core":true,"topic":"","about_person":false,"until":""}]} with at most 5 facts, or {"facts":[]}.',
      ].join("\n"),
    }, { role: "user", content: `MEMORY.md:\n${memory || "(empty)"}\n\nTopic files: ${topics.join(", ") || "none"}\n\nRecent conversation:\n${transcript}` }];
  }

  /** Checks and files facts: core ones into MEMORY.md, detail into topics, facts about the user as proposals. */
  private async file(bot: CrewBot, facts: unknown, userText: string, minConfidence: number): Promise<number> {
    if (!Array.isArray(facts)) return 0;
    const owner: MemoryOwner = { kind: "bot", id: bot.id };
    const by = { who: bot.name, source: "noticed" as const };
    let count = 0;
    // A fact the person removed stays removed: upkeep never notices it again.
    const removed = await removedFacts(this.ctx);
    for (const fact of facts.slice(0, 8) as Record<string, unknown>[]) {
      if (!fact || typeof fact !== "object" || factProblem(fact, userText) || wasRemoved(removed, String(fact.text))) continue;
      if (minConfidence && !(typeof fact.confidence === "number" && fact.confidence >= minConfidence)) continue;
      const text = String(fact.text).trim();
      const until = typeof fact.until === "string" && /^\d{4}-\d{2}-\d{2}$/.test(fact.until) && fact.until >= localDay() ? fact.until : undefined;
      if (fact.about_person === true && extensionOf(bot).aboutMe !== false) {
        await propose(this.ctx, { target: "about", action: "save", text, quote: String(fact.quote), from: bot.name, botId: bot.id });
        this.ctx.emit("proposals");
        count += 1;
        continue;
      }
      const slug = typeof fact.topic === "string" ? topicSlug(fact.topic) : null;
      if (fact.core === false && slug) {
        await this.appendTopic(owner, slug, [`- ${localDay()} · ${text}`], by);
      } else {
        const result = await addEntry(this.store, owner, MEMORY_FILE, { text: `${text} (noticed)`, ...(until ? { until } : {}) }, by);
        if (!result.row) continue;
      }
      count += 1;
    }
    return count;
  }

  private async appendTopic(owner: MemoryOwner, slug: string, lines: string[], by: { who: string; source: "noticed" | "organized" }): Promise<void> {
    await this.store.update(owner, `topics/${slug}.md`, by, (current) => `${current ?? `# ${slug}\n`}${current && !current.endsWith("\n") ? "\n" : ""}${lines.join("\n")}\n`);
  }

  /** Moves detail out of MEMORY.md into topic files (at most 20 lines a pass). Rules and health stay. */
  async organize(bot: CrewBot, force: boolean): Promise<number> {
    const owner: MemoryOwner = { kind: "bot", id: bot.id };
    const lines = linesOf((await this.store.read(owner, MEMORY_FILE)).text);
    const movable = lines.map((line, index) => ({ line, index })).filter(({ line }) => parseEntry(line) && !KEEP.test(line) && !parseEntry(line)!.pinned);
    if (movable.length < 3) return 0;
    const answer = await this.ask(bot, [{
      role: "system",
      content: 'You organize a bot\'s MEMORY.md. Pick detail lines that belong in a topic file instead (project specifics, client details, logs of past work go to "work-log"). Keep core facts about the user and every rule. Answer with JSON only: {"moves":[{"n":1,"topic":"clients"}]}, at most 20, or {"moves":[]}.',
    }, { role: "user", content: movable.map(({ line }, n) => `${n + 1}. ${parseEntry(line)!.text}`).join("\n") }], force);
    const moves = Array.isArray(answer?.moves) ? (answer!.moves as { n?: unknown; topic?: unknown }[]).slice(0, ORGANIZE_MAX) : [];
    const byTopic = new Map<string, string[]>();
    for (const move of moves) {
      const target = typeof move.n === "number" ? movable[move.n - 1] : undefined;
      const slug = typeof move.topic === "string" ? topicSlug(move.topic) : null;
      if (target && slug && !byTopic.get(slug)?.includes(target.line)) byTopic.set(slug, [...byTopic.get(slug) ?? [], target.line]);
    }
    const chosen = [...byTopic.values()].flat();
    if (!chosen.length) return 0;
    const by = { who: bot.name, source: "organized" as const };
    let moved: string[] = [];
    await this.store.update(owner, MEMORY_FILE, by, (current) => {
      const now = linesOf(current ?? "");
      moved = chosen.filter((line) => now.includes(line));
      return joinLines(now.filter((line) => !moved.includes(line)));
    });
    for (const [slug, group] of byTopic) {
      const present = group.filter((line) => moved.includes(line));
      if (present.length) await this.appendTopic(owner, slug, present, by);
    }
    return moved.length;
  }

  /** Crosses out entries a newer entry contradicts: they move to the archive, marked superseded. */
  private async crossOut(bot: CrewBot, who: string, force: boolean): Promise<number> {
    const owner: MemoryOwner = { kind: "bot", id: bot.id };
    const entries = entriesOf((await this.store.read(owner, MEMORY_FILE)).text);
    if (entries.length < 5) return 0;
    const answer = await this.ask(bot, [{
      role: "system",
      content: 'Find notes in this memory that a NEWER note contradicts (the older one is no longer true). Only clear contradictions; a partial update is not one. Answer with JSON only: {"contradictions":[{"older":1,"newer":4}]} or {"contradictions":[]}.',
    }, { role: "user", content: entries.map((entry, n) => `${n + 1}. ${entry.date} · ${entry.text}`).join("\n") }], force);
    const pairs = Array.isArray(answer?.contradictions) ? answer!.contradictions as { older?: unknown; newer?: unknown }[] : [];
    const max = Math.floor(entries.length / 5);
    const older = pairs.flatMap((pair) => {
      const a = typeof pair.older === "number" ? entries[pair.older - 1] : undefined, b = typeof pair.newer === "number" ? entries[pair.newer - 1] : undefined;
      return a && b && a !== b && a.date <= b.date && !a.pinned ? [a.line] : [];
    }).slice(0, max);
    if (!older.length) return 0;
    let removed: string[] = [];
    await this.store.update(owner, MEMORY_FILE, { who, source: "tidy" }, (current) => {
      const now = linesOf(current ?? "");
      removed = older.filter((line) => now.includes(line));
      return joinLines(now.filter((line) => !removed.includes(line)));
    });
    if (removed.length) await this.store.update(owner, ARCHIVE_FILE, { who, source: "tidy" }, (current) =>
      `${current ?? ""}${current && !current.endsWith("\n") ? "\n" : ""}${removed.map((line) => `${line} · superseded ${localDay()}`).join("\n")}\n`);
    return removed.length;
  }

  /** Looks across the bot's recent conversations for what only shows across chats. */
  private async dream(bot: CrewBot, since: number, force: boolean): Promise<number> {
    const turns = (await recentTurns(this.ctx, bot, conversationsOf(this.ctx, bot).map((entry) => entry.id))).filter((turn) => turn.at >= since);
    const chats = [...new Set(turns.map((turn) => turn.conversationId))].slice(0, 20);
    if (chats.length < 2) return 0;
    let total = 0;
    const blocks: string[] = [];
    for (const id of chats) {
      let block = turns.filter((turn) => turn.conversationId === id).reverse().map((turn) => `User: ${turn.prompt}\n${turn.speaker}: ${turn.reply.slice(0, 600)}`).join("\n");
      if (block.length > DREAM_PER_CHAT) block = block.slice(-DREAM_PER_CHAT);
      if (total + block.length > DREAM_TOTAL) break;
      total += block.length;
      blocks.push(`## ${turns.find((turn) => turn.conversationId === id)!.chat}\n${block}`);
    }
    const memory = (await this.store.read({ kind: "bot", id: bot.id }, MEMORY_FILE)).text;
    const answer = await this.ask(bot, [{
      role: "system",
      content: [
        `You review ${bot.name}'s recent conversations together to notice lasting facts that only show across several chats (a recurring preference, an ongoing project).`,
        "Only facts the USER stated, with their exact words as quote, and your confidence from 0 to 1. Skip what MEMORY.md already says and anything like a secret.",
        'Answer with JSON only: {"facts":[{"text":"...","quote":"...","confidence":0.8,"core":true,"topic":"","about_person":false}]} with at most 5 facts.',
      ].join("\n"),
    }, { role: "user", content: `MEMORY.md:\n${memory || "(empty)"}\n\n${blocks.join("\n\n")}` }], force);
    return answer ? this.file(bot, answer.facts, turns.map((turn) => turn.prompt).join("\n"), 0.7) : 0;
  }

  /** The tidy-up without a model: expired notes to the archive, exact duplicates merged. */
  async localTidy(botId: string, who: string): Promise<void> {
    const local = await tidyFile(this.store, { kind: "bot", id: botId }, MEMORY_FILE, who);
    await this.setState(botId, { tidy: { at: new Date().toISOString(), ...local } });
  }

  /** The daily tidy-up (also "Tidy up now"): local clean-up, then the model steps while signed in. */
  async nightly(botId: string, who: string, force = false): Promise<string> {
    const bot = this.bot(botId);
    if (!bot) throw new Error("That bot no longer exists.");
    if (this.working.has(botId)) return "A tidy-up is already running.";
    const owner: MemoryOwner = { kind: "bot", id: botId };
    if (force) await this.capture(botId, true).catch(() => 0);
    this.working.add(botId);
    try {
      const local = await tidyFile(this.store, owner, MEMORY_FILE, who);
      const state = await this.state(botId);
      const since = state.dreamAt ? Date.parse(state.dreamAt) : Date.now() - DREAM_DAYS * 86_400_000;
      const signedIn = !!(await this.ctx.app.gateway());
      const crossed = signedIn && upkeepOn(bot) ? await this.crossOut(bot, who, force) : 0;
      const noticed = signedIn && upkeepOn(bot) ? await this.dream(bot, since, force) : 0;
      const filed = signedIn && upkeepOn(bot) && capacityOf((await this.store.read(owner, MEMORY_FILE)).text).chars > MEMORY_MAX_CHARS * ORGANIZE_SHARE ? await this.organize(bot, force) : 0;
      const tidy: TidySummary = { at: new Date().toISOString(), ...local, crossed, filed };
      await this.setState(botId, { tidy, nightlyDay: localDay(), ...(signedIn ? { dreamAt: new Date().toISOString() } : {}), ...(noticed ? { noticed: { at: new Date().toISOString(), count: noticed } } : {}) });
      this.changed(owner);
      return tidyText(tidy);
    } finally { this.working.delete(botId); }
  }
}
