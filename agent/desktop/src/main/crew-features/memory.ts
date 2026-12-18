import { readFile, readdir, rm } from "node:fs/promises";
import { join } from "node:path";
import type { CrewBot } from "../../shared.js";
import { localDay, writeTextAtomic } from "./knowledge-io.js";
import { MEMORY_MAX_CHARS, MEMORY_MAX_LINES, TEAM_MAX_CHARS, isDay, linesOf, loadable, parseEntry, type MemoryEntry } from "./memory-entries.js";
import { MEMORY_FILE, addEntry, capacityOf, editLine, entryList, forgetLine, tidyFile, tidyText, type TidySummary } from "./memory-ops.js";
import { MemoryConflict, MemoryStore, extra, ownerKey, topicSlug, type FileRead, type JournalRow, type MemoryOwner } from "./memory-store.js";
import { ABOUT_FILE, memoryInstructions, memoryTools } from "./memory-tools.js";
import { defineCrewFeature, type CrewFeatureContext } from "./types.js";

/**
 * Memory: what each bot keeps between conversations (MEMORY.md, topic files, daily logs,
 * per-conversation notes), a channel's team memory and what every bot knows about the user.
 * See memory-store.ts for the folder layout.
 */

export type { MemoryEntry, MemoryOwner, FileRead };
export interface MemoryExtension { enabled?: boolean }
export interface MemoryFileInfo { path: string; name: string; bytes: number; modified: string }
export interface MemoryCapacity { lines: number; chars: number; loadedLines: number; loadedChars: number; cutLines: number; maxLines: number; maxChars: number }
export interface MemoryOverview {
  enabled: boolean;
  memory: FileRead;
  capacity: MemoryCapacity;
  entries: MemoryEntry[];
  /** Hand-written lines that are not dated entries; they show in the text editor. */
  other: number;
  expired: number;
  topics: MemoryFileInfo[];
  logs: MemoryFileInfo[];
  /** Per-conversation notes, labelled with the chat they belong to. The bot's own chat comes first. */
  threads: (MemoryFileInfo & { label: string; own: boolean })[];
  tidy: { text: string; at: string | null };
}
export interface TeamOverview { memory: FileRead; entries: MemoryEntry[]; capacity: MemoryCapacity }
export interface AboutOverview { memory: FileRead; learned: MemoryEntry[] }
export interface JournalView extends Omit<JournalRow, "before" | "after"> { change: "created" | "deleted" | "edited"; addedLines: string[]; removedLines: string[] }
export type SaveResult = { ok: true; hash: string } | { ok: false; current: FileRead };

export interface MemoryApi {
  overview(botId: string): Promise<MemoryOverview>;
  /** The header's over-budget mark: null when everything loads or memory is off. */
  limit(botId: string): Promise<{ cutLines: number } | null>;
  read(owner: MemoryOwner, path: string): Promise<FileRead>;
  save(owner: MemoryOwner, path: string, text: string, expectedHash: string): Promise<SaveResult>;
  add(owner: MemoryOwner, text: string, until?: string): Promise<void>;
  forget(owner: MemoryOwner, path: string, line: string): Promise<void>;
  edit(owner: MemoryOwner, path: string, line: string, change: { text?: string; pinned?: boolean }): Promise<void>;
  newTopic(botId: string, name: string): Promise<string>;
  deleteFile(owner: MemoryOwner, path: string): Promise<boolean>;
  journal(owner: MemoryOwner): Promise<JournalView[]>;
  undo(owner: MemoryOwner, id: string): Promise<string>;
  change(owner: MemoryOwner, id: string): Promise<{ undone: boolean; undoable: boolean } | null>;
  tidy(botId: string): Promise<string>;
  setEnabled(botId: string, enabled: boolean): Promise<void>;
  reveal(owner: MemoryOwner): Promise<void>;
  team(channelId: string): Promise<TeamOverview>;
  about(): Promise<AboutOverview>;
}

const YOU = { who: "You", source: "panel" as const };
const TIDY_EVERY_MS = 20 * 3_600_000;
export const memoryEnabled = (bot: CrewBot | undefined): boolean => (bot?.extensions.memory as MemoryExtension | undefined)?.enabled !== false;
const capacity = (result: ReturnType<typeof loadable>, maxChars: number, maxLines: number): MemoryCapacity =>
  ({ lines: result.lines, chars: result.chars, loadedLines: result.loadedLines, loadedChars: result.loadedChars, cutLines: result.cutLines, maxLines, maxChars });

/** One store per data folder, so tools, handlers and hooks share the per-owner write queue. */
const stores = new Map<string, MemoryStore>();
const storeOf = (ctx: CrewFeatureContext): MemoryStore => {
  let store = stores.get(ctx.dataDir);
  if (!store) { store = new MemoryStore(ctx.dataDir); stores.set(ctx.dataDir, store); }
  return store;
};
/** Which bot answers each running conversation, so a setting does not change under a running turn. */
const speakers = new Map<string, string>();
/** Conversations whose run started and has not ended. */
const running = new Set<string>();

function botOf(ctx: CrewFeatureContext, id: unknown): CrewBot {
  const bot = ctx.roster().bots.find((entry) => entry.id === id);
  if (!bot) throw new Error("That bot no longer exists.");
  return bot;
}
function ownerOf(ctx: CrewFeatureContext, value: unknown): MemoryOwner {
  const owner = value as Partial<{ kind: string; id: string }> | null;
  if (owner?.kind === "person") return { kind: "person" };
  if (owner?.kind === "bot") return { kind: "bot", id: botOf(ctx, owner.id).id };
  if (owner?.kind === "channel" && ctx.roster().channels.some((channel) => channel.id === owner.id)) return { kind: "channel", id: owner.id! };
  throw new Error("That memory no longer exists.");
}
const text = (value: unknown, name: string): string => {
  if (typeof value !== "string") throw new Error(`${name} is missing.`);
  return value;
};
const changed = (ctx: CrewFeatureContext, owner: MemoryOwner) => ctx.emit("changed", { owner: ownerKey(owner) });

async function tidyBot(ctx: CrewFeatureContext, botId: string, who: string): Promise<string> {
  const store = storeOf(ctx);
  const owner: MemoryOwner = { kind: "bot", id: botId };
  const result = await tidyFile(store, owner, MEMORY_FILE, who);
  const summary: TidySummary = { at: new Date().toISOString(), ...result };
  await writeTextAtomic(join(store.dir(owner), "upkeep.json"), JSON.stringify(summary));
  changed(ctx, owner);
  return tidyText(summary);
}
async function lastTidy(store: MemoryStore, botId: string): Promise<TidySummary | null> {
  try { return JSON.parse(await readFile(join(store.dir({ kind: "bot", id: botId }), "upkeep.json"), "utf8")) as TidySummary; }
  catch { return null; }
}

export const memory = defineCrewFeature<MemoryApi>({
  id: "memory",
  title: "Memory",
  handlers: {
    overview: async (ctx, botId) => {
      const bot = botOf(ctx, botId);
      const store = storeOf(ctx);
      const owner: MemoryOwner = { kind: "bot", id: bot.id };
      const file = await store.read(owner, MEMORY_FILE);
      const list = entryList(file.text);
      const threads = (await store.list(owner, "threads")).map((thread) => {
        const chat = ctx.chatFor(thread.name);
        const record = chat && (chat.kind === "bot" ? ctx.roster().bots : ctx.roster().channels).find((entry) => entry.id === chat.id);
        return { ...thread, own: thread.name === bot.conversationId, label: thread.name === bot.conversationId ? "This conversation" : record ? record.name : "A deleted chat" };
      }).sort((a, b) => Number(b.own) - Number(a.own) || a.label.localeCompare(b.label));
      const summary = await lastTidy(store, bot.id);
      return {
        enabled: memoryEnabled(bot), memory: file, capacity: capacity(capacityOf(file.text), MEMORY_MAX_CHARS, MEMORY_MAX_LINES),
        entries: list.entries, other: list.other, expired: list.expired.length,
        topics: await store.list(owner, "topics"), logs: await store.list(owner, "log"), threads,
        tidy: { text: tidyText(summary), at: summary?.at ?? null },
      };
    },
    limit: async (ctx, botId) => {
      const bot = ctx.roster().bots.find((entry) => entry.id === botId);
      if (!bot || !memoryEnabled(bot)) return null;
      const result = capacityOf((await storeOf(ctx).read({ kind: "bot", id: bot.id }, MEMORY_FILE)).text);
      return result.cutLines ? { cutLines: result.cutLines } : null;
    },
    read: async (ctx, owner, path) => storeOf(ctx).read(ownerOf(ctx, owner), text(path, "The file")),
    save: async (ctx, ownerValue, path, body, expectedHash) => {
      const owner = ownerOf(ctx, ownerValue);
      const rel = text(path, "The file");
      if (rel.startsWith("log/")) throw new Error("Daily logs are kept as the bot wrote them.");
      try {
        await storeOf(ctx).update(owner, rel, YOU, () => text(body, "The text"), { expectedHash: text(expectedHash, "The version") });
        changed(ctx, owner);
        return { ok: true, hash: (await storeOf(ctx).read(owner, rel)).hash };
      } catch (error) {
        if (error instanceof MemoryConflict) return { ok: false, current: error.current };
        throw error;
      }
    },
    add: async (ctx, ownerValue, body, until) => {
      const owner = ownerOf(ctx, ownerValue);
      if (until !== undefined && until !== null && until !== "" && !isDay(until)) throw new Error("Use a date like 2026-12-31.");
      const rel = owner.kind === "person" ? ABOUT_FILE : MEMORY_FILE;
      await addEntry(storeOf(ctx), owner, rel, { text: text(body, "The note"), ...(typeof until === "string" && until ? { until } : {}), ...(owner.kind === "channel" ? { by: "you" } : {}) }, YOU);
      changed(ctx, owner);
    },
    forget: async (ctx, ownerValue, path, line) => {
      const owner = ownerOf(ctx, ownerValue);
      await forgetLine(storeOf(ctx), owner, text(path, "The file"), text(line, "The note"), YOU);
      changed(ctx, owner);
    },
    edit: async (ctx, ownerValue, path, line, change) => {
      const owner = ownerOf(ctx, ownerValue);
      const next = (change ?? {}) as { text?: unknown; pinned?: unknown };
      await editLine(storeOf(ctx), owner, text(path, "The file"), text(line, "The note"), {
        ...(typeof next.text === "string" ? { text: next.text } : {}), ...(typeof next.pinned === "boolean" ? { pinned: next.pinned } : {}),
      }, YOU);
      changed(ctx, owner);
    },
    newTopic: async (ctx, botId, name) => {
      const owner: MemoryOwner = { kind: "bot", id: botOf(ctx, botId).id };
      const slug = topicSlug(text(name, "The name"));
      if (!slug) throw new Error("Give the topic a name with letters, numbers, spaces, dots or dashes.");
      const path = `topics/${slug}.md`;
      const store = storeOf(ctx);
      if ((await store.read(owner, path)).exists) throw new Error(`There is already a topic named ${slug}.`);
      await store.update(owner, path, YOU, () => `# ${text(name, "The name").trim()}\n`);
      changed(ctx, owner);
      return path;
    },
    deleteFile: async (ctx, ownerValue, path) => {
      const owner = ownerOf(ctx, ownerValue);
      const rel = text(path, "The file");
      const name = rel.replace(/^.*\//, "").replace(/\.md$/, "");
      if (!await ctx.app.confirm(`Delete ${name}?`, "You can bring it back with Undo in Changes, unless it is a daily log.", "Delete")) return false;
      if (rel.startsWith("log/")) await rm(storeOf(ctx).path(owner, rel), { force: true });
      else await storeOf(ctx).remove(owner, rel, YOU);
      changed(ctx, owner);
      return true;
    },
    journal: async (ctx, owner) => (await storeOf(ctx).journal(ownerOf(ctx, owner))).map(({ before, after, ...row }) => {
      const a = linesOf(before ?? ""), b = linesOf(after ?? "");
      return { ...row, change: !row.undoable ? "edited" as const : before === null ? "created" as const : after === null ? "deleted" as const : "edited" as const, addedLines: extra(b, a).slice(0, 20).map((entry) => entry.line), removedLines: extra(a, b).slice(0, 20).map((entry) => entry.line) };
    }),
    undo: async (ctx, ownerValue, id) => {
      const owner = ownerOf(ctx, ownerValue);
      const result = await storeOf(ctx).undo(owner, text(id, "The change"), "You");
      changed(ctx, owner);
      if (!result.ok) throw new Error(`Can't undo: ${result.reason}`);
      return `Undid that change to ${result.path}.`;
    },
    change: async (ctx, owner, id) => {
      const row = (await storeOf(ctx).journal(ownerOf(ctx, owner))).find((entry) => entry.id === id);
      return row ? { undone: !!row.undone, undoable: row.undoable } : null;
    },
    tidy: async (ctx, botId) => tidyBot(ctx, botOf(ctx, botId).id, "You"),
    setEnabled: async (ctx, botId, enabled) => {
      const bot = botOf(ctx, botId);
      if ([...speakers].some(([conversation, speaker]) => speaker === bot.id && running.has(conversation))) throw new Error("Stop this bot's turn before changing this setting.");
      await ctx.setExtension({ kind: "bot", id: bot.id }, enabled === false ? { enabled: false } : undefined);
      changed(ctx, { kind: "bot", id: bot.id });
    },
    reveal: async (ctx, owner) => ctx.app.reveal(await storeOf(ctx).ensure(ownerOf(ctx, owner))),
    team: async (ctx, channelId) => {
      const owner = ownerOf(ctx, { kind: "channel", id: channelId });
      const file = await storeOf(ctx).read(owner, MEMORY_FILE);
      const today = localDay();
      const entries = entryList(file.text, today).entries.sort((a, b) => Number(!!b.pinned) - Number(!!a.pinned));
      return { memory: file, entries, capacity: capacity(loadable(file.text, today, { maxChars: TEAM_MAX_CHARS }), TEAM_MAX_CHARS, 0) };
    },
    about: async (ctx) => {
      const file = await storeOf(ctx).read({ kind: "person" }, ABOUT_FILE);
      return { memory: file, learned: linesOf(file.text).flatMap((line) => parseEntry(line) ?? []).filter((entry) => entry.by && entry.by !== "you").reverse() };
    },
  },
  tools: (plan, ctx) => (memoryEnabled(plan.speaker) ? memoryTools(plan, storeOf(ctx), (owner) => changed(ctx, owner)) : []),
  instructions: async (plan, ctx) => {
    speakers.set(plan.conversationId, plan.speaker.id);
    return memoryEnabled(plan.speaker) ? memoryInstructions(plan, storeOf(ctx)) : undefined;
  },
  onRunStart: (run) => { running.add(run.conversationId); },
  onRunEnd: async (run, ctx) => {
    running.delete(run.conversationId);
    const botId = speakers.get(run.conversationId);
    speakers.delete(run.conversationId);
    const bot = ctx.roster().bots.find((entry) => entry.id === botId);
    if (!bot || !memoryEnabled(bot)) return;
    const store = storeOf(ctx);
    const where = run.chat.kind === "channel" ? ctx.roster().channels.find((channel) => channel.id === run.chat.id)?.name ?? "a channel" : "a direct chat";
    const what = { complete: "Finished a turn", aborted: "Was stopped during a turn", limit: "Reached the turn limit", error: "A turn ended with an error", interrupted: "A turn was interrupted" }[run.status];
    const at = new Date();
    await store.append({ kind: "bot", id: bot.id }, `log/${localDay(at)}.md`, `- ${at.toTimeString().slice(0, 5)} · ${what} in ${where}`);
    // Once a day, expired notes move to the archive and duplicates merge.
    const last = await lastTidy(store, bot.id);
    if (!last || Date.now() - Date.parse(last.at) > TIDY_EVERY_MS) await tidyBot(ctx, bot.id, "Daily tidy-up");
    else changed(ctx, { kind: "bot", id: bot.id });
  },
  onRemoved: async (kind, record, ctx) => storeOf(ctx).removeOwner({ kind, id: record.id }),
  onConversationDeleted: async (conversationId, ctx) => {
    const store = storeOf(ctx);
    let bots: string[] = [];
    try { bots = await readdir(join(ctx.dataDir, "bots")); } catch { return; }
    await Promise.all(bots.filter((id) => /^[A-Za-z0-9-]{1,64}$/.test(id) && /^[A-Za-z0-9-]{1,64}$/.test(conversationId))
      .map((id) => rm(store.path({ kind: "bot", id }, `threads/${conversationId}.md`), { force: true })));
  },
});
