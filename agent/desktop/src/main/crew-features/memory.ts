import { readdir, rm } from "node:fs/promises";
import { provideCrewSetup } from "../setup/crew-sinks.js";
import { setupMemory } from "./memory-setup.js";
import { join } from "node:path";
import type { CrewBot, Turn } from "../../shared.js";
import { localDay } from "./knowledge-io.js";
import { MEMORY_MAX_CHARS, MEMORY_MAX_LINES, TEAM_MAX_CHARS, isDay, shorten, linesOf, loadable, parseEntry, type MemoryEntry } from "./memory-entries.js";
import { ABOUT_FILE, MEMORY_FILE, addEntry, capacityOf, editLineTo, entryList, forgetLine, tidyFile, tidyText } from "./memory-ops.js";
import { accept, changedFields, dismiss, instructionHistory, proposals, recordVersion, snapshot, versions, type InstructionVersion, type Proposal } from "./memory-proposals.js";
import { recallContext } from "./memory-context.js";
import { turnText } from "./memory-sessions.js";
import { MemoryUpkeep, extensionOf, upkeepOn, type MemoryExtension, type UpkeepSettings } from "./memory-upkeep.js";
import { MemoryConflict, MemoryStore, extra, hashOf, ownerKey, topicSlug, type FileRead, type JournalRow, type MemoryOwner } from "./memory-store.js";
import { memoryInstructions, memoryTools, teammateMemory } from "./memory-tools.js";
import { forgiveRemoved, rememberRemoved } from "./memory-forget.js";
import { defineCrewFeature, type CrewFeatureContext } from "./types.js";

/**
 * Memory: what each bot keeps between conversations (MEMORY.md, topic files, daily logs,
 * per-conversation notes), a channel's team memory and what every bot knows about the user.
 * See memory-store.ts for the folder layout.
 */

export type { MemoryEntry, MemoryOwner, FileRead, MemoryExtension, Proposal, UpkeepSettings };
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
  upkeep: {
    on: boolean;
    aboutMe: boolean;
    noticed: { at: string; count: number } | null;
    problem: string | null;
    /** Set when the chosen upkeep model was unavailable and another one answered. */
    fallback: { wanted: string; used: string } | null;
  };
  /** Everything this bot loads each turn is large: offer a tidy-up. */
  heavy: boolean;
  history: (InstructionVersion & { changed: string[] })[];
}
export interface TeamOverview { memory: FileRead; entries: MemoryEntry[]; capacity: MemoryCapacity; versions: Record<string, { text: string; at: string }[]> }
export interface AboutOverview { memory: FileRead; learned: MemoryEntry[] }
export interface JournalView extends Omit<JournalRow, "before" | "after"> { change: "created" | "deleted" | "edited"; addedLines: string[]; removedLines: string[] }
/** `text` is set when the saved text differs from the draft (a daily log with lines appended meanwhile). */
export type SaveResult = { ok: true; hash: string; text?: string } | { ok: false; current: FileRead };

export interface MemoryApi {
  overview(botId: string): Promise<MemoryOverview>;
  /** The header's over-budget mark: null when everything loads or memory is off. */
  limit(botId: string): Promise<{ cutLines: number } | null>;
  read(owner: MemoryOwner, path: string): Promise<FileRead>;
  /** `base` is the text the editor read; a daily log merges lines appended since then. */
  save(owner: MemoryOwner, path: string, text: string, expectedHash: string, base?: string): Promise<SaveResult>;
  add(owner: MemoryOwner, text: string, until?: string): Promise<void>;
  forget(owner: MemoryOwner, path: string, line: string): Promise<void>;
  edit(owner: MemoryOwner, path: string, line: string, change: { text?: string; pinned?: boolean }): Promise<void>;
  newTopic(botId: string, name: string): Promise<string>;
  deleteFile(owner: MemoryOwner, path: string): Promise<boolean>;
  journal(owner: MemoryOwner): Promise<JournalView[]>;
  undo(owner: MemoryOwner, id: string): Promise<string>;
  change(owner: MemoryOwner, id: string): Promise<{ undone: boolean; undoable: boolean } | null>;
  /** Of these runs, those whose recall used the speaker's private chat: run id to the bot's name. */
  disclosures(runIds: string[]): Promise<Record<string, string>>;
  tidy(botId: string): Promise<string>;
  setEnabled(botId: string, enabled: boolean): Promise<void>;
  reveal(owner: MemoryOwner): Promise<void>;
  /** Whether an app on this computer opens obsidian:// links. */
  obsidianAvailable(): Promise<boolean>;
  /** Opens the owner's memory folder in Obsidian. */
  openObsidian(owner: MemoryOwner): Promise<void>;
  team(channelId: string): Promise<TeamOverview>;
  about(): Promise<AboutOverview>;
  proposals(filter: { target?: "team" | "about"; channelId?: string; botId?: string }): Promise<Proposal[]>;
  proposal(id: string): Promise<Proposal | null>;
  acceptProposal(id: string, text?: string): Promise<void>;
  dismissProposal(id: string): Promise<void>;
  restoreVersion(channelId: string, line: string, text: string): Promise<void>;
  settings(): Promise<UpkeepSettings>;
  setSettings(change: Partial<UpkeepSettings>): Promise<UpkeepSettings>;
  setBotOptions(botId: string, change: { upkeep?: boolean; aboutMe?: boolean }): Promise<void>;
  /** Saves a snapshot of every bot whose instructions changed (the window calls it when the roster changes). */
  snapshot(): Promise<void>;
  /** Asks to restore the instructions a bot had before a change; the version to save, or null when cancelled. */
  confirmRestore(botId: string, at: string): Promise<InstructionVersion | null>;
}

const YOU = { who: "You", source: "panel" as const };
const TIDY_EVERY_MS = 20 * 3_600_000;
const HEAVY_TOTAL = 12_000;
const HEAVY_MEMORY = 6_000;
export const memoryEnabled = (bot: CrewBot | undefined): boolean => !!bot && extensionOf(bot).enabled !== false;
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
/** Conversations whose next run's recall used the speaker's private chat, by conversation (set before the run starts). */
const privateUse = new Map<string, string>();
/** Runs whose recall used the speaker's private chat with the person. */
interface Disclosure { runId: string; botId: string }
const DISCLOSURES = "disclosures.json";
const DISCLOSURES_MAX = 500;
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
function channelOf(ctx: CrewFeatureContext, id: unknown): { kind: "channel"; id: string } {
  if (!ctx.roster().channels.some((channel) => channel.id === id)) throw new Error("That channel no longer exists.");
  return { kind: "channel", id: id as string };
}
const text = (value: unknown, name: string): string => {
  if (typeof value !== "string") throw new Error(`${name} is missing.`);
  return value;
};
const changed = (ctx: CrewFeatureContext, owner: MemoryOwner) => ctx.emit("changed", { owner: ownerKey(owner) });

const busy = (botId: string) => [...speakers].some(([conversation, speaker]) => speaker === botId && running.has(conversation));
/** One upkeep worker per data folder. */
const upkeeps = new Map<string, MemoryUpkeep>();
const upkeepOf = (ctx: CrewFeatureContext): MemoryUpkeep => {
  let upkeep = upkeeps.get(ctx.dataDir);
  if (!upkeep) { upkeep = new MemoryUpkeep(ctx, storeOf(ctx), busy); upkeeps.set(ctx.dataDir, upkeep); }
  return upkeep;
};
async function setOptions(ctx: CrewFeatureContext, bot: CrewBot, change: MemoryExtension): Promise<void> {
  const next = { ...extensionOf(bot), ...change };
  // Defaults (all on) are not stored.
  const stored = Object.fromEntries(Object.entries(next).filter(([, value]) => value === false));
  await ctx.setExtension({ kind: "bot", id: bot.id }, Object.keys(stored).length ? stored : undefined);
}

/** The tools a turn used and how many failed, for its daily log line: " (used bash, memory_log; 1 failed)". */
export function toolsNote(turn: Turn): string {
  const ends = turn.events.flatMap((event) => (event.type === "tool_end" ? [event] : []));
  if (!ends.length) return "";
  const names = [...new Set(ends.map((event) => event.name))].slice(0, 8);
  const failed = ends.filter((event) => event.isError).length;
  return ` (used ${names.join(", ")}${failed ? `; ${failed} failed` : ""})`;
}

/** Journals edits made to an owner's memory files outside the app since the app last wrote them. */
async function noticeOutside(ctx: CrewFeatureContext, owner: MemoryOwner): Promise<void> {
  const store = storeOf(ctx);
  const paths = owner.kind === "person" ? [ABOUT_FILE] : owner.kind === "channel" ? [MEMORY_FILE, "archive.md"]
    : [MEMORY_FILE, "archive.md", ...(await store.list(owner, "topics")).map((file) => file.path), ...(await store.list(owner, "threads")).map((file) => file.path)];
  if (await store.noticeOutside(owner, paths)) changed(ctx, owner);
}

export const memory = defineCrewFeature<MemoryApi>({
  id: "memory",
  title: "Memory",
  handlers: {
    overview: async (ctx, botId) => {
      const bot = botOf(ctx, botId);
      const store = storeOf(ctx);
      const owner: MemoryOwner = { kind: "bot", id: bot.id };
      await noticeOutside(ctx, owner).catch(() => {});
      const file = await store.read(owner, MEMORY_FILE);
      const list = entryList(file.text);
      const threads = (await store.list(owner, "threads")).map((thread) => {
        const chat = ctx.chatFor(thread.name);
        const record = chat && (chat.kind === "bot" ? ctx.roster().bots : ctx.roster().channels).find((entry) => entry.id === chat.id);
        return { ...thread, own: thread.name === bot.conversationId, label: thread.name === bot.conversationId ? "This conversation" : record ? record.name : "A deleted chat" };
      }).sort((a, b) => Number(b.own) - Number(a.own) || a.label.localeCompare(b.label));
      const state = await upkeepOf(ctx).state(bot.id);
      const summary = state.tidy ?? null;
      const load = capacityOf(file.text);
      const about = (await store.read({ kind: "person" }, ABOUT_FILE)).text.length;
      const history = await instructionHistory(ctx, bot.id);
      return {
        enabled: memoryEnabled(bot), memory: file, capacity: capacity(capacityOf(file.text), MEMORY_MAX_CHARS, MEMORY_MAX_LINES),
        entries: list.entries, other: list.other, expired: list.expired.length,
        topics: await store.list(owner, "topics"), logs: await store.list(owner, "log"), threads,
        tidy: { text: tidyText(summary), at: summary?.at ?? null },
        upkeep: {
          on: upkeepOn(bot), aboutMe: extensionOf(bot).aboutMe !== false, noticed: state.noticed ?? null, problem: state.lastError ?? null,
          fallback: state.wanted && state.used && state.wanted !== state.used ? { wanted: state.wanted, used: state.used } : null,
        },
        heavy: load.loadedChars >= HEAVY_MEMORY && load.loadedChars + about + bot.personality.length >= HEAVY_TOTAL,
        history: history.map((version, index) => ({ ...version, changed: changedFields(version, history[index + 1]) })),
      };
    },
    limit: async (ctx, botId) => {
      const bot = ctx.roster().bots.find((entry) => entry.id === botId);
      if (!bot || !memoryEnabled(bot)) return null;
      const result = capacityOf((await storeOf(ctx).read({ kind: "bot", id: bot.id }, MEMORY_FILE)).text);
      return result.cutLines ? { cutLines: result.cutLines } : null;
    },
    read: async (ctx, owner, path) => storeOf(ctx).read(ownerOf(ctx, owner), text(path, "The file")),
    save: async (ctx, ownerValue, path, body, expectedHash, baseText) => {
      const owner = ownerOf(ctx, ownerValue);
      const rel = text(path, "The file");
      const draft = text(body, "The text"), expected = text(expectedHash, "The version");
      const store = storeOf(ctx);
      // A daily log keeps growing while the person edits it: lines the bot appended since the editor read it
      // join the edit instead of making a conflict.
      let next = draft, hash = expected;
      if (rel.startsWith("log/") && typeof baseText === "string" && hashOf(baseText) === expected) {
        const current = await store.read(owner, rel);
        if (current.hash !== expected && current.text.startsWith(baseText)) {
          const tail = current.text.slice(baseText.length);
          next = `${draft}${draft && tail && !draft.endsWith("\n") ? "\n" : ""}${tail}`;
          hash = current.hash;
        }
      }
      try {
        let before = "";
        await store.update(owner, rel, YOU, (current) => { before = current ?? ""; return next; }, { expectedHash: hash });
        // Facts the person deletes from About you stay deleted: upkeep does not propose them again.
        if (owner.kind === "person") await rememberRemoved(ctx, extra(linesOf(before), linesOf(next)).map((entry) => entry.line).filter((line) => parseEntry(line)));
        changed(ctx, owner);
        return { ok: true, hash: (await store.read(owner, rel)).hash, ...(next !== draft ? { text: next } : {}) };
      } catch (error) {
        if (error instanceof MemoryConflict) return { ok: false, current: error.current };
        throw error;
      }
    },
    add: async (ctx, ownerValue, body, until) => {
      const owner = ownerOf(ctx, ownerValue);
      if (until !== undefined && until !== null && until !== "" && !isDay(until)) throw new Error("Use a date like 2026-12-31.");
      const rel = owner.kind === "person" ? ABOUT_FILE : MEMORY_FILE;
      await forgiveRemoved(ctx, text(body, "The note"));
      await addEntry(storeOf(ctx), owner, rel, { text: text(body, "The note"), ...(typeof until === "string" && until ? { until } : {}), ...(owner.kind === "person" ? {} : { by: "you" }) }, YOU);
      changed(ctx, owner);
    },
    forget: async (ctx, ownerValue, path, line) => {
      const owner = ownerOf(ctx, ownerValue);
      await forgetLine(storeOf(ctx), owner, text(path, "The file"), text(line, "The note"), YOU);
      if (owner.kind !== "channel") await rememberRemoved(ctx, [line as string]);
      changed(ctx, owner);
    },
    edit: async (ctx, ownerValue, path, line, change) => {
      const owner = ownerOf(ctx, ownerValue);
      const next = (change ?? {}) as { text?: unknown; pinned?: unknown };
      const before = text(line, "The note");
      const result = await editLineTo(storeOf(ctx), owner, text(path, "The file"), before, {
        ...(typeof next.text === "string" ? { text: next.text } : {}), ...(typeof next.pinned === "boolean" ? { pinned: next.pinned } : {}),
      }, YOU);
      if (owner.kind === "channel") await recordVersion(storeOf(ctx), owner.id, before, result.line);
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
    journal: async (ctx, ownerValue) => {
      const owner = ownerOf(ctx, ownerValue);
      await noticeOutside(ctx, owner).catch(() => {});
      return (await storeOf(ctx).journal(owner)).map(({ before, after, ...row }) => {
      const a = linesOf(before ?? ""), b = linesOf(after ?? "");
      return { ...row, change: !row.undoable ? "edited" as const : before === null ? "created" as const : after === null ? "deleted" as const : "edited" as const, addedLines: extra(b, a).slice(0, 20).map((entry) => entry.line), removedLines: extra(a, b).slice(0, 20).map((entry) => entry.line) };
      });
    },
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
    disclosures: async (ctx, runIds) => {
      const wanted = new Set(Array.isArray(runIds) ? runIds.filter((id): id is string => typeof id === "string") : []);
      const rows = await ctx.readJson<Disclosure[]>(DISCLOSURES, []);
      return Object.fromEntries(rows.flatMap((row) => {
        const bot = wanted.has(row.runId) ? ctx.roster().bots.find((entry) => entry.id === row.botId) : undefined;
        return bot ? [[row.runId, bot.name]] : [];
      }));
    },
    tidy: async (ctx, botId) => upkeepOf(ctx).nightly(botOf(ctx, botId).id, "You", true),
    setEnabled: async (ctx, botId, enabled) => {
      const bot = botOf(ctx, botId);
      if (busy(bot.id)) throw new Error("Stop this bot's turn before changing this setting.");
      await setOptions(ctx, bot, { enabled: enabled !== false });
      changed(ctx, { kind: "bot", id: bot.id });
    },
    reveal: async (ctx, owner) => ctx.app.reveal(await storeOf(ctx).ensure(ownerOf(ctx, owner))),
    // Offered only where a notes app answers obsidian:// links (none is registered on most Linux desktops).
    obsidianAvailable: async () => {
      const { app } = await import("electron");
      return !!app.getApplicationNameForProtocol?.("obsidian://");
    },
    openObsidian: async (ctx, owner) => {
      const { shell } = await import("electron");
      await shell.openExternal(`obsidian://open?path=${encodeURIComponent(await storeOf(ctx).ensure(ownerOf(ctx, owner)))}`);
    },
    team: async (ctx, channelId) => {
      const owner = channelOf(ctx, channelId);
      await noticeOutside(ctx, owner).catch(() => {});
      const file = await storeOf(ctx).read(owner, MEMORY_FILE);
      const today = localDay();
      const entries = entryList(file.text, today).entries.sort((a, b) => Number(!!b.pinned) - Number(!!a.pinned));
      return { memory: file, entries, capacity: capacity(loadable(file.text, today, { maxChars: TEAM_MAX_CHARS }), TEAM_MAX_CHARS, 0), versions: await versions(storeOf(ctx), owner.id) };
    },
    about: async (ctx) => {
      await noticeOutside(ctx, { kind: "person" }).catch(() => {});
      const file = await storeOf(ctx).read({ kind: "person" }, ABOUT_FILE);
      return { memory: file, learned: linesOf(file.text).flatMap((line) => parseEntry(line) ?? []).filter((entry) => entry.by && entry.by !== "you").reverse() };
    },
    proposals: async (ctx, filter) => {
      const want = (filter ?? {}) as { target?: unknown; channelId?: unknown; botId?: unknown };
      return (await proposals(ctx)).filter((row) => row.status === "pending" && (!want.target || row.target === want.target)
        && (!want.channelId || row.channelId === want.channelId) && (!want.botId || row.botId === want.botId));
    },
    proposal: async (ctx, id) => (await proposals(ctx)).find((row) => row.id === id) ?? null,
    acceptProposal: async (ctx, id, edited) => {
      const proposal = await accept(ctx, storeOf(ctx), text(id, "The proposal"), typeof edited === "string" ? edited : undefined);
      changed(ctx, proposal.target === "about" ? { kind: "person" } : { kind: "channel", id: proposal.channelId! });
      ctx.emit("proposals");
    },
    dismissProposal: async (ctx, id) => { await dismiss(ctx, text(id, "The proposal")); ctx.emit("proposals"); },
    restoreVersion: async (ctx, channelId, line, body) => {
      const owner = channelOf(ctx, channelId);
      const before = text(line, "The note");
      const result = await editLineTo(storeOf(ctx), owner, MEMORY_FILE, before, { text: text(body, "The text") }, YOU);
      await recordVersion(storeOf(ctx), owner.id, before, result.line);
      changed(ctx, owner);
    },
    settings: async (ctx) => upkeepOf(ctx).settings(),
    setSettings: async (ctx, change) => {
      const next = (change ?? {}) as Partial<Record<keyof UpkeepSettings, unknown>>;
      return upkeepOf(ctx).saveSettings({
        ...(next.model === null || typeof next.model === "string" ? { model: (next.model as string | null) || null } : {}),
        ...(typeof next.learnFromGroups === "boolean" ? { learnFromGroups: next.learnFromGroups } : {}),
      });
    },
    setBotOptions: async (ctx, botId, change) => {
      const bot = botOf(ctx, botId);
      const next = (change ?? {}) as { upkeep?: unknown; aboutMe?: unknown };
      await setOptions(ctx, bot, { ...(typeof next.upkeep === "boolean" ? { upkeep: next.upkeep } : {}), ...(typeof next.aboutMe === "boolean" ? { aboutMe: next.aboutMe } : {}) });
      changed(ctx, { kind: "bot", id: bot.id });
    },
    snapshot: async (ctx) => {
      for (const bot of ctx.roster().bots) if (await snapshot(ctx, bot)) changed(ctx, { kind: "bot", id: bot.id });
    },
    confirmRestore: async (ctx, botId, at) => {
      const bot = botOf(ctx, botId);
      const rows = await instructionHistory(ctx, bot.id);
      const index = rows.findIndex((row) => row.at === at);
      const previous = rows[index + 1];
      if (index < 0 || !previous) throw new Error("The exact previous instructions are unavailable for this change.");
      if (!await ctx.app.confirm("Restore previous instructions?", `Replaces ${bot.name}'s current instructions with the version before this change. The current version stays in the history.`, "Restore")) return null;
      return previous;
    },
  },
  tools: (plan, ctx) => (memoryEnabled(plan.speaker) ? memoryTools(plan, storeOf(ctx), ctx, (owner) => changed(ctx, owner)) : []),
  instructions: async (plan, ctx) => {
    speakers.set(plan.conversationId, plan.speaker.id);
    await snapshot(ctx, plan.speaker).catch(() => false);
    return memoryEnabled(plan.speaker) ? memoryInstructions(plan, storeOf(ctx)) : undefined;
  },
  context: async (plan, ctx) => {
    if (!memoryEnabled(plan.speaker)) return undefined;
    const recalled = await recallContext(plan, storeOf(ctx), ctx);
    if (recalled.usedPrivate) privateUse.set(plan.conversationId, plan.speaker.id); else privateUse.delete(plan.conversationId);
    return recalled.text;
  },
  teammateInstructions: async (plan, teammate, ctx) => (memoryEnabled(teammate) ? teammateMemory(plan, teammate, storeOf(ctx)) : undefined),
  onReady: async (ctx) => {
    provideCrewSetup("memory", setupMemory(storeOf(ctx)));
    for (const bot of ctx.roster().bots) await snapshot(ctx, bot).catch(() => false);
    upkeepOf(ctx).start();
  },
  onRunStart: async (run, ctx) => {
    running.add(run.conversationId);
    const speaker = speakers.get(run.conversationId);
    if (speaker && /^[A-Za-z0-9][A-Za-z0-9-]{0,63}$/.test(speaker)) await noticeOutside(ctx, { kind: "bot", id: speaker }).catch(() => {});
    // The run's recall used the bot's private chat: its reply says so.
    const botId = privateUse.get(run.conversationId);
    privateUse.delete(run.conversationId);
    if (!botId) return;
    const rows = await ctx.readJson<Disclosure[]>(DISCLOSURES, []);
    await ctx.writeJson(DISCLOSURES, [{ runId: run.runId, botId }, ...rows.filter((row) => row.runId !== run.runId)].slice(0, DISCLOSURES_MAX));
    ctx.emit("disclosures");
  },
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
    const last = (await ctx.app.history?.(run.conversationId).catch(() => []))?.find((turn) => turn.id === run.runId);
    const reply = last ? shorten(turnText(last).reply.replace(/\s+/g, " ").trim(), 160) : "";
    await store.append({ kind: "bot", id: bot.id }, `log/${localDay(at)}.md`, `- ${at.toTimeString().slice(0, 5)} · ${what} in ${where}${last ? toolsNote(last) : ""}${reply ? `: ${reply}` : ""}`);
    if (run.status === "complete") await upkeepOf(ctx).turnEnded(bot, run.conversationId, run.runId, run.chat.kind === "channel");
    // Expired notes move to the archive and duplicates merge at least daily, without a model.
    const upkeep = upkeepOf(ctx);
    const tidy = (await upkeep.state(bot.id)).tidy;
    if (!tidy || Date.now() - Date.parse(tidy.at) > TIDY_EVERY_MS) await upkeep.localTidy(bot.id, "Daily tidy-up");
    changed(ctx, { kind: "bot", id: bot.id });
  },
  onRemoved: async (kind, record, ctx) => {
    await storeOf(ctx).removeOwner({ kind, id: record.id });
    if (kind === "bot") await rm(join(ctx.dataDir, "history", `${record.id}.json`), { force: true });
  },
  onConversationDeleted: async (conversationId, ctx) => {
    const store = storeOf(ctx);
    let bots: string[] = [];
    try { bots = await readdir(join(ctx.dataDir, "bots")); } catch { return; }
    await Promise.all(bots.filter((id) => /^[A-Za-z0-9-]{1,64}$/.test(id) && /^[A-Za-z0-9-]{1,64}$/.test(conversationId))
      .map((id) => rm(store.path({ kind: "bot", id }, `threads/${conversationId}.md`), { force: true })));
  },
});
