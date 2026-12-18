import { randomUUID } from "node:crypto";
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import type { CrewBot } from "../../shared.js";
import { writeTextAtomic } from "./knowledge-io.js";
import { cleanText, parseEntry, type TeamKind } from "./memory-entries.js";
import { ABOUT_FILE, MEMORY_FILE, addEntry, editLineTo, forgetLine } from "./memory-ops.js";
import type { MemoryOwner, MemoryStore } from "./memory-store.js";
import type { CrewFeatureContext } from "./types.js";

/**
 * Changes that wait for the person: a bot's proposal to team memory, and facts upkeep noticed
 * about the user for About you. Also the earlier versions of team notes, and each bot's
 * instruction history.
 */

const PROPOSALS = "proposals.json";
const PROPOSALS_MAX = 200;
const VERSIONS_MAX = 50;
const HISTORY_MAX = 50;

export interface Proposal {
  id: string;
  target: "team" | "about";
  channelId?: string;
  action: "save" | "forget";
  text: string;
  kind?: TeamKind;
  /** The note it replaces or forgets, exactly as stored. */
  line?: string;
  quote?: string;
  reason?: string;
  from: string;
  botId?: string;
  conversationId?: string;
  at: string;
  status: "pending" | "accepted" | "dismissed";
  resolvedAt?: string;
}

export async function proposals(ctx: CrewFeatureContext): Promise<Proposal[]> {
  return ctx.readJson<Proposal[]>(PROPOSALS, []);
}
async function saveProposals(ctx: CrewFeatureContext, rows: Proposal[]): Promise<void> {
  const pending = rows.filter((row) => row.status === "pending");
  const resolved = rows.filter((row) => row.status !== "pending").slice(0, Math.max(0, PROPOSALS_MAX - pending.length));
  await ctx.writeJson(PROPOSALS, [...pending, ...resolved].sort((a, b) => b.at.localeCompare(a.at)));
}

/** Files a proposal, unless the same one already waits. */
export async function propose(ctx: CrewFeatureContext, draft: Omit<Proposal, "id" | "at" | "status">): Promise<Proposal> {
  const rows = await proposals(ctx);
  const text = cleanText(draft.text);
  if (!text && draft.action === "save") throw new Error("Say what the note should be.");
  const same = rows.find((row) => row.status === "pending" && row.target === draft.target && row.channelId === draft.channelId && row.action === draft.action && row.text.toLowerCase() === text.toLowerCase());
  if (same) return same;
  const proposal: Proposal = { ...draft, text, id: randomUUID().slice(0, 8), at: new Date().toISOString(), status: "pending" };
  await saveProposals(ctx, [proposal, ...rows]);
  return proposal;
}

const ownerOf = (proposal: Proposal): MemoryOwner => (proposal.target === "about" ? { kind: "person" } : { kind: "channel", id: proposal.channelId! });
const fileOf = (proposal: Proposal) => (proposal.target === "about" ? ABOUT_FILE : MEMORY_FILE);

/** Applies a proposal (with the person's edit, if any). A replaced note that changed meanwhile refuses. */
export async function accept(ctx: CrewFeatureContext, store: MemoryStore, id: string, edited?: string): Promise<Proposal> {
  const rows = await proposals(ctx);
  const proposal = rows.find((row) => row.id === id);
  if (!proposal) throw new Error("That proposal is gone.");
  if (proposal.status !== "pending") throw new Error(proposal.status === "accepted" ? "That proposal was already accepted." : "That proposal was dismissed.");
  const owner = ownerOf(proposal), file = fileOf(proposal);
  const by = { who: proposal.from, source: "accepted" as const };
  const text = edited?.trim() ? edited : proposal.text;
  const current = (await store.read(owner, file)).text;
  if (proposal.line && !current.split("\n").includes(proposal.line)) throw new Error("This note changed or was removed while the proposal waited. Dismiss it, or add the note yourself.");
  if (proposal.action === "forget") {
    if (!proposal.line) throw new Error("That proposal names no note to forget.");
    await forgetLine(store, owner, file, proposal.line, by);
  } else if (proposal.line) {
    await editLineTo(store, owner, file, proposal.line, { text }, by);
  } else {
    await addEntry(store, owner, file, { text, by: proposal.from, ...(proposal.kind ? { kind: proposal.kind } : {}) }, by);
  }
  const resolved: Proposal = { ...proposal, text: cleanText(text), status: "accepted", resolvedAt: new Date().toISOString() };
  await saveProposals(ctx, rows.map((row) => (row.id === id ? resolved : row)));
  return resolved;
}

export async function dismiss(ctx: CrewFeatureContext, id: string): Promise<void> {
  const rows = await proposals(ctx);
  if (!rows.some((row) => row.id === id && row.status === "pending")) throw new Error("That proposal is no longer waiting.");
  await saveProposals(ctx, rows.map((row) => (row.id === id ? { ...row, status: "dismissed", resolvedAt: new Date().toISOString() } : row)));
}

/** The pending team note a phrase picks out, for propose_team_memory's `key`. */
export function teamLine(text: string, key: string): string | undefined {
  const needle = key.toLowerCase().trim();
  const lines = text.split("\n").filter((line) => parseEntry(line));
  return lines.find((line) => line === key) ?? lines.find((line) => parseEntry(line)!.text.toLowerCase().includes(needle));
}

// Earlier versions of each team note, keyed by the note as it now reads.

type Versions = Record<string, { text: string; at: string }[]>;
const versionsPath = (store: MemoryStore, channelId: string) => join(store.dir({ kind: "channel", id: channelId }), "versions.json");
export async function versions(store: MemoryStore, channelId: string): Promise<Versions> {
  try { return JSON.parse(await readFile(versionsPath(store, channelId), "utf8")) as Versions; } catch { return {}; }
}
/** Records that `before` now reads `after`: its earlier versions move to the new line. */
export async function recordVersion(store: MemoryStore, channelId: string, before: string, after: string): Promise<void> {
  if (before === after) return;
  const all = await versions(store, channelId);
  const entry = parseEntry(before);
  if (!entry || entry.text === parseEntry(after)?.text) { if (all[before]) { all[after] = all[before]!; delete all[before]; await writeTextAtomic(versionsPath(store, channelId), JSON.stringify(all)); } return; }
  all[after] = [{ text: entry.text, at: new Date().toISOString() }, ...(all[before] ?? [])].slice(0, VERSIONS_MAX);
  delete all[before];
  await writeTextAtomic(versionsPath(store, channelId), JSON.stringify(all));
}

// Instruction history: a snapshot each time a bot's name, role, instructions or model changes.

export interface InstructionVersion { at: string; name: string; role: string; personality: string; model: string }
const historyPath = (ctx: CrewFeatureContext, botId: string) => join(ctx.dataDir, "history", `${botId}.json`);
export async function instructionHistory(ctx: CrewFeatureContext, botId: string): Promise<InstructionVersion[]> {
  if (!/^[A-Za-z0-9-]{1,64}$/.test(botId)) return [];
  try { return JSON.parse(await readFile(historyPath(ctx, botId), "utf8")) as InstructionVersion[]; } catch { return []; }
}
/** Saves a snapshot when the bot differs from its newest one. */
export async function snapshot(ctx: CrewFeatureContext, bot: CrewBot): Promise<boolean> {
  const rows = await instructionHistory(ctx, bot.id);
  const newest = rows[0];
  const now: InstructionVersion = { at: new Date().toISOString(), name: bot.name, role: bot.role, personality: bot.personality, model: bot.model };
  if (newest && newest.name === now.name && newest.role === now.role && newest.personality === now.personality && newest.model === now.model) return false;
  await writeTextAtomic(historyPath(ctx, bot.id), JSON.stringify([now, ...rows].slice(0, HISTORY_MAX)));
  return true;
}

/** Which fields a snapshot changed from the one before it, for the history row. */
export function changedFields(version: InstructionVersion, previous: InstructionVersion | undefined): string[] {
  if (!previous) return [];
  return ([["personality", "instructions"], ["name", "name"], ["role", "role"], ["model", "model"]] as const).flatMap(([key, label]) => (version[key] !== previous[key] ? [label] : []));
}
