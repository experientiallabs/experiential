/**
 * Departments in Crew (the `departments` feature): named groups of bots with a Chief of Staff,
 * shared instructions and defaults for new bots, drawn as tiles on the team map. Types shared by
 * the host module and the renderer.
 */
import type { CrewBot, CrewColor } from "./crew-types.js";
import type { ApprovalLevel } from "./crew-chat-cards-types.js";

export const DEPARTMENTS_FEATURE = "departments";
export const MAX_DEPARTMENT_NAME = 60;
/** Shared instructions are capped in bytes (UTF-8), as they are read at the start of every turn. */
export const MAX_DEPARTMENT_INSTRUCTIONS = 24_000;
export const MAX_DEPARTMENTS = 40;

/**
 * Defaults a new bot made from a department starts with, on top of the app's new bot defaults: its
 * model and instructions, its approval level, and the connected apps (`<app>/<account>` keys) it may use.
 */
export interface DepartmentDefaults { model?: string; instructions?: string; approval?: ApprovalLevel; connectors?: string[] }
/** A named group of bots. A bot belongs to at most one department. */
export interface Department {
  id: string;
  name: string;
  color: CrewColor | null;
  /** The department's Chief of Staff: one of its bots, or nobody. */
  chiefId: string | null;
  /** Bots of other departments that are also in charge of this one: they may hand its bots work. */
  alsoLedBy?: string[];
  botIds: string[];
  /** Read by every bot of the department at the start of each turn. */
  instructions: string;
  defaults: DepartmentDefaults;
  /** Sidebar and map order, ascending. */
  order: number;
  /** Where its tile sits on the team map, in map units; placed automatically when absent. */
  position?: { x: number; y: number };
  /** When the shared instructions were last saved. */
  instructionsSavedAt?: number;
  /** A paused department's bots take no new work until it is resumed. */
  paused?: boolean;
}

/**
 * How bots hand work to bots of other departments: `all` any bot to any bot; `chiefs` inside a
 * department freely, across departments Chief to Chief; `chief-coordinates` only to and from a
 * Chief, who gives the work out; `none` each department on its own.
 */
export const COORDINATION_MODES = ["none", "chiefs", "all", "chief-coordinates"] as const;
export interface Coordination {
  mode: typeof COORDINATION_MODES[number];
  /** Department pairs that may coordinate; empty means every pair. */
  links: [string, string][];
}
/** One task a bot handed another through `hand_off`. */
export interface HandOff {
  id: string;
  fromId: string;
  toId: string;
  task: string;
  at: number;
  state: "working" | "done" | "failed";
  runId?: string;
  endedAt?: number;
}

/** A department as a template another crew can be made from: no ids, conversations or chats. */
export interface DepartmentTemplate {
  kind: "crew-department-template";
  version: 1;
  name: string;
  color: CrewColor | null;
  instructions: string;
  defaults: DepartmentDefaults;
  /** The bots' profiles, in the department's order; `chief` marks its Chief of Staff. */
  bots: { name: string; role: string; personality: string; model: string; color: CrewColor; chief: boolean }[];
}

/** The template of a department and its bots. */
export function departmentTemplate(department: Department, bots: readonly CrewBot[]): DepartmentTemplate {
  return {
    kind: "crew-department-template", version: 1, name: department.name, color: department.color, instructions: department.instructions, defaults: { ...department.defaults },
    bots: department.botIds.flatMap((id) => bots.filter((bot) => bot.id === id)).map((bot) => ({
      name: bot.name, role: bot.role, personality: bot.personality, model: bot.model, color: bot.color, chief: bot.id === department.chiefId,
    })),
  };
}

/** What a department remembers: facts every bot of it shares. */
export const MEMORY_KINDS = ["people", "places", "decisions", "terms"] as const;
export type MemoryKind = typeof MEMORY_KINDS[number];
export const MEMORY_LIMITS = { name: 120, detail: 600, aliases: 8, versions: 50, entries: 400 } as const;
/** Accepted entries load into each turn up to this many bytes, pinned first; the rest stay searchable. */
export const MEMORY_LOAD_BYTES = 6000;
export interface MemoryDraft { kind: MemoryKind; name: string; detail: string; aliases?: string[] }
export interface MemoryEntry extends Required<MemoryDraft> {
  id: string;
  pinned: boolean;
  /** `pending`: a bot proposed it and it waits for the user's review. */
  status: "accepted" | "pending";
  /** A pending proposal to forget an accepted entry (its id). */
  forgets?: string;
  /** "user" or the proposing bot's id. */
  from: string;
  /** What the bot read that made it propose this. */
  quote?: string;
  createdAt: number;
  updatedAt: number;
  /** Earlier texts, newest last. */
  versions: { name: string; detail: string; aliases: string[]; at: number; by: string }[];
}
/** One line per entry as the bots read it. */
export function memoryLine(entry: MemoryEntry): string {
  return `- [${entry.kind}] ${entry.name}${entry.aliases.length ? ` (also ${entry.aliases.join(", ")})` : ""}: ${entry.detail}`;
}
/** The accepted entries that load into a turn: pinned first, then newest, within the byte budget. */
export function loadedMemory(entries: readonly MemoryEntry[]): { lines: string[]; loaded: number; total: number } {
  const accepted = entries.filter((entry) => entry.status === "accepted")
    .sort((a, b) => Number(b.pinned) - Number(a.pinned) || b.updatedAt - a.updatedAt);
  const lines: string[] = [];
  let budget = MEMORY_LOAD_BYTES;
  for (const entry of accepted) {
    const line = memoryLine(entry), size = byteLength(line) + 1;
    if (size > budget) continue;
    budget -= size;
    lines.push(line);
  }
  return { lines, loaded: lines.length, total: accepted.length };
}

/** The bots of every paused department. */
export function pausedBotIds(departments: readonly Department[]): Set<string> {
  return new Set(departments.filter((entry) => entry.paused).flatMap((entry) => entry.botIds));
}

/** The departments feature's renderer-facing actions (`crewFeature<DepartmentsApi>("departments")`). */
export interface DepartmentsApi {
  list(): Promise<Department[]>;
  /** A new department; `botIds` move into it from wherever they were. */
  create(name: string, botIds?: string[]): Promise<Department>;
  rename(id: string, name: string): Promise<Department>;
  /** Deletes the department; its bots stay, outside any department. */
  remove(id: string): Promise<void>;
  setColor(id: string, color: CrewColor | null): Promise<Department>;
  /** Moves bots into a department, out of any other. */
  moveBots(id: string, botIds: string[]): Promise<Department[]>;
  /** Makes these the department's exact bots; bots left out belong to no department. */
  setBots(id: string, botIds: string[]): Promise<Department[]>;
  /** Takes bots out of their departments. */
  release(botIds: string[]): Promise<Department[]>;
  setChief(id: string, botId: string | null): Promise<Department>;
  /** The other departments `botId` is also in charge of, exactly these. */
  setAlsoLeads(botId: string, departmentIds: string[]): Promise<Department[]>;
  setInstructions(id: string, text: string): Promise<Department>;
  setDefaults(id: string, defaults: DepartmentDefaults): Promise<Department>;
  /** The departments in this order (sidebar and map). */
  reorder(ids: string[]): Promise<Department[]>;
  /** Arranges bots within a department (visual order only). */
  arrange(id: string, botIds: string[]): Promise<Department>;
  setPosition(id: string, position: { x: number; y: number }): Promise<Department>;
  /** Pauses or resumes every bot of the department. */
  setPaused(id: string, paused: boolean): Promise<Department>;
  /** The ids of bots whose department is paused. */
  paused(): Promise<string[]>;
  coordination(): Promise<Coordination>;
  setCoordination(value: Coordination): Promise<Coordination>;
  /** The latest hand-offs between bots, oldest first (at most 200). */
  handOffs(): Promise<HandOff[]>;
  /** Opens (creating or updating) an auto group chat: "everyone", or a department id. `left`: bots that did not fit. */
  openGroup(key: string): Promise<{ channelId: string; left: number }>;
  memory(id: string): Promise<MemoryEntry[]>;
  addMemory(id: string, draft: MemoryDraft): Promise<MemoryEntry[]>;
  /** Changes an entry; `seen` is the updatedAt the user edited, refused when it changed meanwhile. */
  editMemory(id: string, entryId: string, draft: MemoryDraft, seen: number): Promise<MemoryEntry[]>;
  removeMemory(id: string, entryId: string): Promise<MemoryEntry[]>;
  pinMemory(id: string, entryId: string, pinned: boolean): Promise<MemoryEntry[]>;
  /** Remembers a pending proposal (or forgets what it proposes to forget). */
  acceptMemory(id: string, entryId: string): Promise<MemoryEntry[]>;
  skipMemory(id: string, entryId: string): Promise<MemoryEntry[]>;
  restoreMemory(id: string, entryId: string, version: number): Promise<MemoryEntry[]>;
  /** Sends one message to each bot's own chat, as if the user typed it there. */
  send(botIds: string[], prompt: string): Promise<number>;
}

/** UTF-8 byte length, the unit the shared instructions cap uses. */
export function byteLength(text: string): number { return new TextEncoder().encode(text).length; }

/** Where a department's team files live: `departments/<name>`, the name made safe for a folder. */
export function departmentFolderPath(name: string): string {
  const safe = name.replace(/[/\\\0]/g, "-").replace(/^\.+/, "").trim().slice(0, 80) || "department";
  return `departments/${safe}`;
}
