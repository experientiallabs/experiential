/**
 * Departments in Crew (the `departments` feature): named groups of bots with a Chief of Staff,
 * shared instructions and defaults for new bots, drawn as tiles on the team map. Types shared by
 * the host module and the renderer.
 */
import type { CrewBot, CrewColor } from "./crew-types.js";

export const DEPARTMENTS_FEATURE = "departments";
export const MAX_DEPARTMENT_NAME = 60;
/** Shared instructions are capped in bytes (UTF-8), as they are read at the start of every turn. */
export const MAX_DEPARTMENT_INSTRUCTIONS = 24_000;
export const MAX_DEPARTMENTS = 40;

/** Defaults a new bot made from a department starts with. */
export interface DepartmentDefaults { model?: string; instructions?: string }
/** A named group of bots. A bot belongs to at most one department. */
export interface Department {
  id: string;
  name: string;
  color: CrewColor | null;
  /** The department's Chief of Staff: one of its bots, or nobody. */
  chiefId: string | null;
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
  /** Sends one message to each bot's own chat, as if the user typed it there. */
  send(botIds: string[], prompt: string): Promise<number>;
}

/** UTF-8 byte length, the unit the shared instructions cap uses. */
export function byteLength(text: string): number { return new TextEncoder().encode(text).length; }
