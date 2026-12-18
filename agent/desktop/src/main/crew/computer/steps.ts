import { randomUUID } from "node:crypto";

/** The computer actions a saved routine may repeat. Looking (screenshots) is never saved: replay looks again itself. */
export const REPLAYABLE_TOOLS = ["computer_click", "computer_move", "computer_drag", "computer_scroll", "computer_type", "computer_key", "computer_open_app", "computer_open_url", "computer_wait"] as const;
export type ReplayableTool = typeof REPLAYABLE_TOOLS[number];

export interface SavedStep { tool: ReplayableTool; args: Record<string, unknown> }
/** A named routine of computer steps a bot took once, to run again without the model. */
export interface SavedSteps {
  id: string; name: string; botId: string; createdAt: number; steps: SavedStep[]; runs: number; lastRunAt: number | null;
  /** The person's request these steps did, as a key (`requestKey`): the same request later repeats them. */
  request?: string;
}

/** A request as a key: lowercase words without punctuation, so "Send the report." and "send the report" match. */
export function requestKey(text: unknown): string | undefined {
  if (typeof text !== "string") return undefined;
  const key = text.toLowerCase().normalize("NFKC").replace(/[^\p{L}\p{N}\s]+/gu, " ").replace(/\s+/g, " ").trim().slice(0, 300);
  return key.length >= 3 ? key : undefined;
}

const MAX_STEPS = 60;
const MAX_ROUTINES = 100;
const MAX_ARGS = 4000;

/**
 * Checks what the renderer offers to save: only replayable tools that succeeded, each with small
 * plain arguments. Failed steps and looks are dropped (the save rules); nothing else gets in.
 */
export function cleanSteps(raw: unknown): SavedStep[] {
  if (!Array.isArray(raw)) throw new Error("Choose the steps to save.");
  const steps: SavedStep[] = [];
  for (const entry of raw) {
    if (!entry || typeof entry !== "object") continue;
    const { tool, args, failed } = entry as { tool?: unknown; args?: unknown; failed?: unknown };
    if (failed === true || typeof tool !== "string" || !(REPLAYABLE_TOOLS as readonly string[]).includes(tool)) continue;
    if (!args || typeof args !== "object" || Array.isArray(args) || JSON.stringify(args).length > MAX_ARGS) continue;
    steps.push({ tool: tool as ReplayableTool, args: structuredClone(args as Record<string, unknown>) });
  }
  if (!steps.length) throw new Error("This turn has no computer steps to repeat.");
  if (steps.length > MAX_STEPS) throw new Error(`A routine holds at most ${MAX_STEPS} steps.`);
  return steps;
}

export function cleanName(raw: unknown): string {
  const name = typeof raw === "string" ? raw.trim().replace(/\s+/g, " ") : "";
  if (!name || name.length > 60) throw new Error("Give the steps a name of up to 60 characters.");
  return name;
}

/** The saved routines, one list for the app. */
export class StepsStore {
  constructor(private readonly read: () => Promise<SavedSteps[]>, private readonly write: (list: SavedSteps[]) => Promise<void>) {}
  async list(botId?: string): Promise<SavedSteps[]> {
    const list = await this.read();
    return botId ? list.filter((entry) => entry.botId === botId) : list;
  }
  async save(botId: string, name: unknown, steps: unknown, request?: unknown): Promise<SavedSteps> {
    const list = await this.read();
    if (list.length >= MAX_ROUTINES) throw new Error("Delete a saved routine first.");
    const key = requestKey(request);
    const entry: SavedSteps = { id: randomUUID(), name: cleanName(name), botId, createdAt: Date.now(), steps: cleanSteps(steps), runs: 0, lastRunAt: null, ...(key ? { request: key } : {}) };
    // One recipe per request: saving the same request again replaces the older steps.
    await this.write([...list.filter((item) => !(key && item.botId === botId && item.request === key)), entry]);
    return entry;
  }
  /** The bot's saved steps for this exact request, if any. */
  async match(botId: string, prompt: unknown): Promise<SavedSteps | undefined> {
    const key = requestKey(prompt);
    return key ? (await this.list(botId)).find((item) => item.request === key) : undefined;
  }
  async rename(id: unknown, name: unknown): Promise<void> {
    const list = await this.read();
    const entry = list.find((item) => item.id === id);
    if (!entry) throw new Error("These steps are no longer saved.");
    entry.name = cleanName(name);
    await this.write(list);
  }
  async remove(id: unknown): Promise<void> { await this.write((await this.read()).filter((item) => item.id !== id)); }
  async find(botId: string, idOrName: unknown): Promise<SavedSteps> {
    const list = await this.list(botId);
    const entry = list.find((item) => item.id === idOrName) ?? list.find((item) => typeof idOrName === "string" && item.name.toLowerCase() === idOrName.trim().toLowerCase());
    if (!entry) throw new Error(`No saved steps named "${String(idOrName)}". Saved: ${list.map((item) => item.name).join(", ") || "none"}.`);
    return entry;
  }
  async ran(id: string): Promise<void> {
    const list = await this.read();
    const entry = list.find((item) => item.id === id);
    if (!entry) return;
    entry.runs += 1;
    entry.lastRunAt = Date.now();
    await this.write(list);
  }
}
