import { randomUUID } from "node:crypto";
import { loadedMemory, MEMORY_KINDS, MEMORY_LIMITS, type Department, type MemoryDraft, type MemoryEntry } from "../../crew-departments.js";
import type { CrewFeatureContext, CrewRunPlan, CrewTool } from "./types.js";
import { shorten } from "./memory-entries.js";

/**
 * Where department memory lives. The default keeps one file per department in the feature's
 * folder; a knowledge feature can install its own store with `setDepartmentMemoryStore`.
 */
export interface DepartmentMemoryStore {
  read(departmentId: string): Promise<MemoryEntry[]>;
  write(departmentId: string, entries: MemoryEntry[]): Promise<void>;
  remove(departmentId: string): Promise<void>;
}
export function fileMemoryStore(ctx: CrewFeatureContext): DepartmentMemoryStore {
  const file = (id: string) => `memory-${id}.json`;
  return {
    read: async (id) => { const saved = await ctx.readJson<unknown>(file(id), []); return Array.isArray(saved) ? saved as MemoryEntry[] : []; },
    write: (id, entries) => ctx.writeJson(file(id), entries),
    remove: (id) => ctx.writeJson(file(id), []),
  };
}
let factory: (ctx: CrewFeatureContext) => DepartmentMemoryStore = fileMemoryStore;
/** Swaps where department memory is kept (for a knowledge feature). */
export function setDepartmentMemoryStore(make: (ctx: CrewFeatureContext) => DepartmentMemoryStore): void { factory = make; stores = new WeakMap(); }
let stores = new WeakMap<CrewFeatureContext, DepartmentMemoryStore>();
const storeOf = (ctx: CrewFeatureContext) => stores.get(ctx) ?? (stores.set(ctx, factory(ctx)), stores.get(ctx)!);

/** The latest entries per department, for `instructions`, which runs synchronously. */
const loaded = new Map<string, MemoryEntry[]>();
let writing: Promise<unknown> = Promise.resolve();

function text(value: unknown, limit: number, label: string): string {
  if (typeof value !== "string" || !value.trim() || value.trim().length > limit || value.includes("\0")) throw new Error(`${label} has 1 to ${limit} characters.`);
  return value.trim();
}
/** Checks a draft from the renderer or a bot. */
export function checkedDraft(value: unknown): Required<MemoryDraft> {
  const draft = (value ?? {}) as Partial<MemoryDraft>;
  if (!MEMORY_KINDS.includes(draft.kind as MemoryDraft["kind"])) throw new Error("Choose People, Places, Decisions or Terms.");
  const aliases = draft.aliases === undefined ? [] : draft.aliases;
  if (!Array.isArray(aliases) || aliases.length > MEMORY_LIMITS.aliases) throw new Error(`An entry has at most ${MEMORY_LIMITS.aliases} other names.`);
  return {
    kind: draft.kind as MemoryDraft["kind"], name: text(draft.name, MEMORY_LIMITS.name, "A name"), detail: text(draft.detail, MEMORY_LIMITS.detail, "The detail"),
    aliases: [...new Set(aliases.map((alias) => text(alias, MEMORY_LIMITS.name, "Another name")))],
  };
}

/** Reads, edits and saves one department's entries, one change at a time. */
export function changeMemory(ctx: CrewFeatureContext, departmentId: string, edit: (entries: MemoryEntry[]) => MemoryEntry[]): Promise<MemoryEntry[]> {
  const next = writing.then(async () => {
    const entries = edit(await storeOf(ctx).read(departmentId));
    if (entries.length > MEMORY_LIMITS.entries) throw new Error(`A department remembers at most ${MEMORY_LIMITS.entries} entries. Remove some first.`);
    await storeOf(ctx).write(departmentId, entries);
    loaded.set(departmentId, entries);
    ctx.emit("memory", { departmentId });
    return entries;
  });
  writing = next.catch(() => {});
  return next;
}
export async function readMemory(ctx: CrewFeatureContext, departmentId: string): Promise<MemoryEntry[]> {
  const entries = await storeOf(ctx).read(departmentId);
  loaded.set(departmentId, entries);
  return entries;
}
export async function loadAllMemory(ctx: CrewFeatureContext, departments: readonly Department[]): Promise<void> {
  await Promise.all(departments.map((entry) => readMemory(ctx, entry.id)));
}

const find = (entries: MemoryEntry[], id: unknown) => {
  const entry = entries.find((item) => item.id === id);
  if (!entry) throw new Error("This entry no longer exists. It may have been removed meanwhile.");
  return entry;
};
/** The entry with a new text; the old one joins its versions. */
function revised(entry: MemoryEntry, draft: Required<MemoryDraft>, by: string): MemoryEntry {
  const versions = [...entry.versions, { name: entry.name, detail: entry.detail, aliases: entry.aliases, at: entry.updatedAt, by: entry.from }].slice(-MEMORY_LIMITS.versions);
  return { ...entry, ...draft, versions, from: by, updatedAt: Date.now() };
}
export function newEntry(draft: Required<MemoryDraft>, from: string, status: MemoryEntry["status"], extra: Partial<MemoryEntry> = {}): MemoryEntry {
  const now = Date.now();
  return { id: randomUUID(), ...draft, pinned: false, status, from, createdAt: now, updatedAt: now, versions: [], ...extra };
}

/** The renderer's memory actions, by department id. */
export const memoryHandlers = {
  memory: (ctx: CrewFeatureContext, id: string) => readMemory(ctx, id),
  addMemory: (ctx: CrewFeatureContext, id: string, draft: unknown) => changeMemory(ctx, id, (entries) => [...entries, newEntry(checkedDraft(draft), "user", "accepted")]),
  editMemory: (ctx: CrewFeatureContext, id: string, entryId: unknown, draft: unknown, seen: unknown) => changeMemory(ctx, id, (entries) => {
    const entry = find(entries, entryId);
    if (entry.updatedAt !== seen) throw new Error("This entry changed while you were editing it. Review it and edit again.");
    return entries.map((item) => item.id === entry.id ? revised(entry, checkedDraft(draft), "user") : item);
  }),
  removeMemory: (ctx: CrewFeatureContext, id: string, entryId: unknown) => changeMemory(ctx, id, (entries) => entries.filter((item) => item.id !== find(entries, entryId).id)),
  pinMemory: (ctx: CrewFeatureContext, id: string, entryId: unknown, pinned: unknown) => changeMemory(ctx, id, (entries) => {
    const entry = find(entries, entryId);
    return entries.map((item) => item.id === entry.id ? { ...item, pinned: pinned === true } : item);
  }),
  acceptMemory: (ctx: CrewFeatureContext, id: string, entryId: unknown) => changeMemory(ctx, id, (entries) => {
    const entry = find(entries, entryId);
    if (entry.forgets) return entries.filter((item) => item.id !== entry.id && item.id !== entry.forgets);
    return entries.map((item) => item.id === entry.id ? { ...item, status: "accepted", updatedAt: Date.now() } : item);
  }),
  skipMemory: (ctx: CrewFeatureContext, id: string, entryId: unknown) => changeMemory(ctx, id, (entries) => entries.filter((item) => item.id !== find(entries, entryId).id || item.status !== "pending")),
  restoreMemory: (ctx: CrewFeatureContext, id: string, entryId: unknown, version: unknown) => changeMemory(ctx, id, (entries) => {
    const entry = find(entries, entryId);
    const old = typeof version === "number" ? entry.versions[version] : undefined;
    if (!old) throw new Error("That version no longer exists.");
    return entries.map((item) => item.id === entry.id ? revised(entry, { kind: entry.kind, name: old.name, detail: old.detail, aliases: old.aliases }, "user") : item);
  }),
};

/** The department's memory a member reads before its turn. */
export function memoryInstructions(department: Department): string | undefined {
  const { lines, loaded: count, total } = loadedMemory(loaded.get(department.id) ?? []);
  if (!lines.length) return undefined;
  return [`What the ${department.name} department remembers${count < total ? ` (${count} of ${total} entries)` : ""}:`, ...lines].join("\n");
}

/** `propose_department_memory`: a bot proposes a fact for its department to remember, or to forget; the user reviews it. */
export function memoryTool(plan: CrewRunPlan, ctx: CrewFeatureContext, department: Department): CrewTool {
  return {
    name: "propose_department_memory", approval: "never",
    description: `Proposes a fact every bot of the ${department.name} department should know (a person, a place, a decision or a term), or proposes forgetting one. The user reviews it before it is remembered.`,
    parameters: {
      type: "object", required: ["kind", "name"],
      properties: {
        kind: { type: "string", enum: [...MEMORY_KINDS] },
        name: { type: "string", description: `At most ${MEMORY_LIMITS.name} characters.` },
        detail: { type: "string", description: `What every bot should know about it, at most ${MEMORY_LIMITS.detail} characters.` },
        aliases: { type: "array", items: { type: "string" }, maxItems: MEMORY_LIMITS.aliases },
        quote: { type: "string", description: "What you read that shows it, at most 240 characters." },
        forget: { type: "boolean", description: "Propose forgetting the entry of this name instead." },
      },
    },
    run: async (args) => {
      const quote = typeof args.quote === "string" ? shorten(args.quote.trim(), 240) : undefined;
      if (args.forget === true) {
        const name = text(args.name, MEMORY_LIMITS.name, "A name").toLowerCase();
        await changeMemory(ctx, department.id, (entries) => {
          const target = entries.find((entry) => entry.status === "accepted" && entry.name.toLowerCase() === name);
          if (!target) throw new Error(`The department remembers nothing named "${args.name}".`);
          return [...entries, newEntry({ kind: target.kind, name: target.name, detail: shorten(`Forget: ${target.detail}`, MEMORY_LIMITS.detail), aliases: [] }, plan.speaker.id, "pending", { forgets: target.id, ...(quote ? { quote } : {}) })];
        });
        return "Proposed forgetting it. The user reviews it first.";
      }
      const draft = checkedDraft({ kind: args.kind, name: args.name, detail: args.detail, aliases: args.aliases });
      await changeMemory(ctx, department.id, (entries) => [...entries, newEntry(draft, plan.speaker.id, "pending", quote ? { quote } : {})]);
      return `Proposed "${draft.name}" for the ${department.name} department to remember. The user reviews it first.`;
    },
  };
}
