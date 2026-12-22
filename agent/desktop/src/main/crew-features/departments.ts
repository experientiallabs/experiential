import { randomUUID } from "node:crypto";
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { crewColors, type CrewColor } from "../../shared.js";
import { APPROVAL_LEVELS } from "../../crew-chat-cards-types.js";
import { byteLength, pausedBotIds, DEPARTMENTS_FEATURE, MAX_DEPARTMENT_INSTRUCTIONS, MAX_DEPARTMENT_NAME, MAX_DEPARTMENTS, type Department, type DepartmentDefaults, type DepartmentsApi } from "../../crew-departments.js";
import { defineCrewFeature, type CrewFeatureContext } from "./types.js";
import { handOffTool, readCoordination, readHandOffs, settleHandOff, writeCoordination } from "./departments-coordination.js";
import { chiefTeamOf, openGroup, syncGroups } from "./departments-groups.js";
import { loadAllMemory, memoryHandlers, memoryInstructions, memoryTool } from "./departments-memory.js";

const FILE = "departments.json";
const ID = /^[a-f\d]{8}-[a-f\d]{4}-[a-f\d]{4}-[a-f\d]{4}-[a-f\d]{12}$/;
interface Saved { version: 1; departments: Department[] }
/** The latest departments per context, for `instructions`, which runs synchronously; every saved change refreshes it. */
const cached = new WeakMap<CrewFeatureContext, Department[]>();

function isDepartment(value: unknown): value is Department {
  const entry = value as Department;
  return !!entry && typeof entry === "object" && typeof entry.id === "string" && typeof entry.name === "string"
    && Array.isArray(entry.botIds) && entry.botIds.every((id) => typeof id === "string")
    && (entry.chiefId === null || typeof entry.chiefId === "string") && typeof entry.instructions === "string"
    && (entry.alsoLedBy === undefined || (Array.isArray(entry.alsoLedBy) && entry.alsoLedBy.every((id) => typeof id === "string")))
    && (entry.color === null || crewColors.includes(entry.color)) && Number.isFinite(entry.order)
    && !!entry.defaults && typeof entry.defaults === "object";
}

/** Reads a departments file's list; a missing file is no departments, a damaged one is an error. */
function parse(saved: unknown): Department[] {
  if (saved === null) return [];
  const list = (saved as Partial<Saved>)?.departments;
  if (!Array.isArray(list) || !list.every(isDepartment)) throw new Error("The departments file is damaged. Move it aside to start again.");
  return [...list].sort((a, b) => a.order - b.order);
}

/** The departments saved under a Crew data folder (`<crewRoot>/departments/departments.json`), in order; [] when none. */
export async function readDepartmentsFile(crewRoot: string): Promise<Department[]> {
  try { return parse(JSON.parse(await readFile(join(crewRoot, DEPARTMENTS_FEATURE, FILE), "utf8"))); }
  catch (error) { if ((error as NodeJS.ErrnoException).code === "ENOENT") return []; throw error; }
}

const fold = (name: string) => name.normalize("NFKC").trim().toLocaleLowerCase();

function checkedName(value: unknown, others: readonly Department[]): string {
  if (typeof value !== "string" || !value.trim() || value.trim().length > MAX_DEPARTMENT_NAME || value.includes("\0")) {
    throw new Error(`A department name has between 1 and ${MAX_DEPARTMENT_NAME} characters.`);
  }
  const name = value.trim();
  if (others.some((entry) => fold(entry.name) === fold(name))) throw new Error("A department with that name already exists. Move bots into it from its menu instead.");
  if (["general", "everyone", "all", "here"].includes(fold(name))) throw new Error(`"${name}" is reserved. Choose another name.`);
  return name;
}

/** Departments keep only bots that exist, each in one department, and a chief that is one of its bots. */
function normalize(list: Department[], botIds: ReadonlySet<string>): Department[] {
  const seen = new Set<string>();
  return list.map((entry, index) => {
    const ids = entry.botIds.filter((id) => botIds.has(id) && !seen.has(id));
    for (const id of ids) seen.add(id);
    const leads = [...new Set(entry.alsoLedBy ?? [])].filter((id) => botIds.has(id) && !ids.includes(id));
    const { alsoLedBy: _, ...rest } = entry;
    return { ...rest, botIds: ids, chiefId: entry.chiefId && ids.includes(entry.chiefId) ? entry.chiefId : null, order: index, ...leads.length ? { alsoLedBy: leads } : {} };
  });
}

/** One department store per feature context: reads, then serialized whole-file writes. */
function store(ctx: CrewFeatureContext) {
  let writing: Promise<unknown> = Promise.resolve();
  const read = async () => parse(await ctx.readJson<unknown>(FILE, null));
  const botIds = () => new Set(ctx.roster().bots.map((bot) => bot.id));
  function change<T>(action: (list: Department[]) => { list: Department[]; result: T } | Promise<{ list: Department[]; result: T }>): Promise<T> {
    const next = writing.then(async () => {
      const { list, result } = await action(normalize(await read(), botIds()));
      const saved = normalize(list, botIds());
      await ctx.writeJson(FILE, { version: 1, departments: saved } satisfies Saved);
      cached.set(ctx, saved);
      ctx.emit("changed");
      // Auto group chats follow their departments; a failure there never undoes the change.
      void syncGroups(ctx, saved).catch(() => {});
      return result;
    });
    writing = next.catch(() => {});
    return next;
  }
  return { read: async () => normalize(await read(), botIds()), change };
}
type Store = ReturnType<typeof store>;
const stores = new WeakMap<CrewFeatureContext, Store>();
const of = (ctx: CrewFeatureContext) => stores.get(ctx) ?? (stores.set(ctx, store(ctx)), stores.get(ctx)!);

function find(list: Department[], id: unknown): Department {
  const entry = typeof id === "string" ? list.find((item) => item.id === id) : undefined;
  if (!entry) throw new Error("This department no longer exists.");
  return entry;
}
function checkedBots(ctx: CrewFeatureContext, value: unknown): string[] {
  if (!Array.isArray(value) || value.length > 200 || !value.every((id) => typeof id === "string" && ID.test(id))) throw new Error("Choose bots from your crew.");
  const known = new Set(ctx.roster().bots.map((bot) => bot.id));
  const missing = value.find((id) => !known.has(id));
  if (missing) throw new Error("One of these bots no longer exists.");
  return [...new Set(value as string[])];
}
/** Each department with `ids` taken out. */
const without = (list: Department[], ids: readonly string[]) => list.map((entry) => ({ ...entry, botIds: entry.botIds.filter((id) => !ids.includes(id)) }));
/** Replaces one department, returning it as saved. */
function update(ctx: CrewFeatureContext, id: unknown, edit: (entry: Department, list: Department[]) => Department): Promise<Department> {
  return of(ctx).change((list) => {
    const current = find(list, id);
    const next = edit(structuredClone(current), list);
    return { list: list.map((entry) => entry.id === current.id ? next : entry), result: next };
  }).then(async (saved) => find(await of(ctx).read(), saved.id));
}

export const departments = defineCrewFeature<DepartmentsApi>({
  id: DEPARTMENTS_FEATURE,
  title: "Departments",
  handlers: {
    list: (ctx) => of(ctx).read(),
    create: (ctx, name, ids) => of(ctx).change((list) => {
      if (list.length >= MAX_DEPARTMENTS) throw new Error(`Crew keeps at most ${MAX_DEPARTMENTS} departments.`);
      const moving = ids === undefined ? [] : checkedBots(ctx, ids);
      const entry: Department = { id: randomUUID(), name: checkedName(name, list), color: null, chiefId: null, botIds: moving, instructions: "", defaults: {}, order: list.length };
      return { list: [...without(list, moving), entry], result: entry };
    }),
    rename: (ctx, id, name) => update(ctx, id, (entry, list) => ({ ...entry, name: checkedName(name, list.filter((item) => item.id !== entry.id)) })),
    remove: (ctx, id) => of(ctx).change((list) => ({ list: list.filter((entry) => entry.id !== find(list, id).id), result: undefined })),
    setColor: (ctx, id, color) => update(ctx, id, (entry) => {
      if (color !== null && !crewColors.includes(color as CrewColor)) throw new Error("Choose one of the colors.");
      return { ...entry, color: color as CrewColor | null };
    }),
    moveBots: (ctx, id, ids) => of(ctx).change((list) => {
      const target = find(list, id), moving = checkedBots(ctx, ids);
      return { list: without(list, moving).map((entry) => entry.id === target.id ? { ...entry, botIds: [...entry.botIds, ...moving] } : entry), result: null };
    }).then(() => of(ctx).read()),
    setBots: (ctx, id, ids) => of(ctx).change((list) => {
      const target = find(list, id), members = checkedBots(ctx, ids);
      return { list: without(list, members).map((entry) => entry.id === target.id ? { ...entry, botIds: members } : entry), result: null };
    }).then(() => of(ctx).read()),
    release: (ctx, ids) => of(ctx).change((list) => ({ list: without(list, checkedBots(ctx, ids)), result: null })).then(() => of(ctx).read()),
    setChief: (ctx, id, botId) => update(ctx, id, (entry) => {
      if (botId !== null && (typeof botId !== "string" || !entry.botIds.includes(botId))) throw new Error("The department chief must be one of the department's bots.");
      return { ...entry, chiefId: botId as string | null };
    }),
    setAlsoLeads: (ctx, botId, ids) => of(ctx).change((list) => {
      const [bot] = checkedBots(ctx, [botId]);
      if (!Array.isArray(ids) || !ids.every((id) => typeof id === "string")) throw new Error("Choose departments.");
      const chosen = new Set(ids.map((id) => find(list, id).id));
      return { list: list.map((entry) => {
        const others = (entry.alsoLedBy ?? []).filter((id) => id !== bot);
        // A bot is in charge of its own department as its chief, never "also".
        const leads = chosen.has(entry.id) && !entry.botIds.includes(bot!) ? [...others, bot!] : others;
        return { ...entry, alsoLedBy: leads };
      }), result: null };
    }).then(() => of(ctx).read()),
    setInstructions: (ctx, id, text) => update(ctx, id, (entry) => {
      if (typeof text !== "string" || text.includes("\0")) throw new Error("Invalid instructions.");
      if (byteLength(text) > MAX_DEPARTMENT_INSTRUCTIONS) throw new Error(`Shared instructions are capped at ${MAX_DEPARTMENT_INSTRUCTIONS.toLocaleString()} bytes.`);
      return { ...entry, instructions: text.trim(), instructionsSavedAt: Date.now() };
    }),
    setDefaults: (ctx, id, value) => update(ctx, id, (entry) => {
      const defaults = (value ?? {}) as DepartmentDefaults;
      const model = typeof defaults.model === "string" && defaults.model.trim() ? defaults.model.trim().slice(0, 512) : undefined;
      if (defaults.instructions !== undefined && (typeof defaults.instructions !== "string" || defaults.instructions.length > 4000)) throw new Error("Default instructions are at most 4,000 characters.");
      const instructions = defaults.instructions?.trim() || undefined;
      if (defaults.approval !== undefined && !APPROVAL_LEVELS.includes(defaults.approval)) throw new Error("Choose when new bots ask before acting.");
      const connectors = defaults.connectors;
      if (connectors !== undefined && (!Array.isArray(connectors) || connectors.length > 50 || !connectors.every((key) => typeof key === "string" && /^[\w.-]{1,80}(\/[\w.-]{1,120})?$/.test(key)))) throw new Error("Unknown connector.");
      return { ...entry, defaults: { ...(model ? { model } : {}), ...(instructions ? { instructions } : {}), ...(defaults.approval ? { approval: defaults.approval } : {}),
        ...(connectors?.length ? { connectors: [...new Set(connectors)] } : {}) } };
    }),
    reorder: (ctx, ids) => of(ctx).change((list) => {
      if (!Array.isArray(ids) || ids.length !== list.length || !list.every((entry) => ids.includes(entry.id))) throw new Error("The departments changed. Try again.");
      return { list: (ids as string[]).map((id) => find(list, id)), result: null };
    }).then(() => of(ctx).read()),
    arrange: (ctx, id, ids) => update(ctx, id, (entry) => {
      if (!Array.isArray(ids) || ids.length !== entry.botIds.length || !entry.botIds.every((bot) => ids.includes(bot))) throw new Error("The department's bots changed. Try again.");
      return { ...entry, botIds: [...ids as string[]] };
    }),
    setPosition: (ctx, id, position) => update(ctx, id, (entry) => {
      const { x, y } = (position ?? {}) as { x?: unknown; y?: unknown };
      if (typeof x !== "number" || typeof y !== "number" || !Number.isFinite(x) || !Number.isFinite(y) || Math.abs(x) > 1e5 || Math.abs(y) > 1e5) throw new Error("Invalid position.");
      return { ...entry, position: { x: Math.round(x), y: Math.round(y) } };
    }),
    setPaused: (ctx, id, paused) => update(ctx, id, (entry) => {
      if (typeof paused !== "boolean") throw new Error("Choose pause or resume.");
      return { ...entry, paused };
    }),
    paused: async (ctx) => [...pausedBotIds(await of(ctx).read())],
    coordination: (ctx) => readCoordination(ctx),
    setCoordination: async (ctx, value) => {
      const saved = await writeCoordination(ctx, value, await of(ctx).read());
      ctx.emit("changed");
      return saved;
    },
    handOffs: (ctx) => readHandOffs(ctx),
    openGroup: async (ctx, key) => {
      if (typeof key !== "string") throw new Error("Choose a department.");
      return openGroup(ctx, key, await of(ctx).read());
    },
    memory: async (ctx, id) => memoryHandlers.memory(ctx, find(await of(ctx).read(), id).id),
    addMemory: async (ctx, id, draft) => memoryHandlers.addMemory(ctx, find(await of(ctx).read(), id).id, draft),
    editMemory: async (ctx, id, entry, draft, seen) => memoryHandlers.editMemory(ctx, find(await of(ctx).read(), id).id, entry, draft, seen),
    removeMemory: async (ctx, id, entry) => memoryHandlers.removeMemory(ctx, find(await of(ctx).read(), id).id, entry),
    pinMemory: async (ctx, id, entry, pinned) => memoryHandlers.pinMemory(ctx, find(await of(ctx).read(), id).id, entry, pinned),
    acceptMemory: async (ctx, id, entry) => memoryHandlers.acceptMemory(ctx, find(await of(ctx).read(), id).id, entry),
    skipMemory: async (ctx, id, entry) => memoryHandlers.skipMemory(ctx, find(await of(ctx).read(), id).id, entry),
    restoreMemory: async (ctx, id, entry, version) => memoryHandlers.restoreMemory(ctx, find(await of(ctx).read(), id).id, entry, version),
    send: async (ctx, ids, prompt) => {
      const targets = checkedBots(ctx, ids);
      if (typeof prompt !== "string" || !prompt.trim()) throw new Error("Write a message first.");
      if (!targets.length) throw new Error("Tag a bot with @, a department, or @everyone.");
      // One after another: each start waits for a run slot in the app's own queue.
      const paused = pausedBotIds(await of(ctx).read());
      const names = ctx.roster().bots.filter((bot) => targets.includes(bot.id) && paused.has(bot.id)).map((bot) => bot.name);
      if (names.length) throw new Error(`${names.join(", ")} ${names.length === 1 ? "is" : "are"} paused with ${names.length === 1 ? "its" : "their"} department. Resume the department to send work.`);
      for (const id of targets) await ctx.send({ kind: "bot", id }, prompt.trim());
      return targets.length;
    },
  },
  // With departments, the crew's Chief of Staff reaches each one through its chief (else its first
  // bot), plus the bots of its own department and the bots in none (N-910).
  chiefTeam: (chief, bots, ctx) => chiefTeamOf(chief, bots, cached.get(ctx) ?? []),
  instructions: (plan, ctx) => {
    const list = cached.get(ctx) ?? [];
    const entry = list.find((item) => item.botIds.includes(plan.speaker.id));
    // Departments this bot is also in charge of (N-910): it coordinates their bots too.
    const led = list.filter((item) => item.alsoLedBy?.includes(plan.speaker.id));
    const names = (item: Department) => ctx.roster().bots.filter((bot) => item.botIds.includes(bot.id)).map((bot) => bot.name).join(", ") || "no bots yet";
    const alsoLines = led.map((item) => `You are also in charge of the ${item.name} department (${names(item)}): you may hand its bots work and combine their results.`);
    if (!entry) return alsoLines.length ? alsoLines.join("\n") : undefined;
    return [...alsoLines,
      entry.chiefId === plan.speaker.id ? `You are the chief of the ${entry.name} department: you coordinate its bots and combine their work into one answer.` : `You belong to the ${entry.name} department.`,
      ...(entry.instructions ? ["", `Shared instructions for the ${entry.name} department:`, entry.instructions] : []),
      ...[memoryInstructions(entry)].filter((text): text is string => !!text).flatMap((text) => ["", text]),
    ].join("\n");
  },
  tools: (plan, ctx) => {
    const home = cached.get(ctx)?.find((item) => item.botIds.includes(plan.speaker.id));
    return [handOffTool(plan, ctx, () => of(ctx).read()), ...(home ? [memoryTool(plan, ctx, home)] : [])];
  },
  onRunEnd: (run, ctx) => settleHandOff(ctx, run.runId, run.status),
  onReady: async (ctx) => { cached.set(ctx, await of(ctx).read()); await loadAllMemory(ctx, cached.get(ctx)!); },
  // A paused department's bots take no new work in their own chats; channels skip them through the rooms engine.
  onRunStart: async (run, ctx) => {
    if (run.chat.kind !== "bot" || !pausedBotIds(cached.get(ctx) ?? []).has(run.chat.id)) return;
    await ctx.stop(run.conversationId);
    ctx.emit("paused", { botId: run.chat.id });
  },
  onRemoved: async (kind, record, ctx) => {
    if (kind !== "bot") return;
    await of(ctx).change((list) => ({ list: without(list, [record.id]), result: null }));
  },
});
