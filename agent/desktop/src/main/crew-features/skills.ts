import { randomUUID } from "node:crypto";
import type { CrewChat, SkillDraft } from "../../shared.js";
import { SkillsService, type BotSkills, type ChangeResult, type Snapshot } from "./skills-service.js";
import { checkDraft, checkName, normalizeName, scanWarnings, skillText } from "./skills-text.js";
import type { CrewFeatureContext, CrewRunPlan, CrewTool } from "./types.js";
import { defineCrewFeature } from "./types.js";

/**
 * Crew skills: each bot's own skills (its conversation's chat scope), the shared library (the app
 * scope, every bot), the bundled skills, and skills found on this computer. Bots may propose a
 * skill with `skill_propose`; it waits, off, until the person reviews and enables it.
 * Not to be confused with `main/skills.ts` (the app's libraries), reached here through `ctx.app.skills`.
 */

export interface SkillProposal {
  id: string;
  /** Where it lands when enabled: the proposing bot's own skills. */
  location: string;
  conversationId: string;
  botName: string;
  name: string;
  description: string;
  instructions: string;
  replaces: boolean;
  createdAt: number;
  status: "waiting" | "enabled" | "discarded";
}

export interface SkillsApi {
  bot(chat: CrewChat): Promise<BotSkills & { proposals: SkillProposal[]; proposalsAllowed: boolean }>;
  snapshot(rescan?: boolean): Promise<Snapshot>;
  read(key: string): Promise<{ files: { path: string; text: string }[]; warnings: string[]; text: string }>;
  create(location: string, draft: SkillDraft): Promise<ChangeResult>;
  saveFile(key: string, path: string, text: string | null): Promise<ChangeResult>;
  rename(key: string, name: string): Promise<ChangeResult>;
  remove(keys: string[]): Promise<ChangeResult>;
  transfer(keys: string[], to: string, mode: "copy" | "move"): Promise<ChangeResult>;
  duplicate(key: string): Promise<ChangeResult>;
  setOn(key: string, on: boolean, options?: { forLocation?: string; reviewed?: boolean }): Promise<ChangeResult>;
  assign(location: string, name: string, assigned: boolean): Promise<ChangeResult>;
  useOnAllBots(key: string): Promise<ChangeResult>;
  importText(location: string, text: string): Promise<ChangeResult>;
  importFolder(location: string): Promise<ChangeResult | null>;
  importFiles(location: string, files: { path: string; text: string | null; executable?: boolean }[]): Promise<ChangeResult>;
  link(path?: string): Promise<ChangeResult | null>;
  unlink(location: string): Promise<ChangeResult>;
  reveal(key: string): Promise<void>;
  undo(): Promise<ChangeResult>;
  proposal(id: string): Promise<(SkillProposal & { warnings: string[]; text: string }) | null>;
  decide(id: string, enable: boolean): Promise<ChangeResult>;
  settings(): Promise<{ proposalsAllowed: boolean }>;
  setSettings(settings: { proposalsAllowed: boolean }): Promise<{ proposalsAllowed: boolean }>;
}

const services = new WeakMap<CrewFeatureContext, SkillsService>();
export function serviceFor(ctx: CrewFeatureContext): SkillsService {
  let service = services.get(ctx);
  if (!service) { service = new SkillsService(ctx); services.set(ctx, service); }
  return service;
}

const MAX_PROPOSALS = 200;
type ProposalFile = { items: SkillProposal[] };
let proposalWrites: Promise<unknown> = Promise.resolve();
async function editProposals<T>(ctx: CrewFeatureContext, action: (items: SkillProposal[]) => T | Promise<T>): Promise<T> {
  const next = proposalWrites.then(async () => {
    const file = await ctx.readJson<ProposalFile>("proposals.json", { items: [] });
    const result = await action(file.items);
    await ctx.writeJson("proposals.json", { items: file.items.slice(-MAX_PROPOSALS) });
    return result;
  });
  proposalWrites = next.catch(() => {});
  return next;
}
const readProposals = async (ctx: CrewFeatureContext) => (await ctx.readJson<ProposalFile>("proposals.json", { items: [] })).items;

/** After a change, every open skills view rereads. */
async function changed<T>(ctx: CrewFeatureContext, work: Promise<T>): Promise<T> {
  const result = await work;
  ctx.emit("changed");
  return result;
}
const text = (value: unknown, label: string, max: number) => {
  if (typeof value !== "string" || !value.trim()) throw new Error(`Give the skill ${label}.`);
  if (value.length > max) throw new Error(`The skill's ${label} is longer than ${max} characters.`);
  return value.trim();
};

function proposeTool(plan: CrewRunPlan, ctx: CrewFeatureContext): CrewTool {
  return {
    name: "skill_propose",
    description: "Propose a reusable skill for yourself: a procedure you or the person found that works, written as instructions you would follow next time. It is saved OFF and is not loaded into any run until the person reviews and enables it; proposing a name you already have proposes a replacement. Use it only when the person asks you to remember how to do a kind of task, or after a procedure that clearly will repeat.",
    approval: "never",
    parameters: {
      type: "object",
      properties: {
        name: { type: "string", description: "Short lowercase name with hyphens, like weekly-report." },
        description: { type: "string", description: "One line: what the skill does and when to use it." },
        instructions: { type: "string", description: "The steps to follow, in Markdown." },
      },
      required: ["name", "description", "instructions"],
    },
    run: async (args) => {
      const service = serviceFor(ctx);
      const state = await service.store.load();
      if (!state.proposalsAllowed) throw new Error("Skill proposals are turned off in Settings. Tell the person instead.");
      const draft = checkDraft({ name: checkName(normalizeName(String(args.name ?? ""))), description: text(args.description, "a description", 1024), instructions: text(args.instructions, "instructions", 20_000) });
      const location = `bot:${plan.speaker.id}`;
      const place = service.store.writable(location);
      const replaces = (await service.store.entries(place)).has(draft.name);
      const proposal: SkillProposal = { id: randomUUID(), location, conversationId: plan.conversationId, botName: plan.speaker.name, ...draft, replaces, createdAt: Date.now(), status: "waiting" };
      await editProposals(ctx, (items) => {
        for (const item of items) if (item.status === "waiting" && item.location === location && item.name === draft.name) item.status = "discarded";
        items.push(proposal);
      });
      ctx.emit("changed");
      return `Proposed the skill "${draft.name}"${replaces ? " as a replacement for your current one" : ""}. It stays off and is not loaded until the person reviews and enables it. (proposal ${proposal.id})`;
    },
  };
}

function listTool(plan: CrewRunPlan, ctx: CrewFeatureContext): CrewTool {
  return {
    name: "skills_list",
    description: "List your skills: which are on (loaded into your runs), which are off, and skill proposals waiting for the person. Optional query filters by name or description.",
    approval: "never",
    readOnly: true,
    parameters: { type: "object", properties: { query: { type: "string", description: "Words to match, up to 300 characters." } } },
    run: async (args) => {
      const query = typeof args.query === "string" ? args.query.slice(0, 300).toLowerCase().split(/\s+/).filter(Boolean) : [];
      const matches = (entry: { name: string; description: string }) => query.every((word) => `${entry.name} ${entry.description}`.toLowerCase().includes(word));
      const skills = await serviceFor(ctx).botSkills({ kind: "bot", id: plan.speaker.id });
      const line = (entry: { name: string; description: string }) => `- ${entry.name}: ${entry.description}`;
      const sections = [
        ["On (your own)", skills.own.filter((entry) => entry.on && matches(entry))],
        ["On (shared library)", skills.library.filter((entry) => entry.on && matches(entry))],
        ["Off", [...skills.own, ...skills.library].filter((entry) => !entry.on && matches(entry))],
        ["Waiting for review", (await readProposals(ctx)).filter((entry) => entry.status === "waiting" && entry.location === `bot:${plan.speaker.id}` && matches(entry))],
      ] as const;
      const parts = sections.filter(([, entries]) => entries.length).map(([title, entries]) => `${title}:\n${entries.map(line).join("\n")}`);
      return parts.length ? parts.join("\n\n") : query.length ? "No skills match." : "You have no skills yet.";
    },
  };
}

export const skills = defineCrewFeature<SkillsApi>({
  id: "skills",
  title: "Skills",
  handlers: {
    bot: async (ctx, chat) => {
      const service = serviceFor(ctx);
      const result = await service.botSkills(chat as CrewChat);
      const location = `${(chat as CrewChat).kind}:${(chat as CrewChat).id}`;
      return { ...result, proposals: (await readProposals(ctx)).filter((entry) => entry.status === "waiting" && entry.location === location), proposalsAllowed: service.store.state.proposalsAllowed };
    },
    snapshot: (ctx, rescan) => serviceFor(ctx).snapshot(rescan === true),
    read: (ctx, key) => serviceFor(ctx).read(key),
    create: (ctx, location, draft) => changed(ctx, serviceFor(ctx).create(location, draft as SkillDraft)),
    saveFile: (ctx, key, path, value) => changed(ctx, serviceFor(ctx).saveFile(key, path, value)),
    rename: (ctx, key, name) => changed(ctx, serviceFor(ctx).rename(key, name)),
    remove: (ctx, keys) => changed(ctx, serviceFor(ctx).remove(keys)),
    transfer: (ctx, keys, to, mode) => changed(ctx, serviceFor(ctx).transfer(keys, to, mode)),
    duplicate: (ctx, key) => changed(ctx, serviceFor(ctx).duplicate(key)),
    setOn: (ctx, key, on, options) => changed(ctx, serviceFor(ctx).setOn(key, on, (options ?? {}) as { forLocation?: unknown; reviewed?: unknown })),
    assign: (ctx, location, name, assigned) => changed(ctx, serviceFor(ctx).assign(location, name, assigned)),
    useOnAllBots: (ctx, key) => changed(ctx, serviceFor(ctx).useOnAllBots(key)),
    importText: (ctx, location, value) => changed(ctx, serviceFor(ctx).importText(location, value)),
    importFolder: (ctx, location) => changed(ctx, serviceFor(ctx).importFolder(location)),
    importFiles: (ctx, location, files) => changed(ctx, serviceFor(ctx).importFiles(location, files)),
    link: (ctx, path) => changed(ctx, serviceFor(ctx).link(path)),
    unlink: (ctx, location) => changed(ctx, serviceFor(ctx).unlink(location)),
    reveal: async (ctx, key) => {
      const service = serviceFor(ctx);
      const snapshot = await service.snapshot();
      const item = snapshot.items.find((entry) => entry.key === key);
      if (!item) throw new Error("This skill no longer exists.");
      const folder = snapshot.folders.find((entry) => entry.location === item.location);
      if (item.source && folder?.readOnly) return ctx.app.reveal(item.source);
      throw new Error("Only skills found on this computer have a folder to show.");
    },
    undo: (ctx) => changed(ctx, serviceFor(ctx).undo()),
    proposal: async (ctx, id) => {
      const found = (await readProposals(ctx)).find((entry) => entry.id === id);
      if (!found) return null;
      const body = skillText({ name: found.name, description: found.description, instructions: found.instructions });
      return { ...found, warnings: scanWarnings(body), text: body };
    },
    decide: (ctx, id, enable) => changed(ctx, (async () => {
      const service = serviceFor(ctx);
      const proposal = (await readProposals(ctx)).find((entry) => entry.id === id);
      if (!proposal || proposal.status !== "waiting") throw new Error("This proposal was already decided.");
      if (enable === true) {
        await service.store.mutate("Enable proposal", async () => {
          const place = service.store.writable(proposal.location);
          await service.store.put(place, proposal.name, { draft: { name: proposal.name, description: proposal.description, instructions: proposal.instructions }, on: true });
          service.store.setMeta(place, proposal.name, { origin: "learned", reviewed: true, source: `Proposed by ${proposal.botName}`, at: Date.now() });
        });
      }
      await editProposals(ctx, (items) => { const item = items.find((entry) => entry.id === id); if (item) item.status = enable === true ? "enabled" : "discarded"; });
      return { notice: enable === true ? `Enabled ${proposal.name}.` : `Discarded ${proposal.name}.` };
    })()),
    settings: async (ctx) => ({ proposalsAllowed: (await serviceFor(ctx).store.load()).proposalsAllowed }),
    setSettings: async (ctx, value) => {
      const store = serviceFor(ctx).store;
      await store.load();
      store.state.proposalsAllowed = (value as { proposalsAllowed?: unknown })?.proposalsAllowed !== false;
      await store.saveState();
      return { proposalsAllowed: store.state.proposalsAllowed };
    },
  },
  tools: (plan, ctx) => [proposeTool(plan, ctx), listTool(plan, ctx)],
  onReady: (ctx) => {
    const store = serviceFor(ctx).store;
    ctx.app.skills.excludeAppSkills(async (conversationId) => { await store.load(); return store.excludedFor(conversationId); });
  },
  onRemoved: async (_kind, record, ctx) => {
    await serviceFor(ctx).store.forget(record.conversationId);
    await editProposals(ctx, (items) => { items.splice(0, items.length, ...items.filter((entry) => entry.conversationId !== record.conversationId && entry.location !== `bot:${record.id}`)); });
  },
});
