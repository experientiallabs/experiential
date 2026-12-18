import { randomUUID } from "node:crypto";
import type { SkillDraft } from "../../shared.js";
import type { SkillsService } from "./skills-service.js";
import type { Stored } from "./skills-store.js";
import { checkDraft, checkName, scanWarnings, skillText } from "./skills-text.js";
import type { CrewFeatureContext } from "./types.js";

/**
 * Skill changes a bot (or the automatic review) asks for. Every one waits, and nothing it names
 * is loaded or changed, until the person reviews it. An applied change keeps what it replaced, so
 * the card in the chat can undo it exactly.
 */

export type ProposalAction = "create" | "update" | "rename" | "delete" | "disable" | "enable";
export interface SkillProposal {
  id: string;
  action: ProposalAction;
  /** Where it applies: the proposing bot's own skills. */
  location: string;
  conversationId: string;
  botName: string;
  name: string;
  description: string;
  instructions: string;
  newName?: string;
  replaces: boolean;
  /** Who drafted it: the bot itself, the automatic review, or "Save as skill". */
  by: "bot" | "review" | "saved";
  reason?: string;
  createdAt: number;
  status: "waiting" | "enabled" | "discarded" | "undone";
  /** What applying it replaced, by skill name (null: it did not exist). */
  restore?: { name: string; value: Stored | null }[];
}
export type ProposalView = SkillProposal & { warnings: string[]; text: string };

const MAX_PROPOSALS = 200;
const queues = new WeakMap<CrewFeatureContext, Promise<unknown>>();

export async function editProposals<T>(ctx: CrewFeatureContext, action: (items: SkillProposal[]) => T | Promise<T>): Promise<T> {
  const next = (queues.get(ctx) ?? Promise.resolve()).then(async () => {
    const file = await ctx.readJson<{ items: SkillProposal[] }>("proposals.json", { items: [] });
    const result = await action(file.items);
    await ctx.writeJson("proposals.json", { items: file.items.slice(-MAX_PROPOSALS) });
    return result;
  });
  queues.set(ctx, next.catch(() => {}));
  return next;
}
export const readProposals = async (ctx: CrewFeatureContext) =>
  (await ctx.readJson<{ items: SkillProposal[] }>("proposals.json", { items: [] })).items.map((item) => ({ ...item, action: item.action ?? "create", by: item.by ?? "bot" }));

/** Stages a proposal; a newer one for the same skill replaces a waiting older one. */
export async function stageProposal(ctx: CrewFeatureContext, service: SkillsService, input: {
  action: ProposalAction; location: string; conversationId: string; botName: string; draft: SkillDraft; newName?: string; by: SkillProposal["by"]; reason?: string;
}): Promise<SkillProposal> {
  const place = service.store.writable(input.location);
  const existing = (await service.store.entries(place)).get(input.draft.name);
  if (input.action !== "create" && input.action !== "update" && !existing) throw new Error(`You have no skill named ${input.draft.name}.`);
  const draft = input.action === "create" || input.action === "update" ? checkDraft(input.draft) : existing!.draft;
  const proposal: SkillProposal = {
    id: randomUUID(), action: input.action === "create" && existing ? "update" : input.action, location: input.location, conversationId: input.conversationId,
    botName: input.botName, name: draft.name, description: draft.description, instructions: draft.instructions, replaces: !!existing, by: input.by,
    createdAt: Date.now(), status: "waiting", ...(input.newName ? { newName: checkName(input.newName) } : {}), ...(input.reason ? { reason: input.reason.slice(0, 300) } : {}),
  };
  await editProposals(ctx, (items) => {
    for (const item of items) if (item.status === "waiting" && item.location === proposal.location && item.name === proposal.name) item.status = "discarded";
    items.push(proposal);
  });
  ctx.emit("changed");
  return proposal;
}

export function viewOf(proposal: SkillProposal): ProposalView {
  const text = skillText({ name: proposal.name, description: proposal.description, instructions: proposal.instructions });
  return { ...proposal, warnings: scanWarnings(text), text };
}

/** Applies a reviewed proposal, remembering what it replaced. */
export async function applyProposal(ctx: CrewFeatureContext, service: SkillsService, id: unknown): Promise<string> {
  const proposal = (await readProposals(ctx)).find((entry) => entry.id === id);
  if (!proposal || proposal.status !== "waiting") throw new Error("This proposal was already decided.");
  const restore = await service.store.mutate("Apply skill change", async () => {
    const place = service.store.writable(proposal.location);
    const entries = await service.store.entries(place);
    const before = (name: string) => ({ name, value: entries.get(name) ?? null });
    const draft = { name: proposal.name, description: proposal.description, instructions: proposal.instructions };
    const learned = { origin: "learned" as const, reviewed: true, source: proposal.by === "bot" ? `Proposed by ${proposal.botName}` : `Learned from a conversation with ${proposal.botName}`, at: Date.now() };
    switch (proposal.action) {
      case "create": case "update": {
        const saved = [before(proposal.name)];
        await service.store.put(place, proposal.name, { draft, on: true });
        service.store.setMeta(place, proposal.name, { ...service.store.meta(place, proposal.name), ...learned });
        return saved;
      }
      case "rename": {
        const target = proposal.newName!;
        if (entries.has(target)) throw new Error(`There is already a skill named ${target}.`);
        const current = entries.get(proposal.name);
        if (!current) throw new Error("This skill no longer exists.");
        const saved = [before(proposal.name), before(target)];
        await service.store.put(place, target, { draft: { ...current.draft, name: target }, on: current.on });
        await service.store.put(place, proposal.name, null);
        service.store.setMeta(place, target, service.store.meta(place, proposal.name));
        service.store.setMeta(place, proposal.name, undefined);
        return saved;
      }
      case "delete": {
        const saved = [before(proposal.name)];
        await service.store.put(place, proposal.name, null);
        return saved;
      }
      case "disable": case "enable": {
        const current = entries.get(proposal.name);
        if (!current) throw new Error("This skill no longer exists.");
        const saved = [before(proposal.name)];
        await service.store.put(place, proposal.name, { draft: current.draft, on: proposal.action === "enable" });
        return saved;
      }
    }
  });
  await editProposals(ctx, (items) => { const item = items.find((entry) => entry.id === id); if (item) Object.assign(item, { status: "enabled", restore }); });
  return ({ create: `Enabled ${proposal.name}.`, update: `Updated ${proposal.name}.`, rename: `Renamed ${proposal.name} to ${proposal.newName}.`,
    delete: `Deleted ${proposal.name}.`, disable: `Turned off ${proposal.name}.`, enable: `Turned on ${proposal.name}.` } as const)[proposal.action];
}

/** Puts back exactly what an applied proposal replaced. */
export async function undoProposal(ctx: CrewFeatureContext, service: SkillsService, id: unknown): Promise<string> {
  const proposal = (await readProposals(ctx)).find((entry) => entry.id === id);
  if (!proposal || proposal.status !== "enabled" || !proposal.restore) throw new Error("This change cannot be undone.");
  await service.store.mutate("Undo skill change", async () => {
    const place = service.store.writable(proposal.location);
    for (const entry of proposal.restore!) await service.store.put(place, entry.name, entry.value);
  });
  await editProposals(ctx, (items) => { const item = items.find((entry) => entry.id === id); if (item) item.status = "undone"; });
  return `Undid the change to ${proposal.name}.`;
}
