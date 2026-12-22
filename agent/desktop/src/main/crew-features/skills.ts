import { crewAgentName, type CrewBot, type CrewChat, type SkillDraft } from "../../shared.js";
import { writeFile } from "node:fs/promises";
import { writeZip } from "../crew/backup-archive.js";
import { provideCrewSetup } from "../setup/crew-sinks.js";
import { setupSkills } from "./skills-setup.js";
import { localDay } from "./knowledge-io.js";
import { LEARN_DAILY_CAP, LEARN_EVERY_MS, checkReviewSteps, digestOf, draftFromConversation, namesIn, skillsUsed, toolSteps, topicSkill } from "./skills-learn.js";
import type { ImportOutcome } from "./skills-importer.js";
import { applyProposal, editProposals, readProposals, stageProposal, undoProposal, viewOf, type ProposalView, type SkillProposal } from "./skills-proposals.js";
import { SkillsService, splitKey, type BotSkills, type ChangeResult, type Snapshot } from "./skills-service.js";
import { checkName, normalizeName, parseSkillText } from "./skills-text.js";
import type { CrewFeatureContext, CrewRunPlan, CrewTool } from "./types.js";
import { SHARE_LEARNED, botOfConversation, departmentsOf, excludedWithGrants, readGrants, setGrant, type ShareLearned } from "./skills-departments.js";
import { departmentForKey, shareWithDepartment, takeShareNote } from "./skills-share.js";
import { TEAMMATE_SKILLS, type TeammateSkills } from "./skills-store.js";

/** Bundled skills Crew does not offer by default: developer and test tools of the CLI (owner decision, 2026-12-22). */
export const CREW_HIDDEN_BUILTINS: ReadonlySet<string> = new Set(["ci-runners-migration"]);
import { defineCrewFeature } from "./types.js";

/**
 * Crew skills: each bot's own skills (its conversation's chat scope), the shared library (the app
 * scope, every bot), the bundled skills, and skills found on this computer. Bots propose skills
 * and skill changes; the automatic review and "Save as skill" draft them from a conversation. Every
 * one waits, off, until the person reviews it.
 * Not to be confused with `main/skills.ts` (the app's libraries), reached here through `ctx.app.skills`.
 */

export type { SkillProposal, ProposalView };
export interface SkillsSettings { proposalsAllowed: boolean; learnAutomatically: boolean; reviewSteps: number; shareLearned: ShareLearned; teammateSkills: TeammateSkills }

export interface SkillsApi {
  bot(chat: CrewChat): Promise<BotSkills & { proposals: SkillProposal[]; proposalsAllowed: boolean }>;
  snapshot(rescan?: boolean): Promise<Snapshot>;
  read(key: string): Promise<{ files: { path: string; text: string }[]; warnings: string[]; text: string }>;
  /** Saves one skill as a `.skill` archive (its folder: SKILL.md and its references) where the person picks; the path, or null when cancelled. */
  exportSkill(key: string): Promise<string | null>;
  create(location: string, draft: SkillDraft): Promise<ChangeResult>;
  saveFile(key: string, path: string, text: string | null, sha?: string): Promise<ChangeResult>;
  rename(key: string, name: string, sha?: string): Promise<ChangeResult>;
  remove(keys: string[]): Promise<ChangeResult>;
  transfer(keys: string[], to: string, mode: "copy" | "move"): Promise<ChangeResult>;
  duplicate(key: string): Promise<ChangeResult>;
  setOn(key: string, on: boolean, options?: { forLocation?: string; reviewed?: boolean }): Promise<ChangeResult>;
  assign(location: string, name: string, assigned: boolean): Promise<ChangeResult>;
  useOnAllBots(key: string): Promise<ChangeResult>;
  importText(location: string, text: string): Promise<ImportOutcome>;
  importFolder(location: string): Promise<ImportOutcome | null>;
  importPicked(location: string): Promise<ImportOutcome | null>;
  importFiles(location: string, files: { path: string; text: string | null; executable?: boolean; base64?: string }[]): Promise<ImportOutcome>;
  commitPlugin(id: string, names: string[]): Promise<ChangeResult>;
  setPlugin(location: string, plugin: string, on: boolean): Promise<ChangeResult>;
  removePlugin(location: string, plugin: string): Promise<ChangeResult>;
  link(path?: string): Promise<ChangeResult | null>;
  unlink(location: string): Promise<ChangeResult>;
  reveal(key: string): Promise<void>;
  undo(): Promise<ChangeResult>;
  proposal(id: string): Promise<ProposalView | null>;
  decide(id: string, enable: boolean): Promise<ChangeResult>;
  undoProposal(id: string): Promise<ChangeResult>;
  learnNow(chat: CrewChat): Promise<ChangeResult & { proposalId?: string }>;
  settings(): Promise<SkillsSettings>;
  setSettings(settings: Partial<SkillsSettings>): Promise<SkillsSettings>;
  /** Grants a library skill to a department's bots, or takes the grant back. */
  setGrant(departmentId: string, name: string, granted: boolean): Promise<Record<string, string[]>>;
  /** Moves a bot's skill to the library and grants it to the bot's department. */
  shareWithDepartment(key: string): Promise<ChangeResult>;
}

const services = new WeakMap<CrewFeatureContext, SkillsService>();
export function serviceFor(ctx: CrewFeatureContext): SkillsService {
  let service = services.get(ctx);
  if (!service) { service = new SkillsService(ctx); services.set(ctx, service); }
  return service;
}
/** The bot answering each running conversation, for use counts. */
const speakers = new Map<string, string>();
const learning = new Set<string>();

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
const stagedLine = (proposal: SkillProposal, what: string) => `Staged: ${what}. Nothing changes until the person reviews it; until then the skill is not loaded. (proposal ${proposal.id})`;
const settingsOf = (state: SkillsSettings): SkillsSettings => ({ proposalsAllowed: state.proposalsAllowed, learnAutomatically: state.learnAutomatically, reviewSteps: state.reviewSteps, shareLearned: state.shareLearned ?? "off",
  teammateSkills: TEAMMATE_SKILLS.includes(state.teammateSkills) ? state.teammateSkills : "ask" });

/** After a learned skill of a bot is enabled: share it, offer to, or nothing, by the setting. */
async function afterEnabled(ctx: CrewFeatureContext, proposalId: unknown, notice: string): Promise<ChangeResult> {
  const proposal = (await readProposals(ctx)).find((entry) => entry.id === proposalId);
  const service = serviceFor(ctx);
  const mode = (await service.store.load()).shareLearned ?? "off";
  if (!proposal || mode === "off" || (proposal.action !== "create" && proposal.action !== "update") || !proposal.location.startsWith("bot:")) return { notice };
  const key = `${proposal.location}/${proposal.name}`;
  const department = await departmentForKey(ctx, key);
  if (!department) return { notice };
  if (mode === "ask") return { notice, shareOffer: { key, departmentId: department.id, departmentName: department.name } };
  const shared = await shareWithDepartment(ctx, service, key);
  return { notice: `${notice} ${shared.notice}`, keys: shared.keys };
}

async function allowed(ctx: CrewFeatureContext): Promise<SkillsService> {
  const service = serviceFor(ctx);
  if (!(await service.store.load()).proposalsAllowed) throw new Error("Skill proposals are turned off in Settings. Tell the person instead.");
  return service;
}

function proposeTool(plan: CrewRunPlan, ctx: CrewFeatureContext): CrewTool {
  return {
    name: "skill_propose",
    description: "Propose a reusable skill for yourself: a procedure you or the person found that works, written as instructions you would follow next time. It is saved OFF and is not loaded into any run until the person reviews and enables it; proposing a name you already have proposes a replacement. Use it when the person asks you to remember how to do a kind of task (\"from now on...\"), or after a procedure that clearly will repeat.",
    approval: "never",
    parameters: { type: "object", properties: {
      name: { type: "string", description: "Short lowercase name with hyphens, like weekly-report." },
      description: { type: "string", description: "One line: what the skill does and when to use it." },
      instructions: { type: "string", description: "The steps to follow, in Markdown." },
    }, required: ["name", "description", "instructions"] },
    run: async (args) => {
      const service = await allowed(ctx);
      const draft = { name: checkName(normalizeName(String(args.name ?? ""))), description: text(args.description, "a description", 1024), instructions: text(args.instructions, "instructions", 20_000) };
      const proposal = await stageProposal(ctx, service, { action: "create", location: `bot:${plan.speaker.id}`, conversationId: plan.conversationId, botName: plan.speaker.name, draft, by: "bot" });
      return `Proposed the skill "${draft.name}"${proposal.replaces ? " as a replacement for your current one" : ""}. It stays off and is not loaded until the person reviews and enables it. (proposal ${proposal.id})`;
    },
  };
}

/** The teammate a lead names in skill_manage's `bot`, or null for the speaker itself. Only a channel's lead reaches its members. */
function teammateTarget(plan: CrewRunPlan, ctx: CrewFeatureContext, value: unknown): CrewBot | null {
  if (value === undefined || value === null || value === "") return null;
  if (typeof value !== "string") throw new Error("bot must be a teammate's name or id.");
  const roster = ctx.roster();
  const wanted = value.replace(/^@/, "").trim();
  const bot = roster.bots.find((entry) => entry.id === wanted || crewAgentName(entry) === crewAgentName({ name: wanted }));
  if (!bot) throw new Error("There is no bot by that name.");
  if (bot.id === plan.speaker.id) return null;
  if (!roster.channels.some((channel) => channel.leadId === plan.speaker.id && channel.memberIds.includes(bot.id))) {
    throw new Error(`You can change only the skills of bots in a channel you lead, and ${bot.name} is not one of them.`);
  }
  return bot;
}

function manageTool(plan: CrewRunPlan, ctx: CrewFeatureContext): CrewTool {
  return {
    name: "skill_manage",
    description: "Change one of your own skills (or, as a channel's lead, a teammate's with `bot`): update (full new SKILL.md text), patch (replace one exact, unique piece of its text), rename, enable, disable or delete. A change to your own skills is staged for the person to review; a teammate's follows the person's setting (at once, staged, or not allowed). Use skills_list to see your skills.",
    approval: "never",
    parameters: { type: "object", properties: {
      action: { type: "string", enum: ["update", "patch", "rename", "enable", "disable", "delete"] },
      skill_name: { type: "string" },
      skill_md: { type: "string", description: "For update: the whole new SKILL.md, frontmatter included." },
      old_string: { type: "string", description: "For patch: text that appears exactly once in the skill." },
      new_string: { type: "string", description: "For patch: its replacement." },
      new_name: { type: "string", description: "For rename." },
      bot: { type: "string", description: "A teammate's name or id, for a channel's lead changing that teammate's skill; yourself when absent." },
    }, required: ["action", "skill_name"] },
    run: async (args) => {
      const service = await allowed(ctx);
      const target = teammateTarget(plan, ctx, args.bot);
      const rule = target ? settingsOf(await service.store.load()).teammateSkills : "ask";
      if (target && rule === "no") throw new Error(`The person does not let a lead change its teammates' skills. Ask ${target.name} or the person instead.`);
      const location = `bot:${(target ?? plan.speaker).id}`;
      const name = checkName(String(args.skill_name ?? ""));
      const base = { location, conversationId: target ? target.conversationId : plan.conversationId, botName: (target ?? plan.speaker).name, by: "bot" as const,
        ...(target ? { reason: `${plan.speaker.name} changed this as ${target.name}'s lead.` } : {}) };
      const current = (await service.store.entries(service.store.writable(location))).get(name);
      if (!current) throw new Error(target ? `${target.name} has no skill named ${name}.` : `You have no skill named ${name}. Use skill_propose for a new one.`);
      // A teammate's change under "yes" applies at once; the person can still undo it from the skill's card.
      const staged = async (proposal: SkillProposal, what: string) => {
        if (!target || rule !== "yes") return stagedLine(proposal, what);
        await applyProposal(ctx, service, proposal.id);
        return `Done: ${what} for ${target.name}. (proposal ${proposal.id})`;
      };
      switch (args.action) {
        case "update": {
          const draft = parseSkillText(text(args.skill_md, "SKILL.md text", 40_000));
          if (draft.name !== name) throw new Error("Keep the name in SKILL.md; use rename to change it.");
          return staged(await stageProposal(ctx, service, { ...base, action: "update", draft }), `an update to ${name}`);
        }
        case "patch": {
          const from = text(args.old_string, "old_string", 20_000);
          const count = current.draft.instructions.split(from).length - 1;
          if (count !== 1) throw new Error(count ? "old_string appears more than once; include more of the text around it." : "old_string does not appear in the skill.");
          const draft = { ...current.draft, instructions: current.draft.instructions.replace(from, () => String(args.new_string ?? "")) };
          return staged(await stageProposal(ctx, service, { ...base, action: "update", draft }), `a change to ${name}`);
        }
        case "rename": return staged(await stageProposal(ctx, service, { ...base, action: "rename", draft: current.draft, newName: normalizeName(String(args.new_name ?? "")) }), `renaming ${name}`);
        case "enable": case "disable": case "delete":
          return staged(await stageProposal(ctx, service, { ...base, action: args.action, draft: current.draft }), `${args.action === "delete" ? "deleting" : args.action === "enable" ? "turning on" : "turning off"} ${name}`);
        default: throw new Error("Use one of: update, patch, rename, enable, disable, delete.");
      }
    },
  };
}

function listTool(plan: CrewRunPlan, ctx: CrewFeatureContext): CrewTool {
  return {
    name: "skills_list",
    description: "List your skills: which are on (loaded into your runs), which are off, and skill changes waiting for the person. Optional query filters by name or description.",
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

/** One review of a conversation by the helper model. The draft lands as a proposal, off. */
async function learn(ctx: CrewFeatureContext, conversationId: string, by: "review" | "saved"): Promise<ChangeResult & { proposalId?: string }> {
  const service = serviceFor(ctx);
  const chat = ctx.chatFor(conversationId);
  const roster = ctx.roster();
  const channel = chat?.kind === "channel" ? roster.channels.find((entry) => entry.id === chat.id) : undefined;
  const bot = roster.bots.find((entry) => entry.id === (channel ? speakers.get(conversationId) ?? channel.leadId : chat?.id));
  if (!bot) throw new Error("Choose a bot to learn a skill for.");
  if (!ctx.app.history) throw new Error("This conversation's history is not available here.");
  const gateway = await ctx.app.gateway();
  if (!gateway) throw new Error("Sign in to learn skills.");
  if (learning.has(conversationId)) throw new Error("A review of this conversation is already running.");
  const state = await service.store.load();
  const today = localDay();
  const used = state.learnDaily.day === today ? state.learnDaily.count : 0;
  if (used >= LEARN_DAILY_CAP) throw new Error(`Skill learning reached today's limit of ${LEARN_DAILY_CAP} reviews.`);
  learning.add(conversationId);
  try {
    await service.store.update((next) => { next.learnDaily = { day: today, count: used + 1 }; next.learn = { ...next.learn, [conversationId]: { steps: 0, lastAt: Date.now() } }; });
    const turns = await ctx.app.history(conversationId);
    if (!turns.length) throw new Error("There is nothing in this conversation to learn from yet.");
    const names = namesIn(turns);
    const own = (await service.botSkills({ kind: "bot", id: bot.id })).own.map((item) => ({ name: item.name, description: item.description }));
    const draft = await draftFromConversation(gateway, { botModel: bot.model, existing: own, digest: digestOf(turns, names), names });
    if (!draft) return { notice: "Nothing in this conversation looks worth keeping as a skill." };
    const proposal = await stageProposal(ctx, service, { action: draft.action, location: `bot:${bot.id}`, conversationId, botName: bot.name, draft, by, ...(draft.reason ? { reason: draft.reason } : {}) });
    ctx.emit("learned", { proposalId: proposal.id, conversationId });
    return { notice: `Drafted ${draft.name} for ${bot.name}. Review it in the Skills tab before it is used.`, proposalId: proposal.id };
  } finally { learning.delete(conversationId); }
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
    exportSkill: async (ctx, key) => {
      const { name } = splitKey(key);
      const { files } = await serviceFor(ctx).read(key);
      const path = await ctx.app.dialogs.save({ title: "Export a skill", defaultName: `${name}.skill`, filters: [{ name: "Skill", extensions: ["skill"] }] });
      if (!path) return null;
      // The folder layout a .skill archive carries everywhere: <name>/SKILL.md and <name>/references/....
      await writeFile(path, writeZip(files.map((file) => ({ path: `${name}/${file.path}`, data: Buffer.from(file.text, "utf8") }))), { mode: 0o600 });
      return path;
    },
    create: (ctx, location, draft) => changed(ctx, serviceFor(ctx).create(location, draft as SkillDraft)),
    saveFile: (ctx, key, path, value, sha) => changed(ctx, serviceFor(ctx).saveFile(key, path, value, sha)),
    rename: (ctx, key, name, sha) => changed(ctx, serviceFor(ctx).rename(key, name, sha)),
    remove: (ctx, keys) => changed(ctx, serviceFor(ctx).remove(keys)),
    transfer: (ctx, keys, to, mode) => changed(ctx, serviceFor(ctx).transfer(keys, to, mode)),
    duplicate: (ctx, key) => changed(ctx, serviceFor(ctx).duplicate(key)),
    setOn: (ctx, key, on, options) => changed(ctx, serviceFor(ctx).setOn(key, on, (options ?? {}) as { forLocation?: unknown; reviewed?: unknown })),
    assign: (ctx, location, name, assigned) => changed(ctx, serviceFor(ctx).assign(location, name, assigned)),
    useOnAllBots: (ctx, key) => changed(ctx, serviceFor(ctx).useOnAllBots(key)),
    importText: (ctx, location, value) => changed(ctx, serviceFor(ctx).importer.importText(location, value)),
    importFolder: (ctx, location) => changed(ctx, serviceFor(ctx).importer.importFolder(location)),
    importPicked: (ctx, location) => changed(ctx, serviceFor(ctx).importer.importPicked(location)),
    importFiles: (ctx, location, files) => changed(ctx, serviceFor(ctx).importer.importFiles(location, files)),
    commitPlugin: (ctx, id, names) => changed(ctx, serviceFor(ctx).importer.commitPlugin(id, names)),
    setPlugin: (ctx, location, plugin, on) => changed(ctx, serviceFor(ctx).importer.setPlugin(location, plugin, on)),
    removePlugin: (ctx, location, plugin) => changed(ctx, serviceFor(ctx).importer.removePlugin(location, plugin)),
    link: (ctx, path) => changed(ctx, serviceFor(ctx).link(path)),
    unlink: (ctx, location) => changed(ctx, serviceFor(ctx).unlink(location)),
    reveal: async (ctx, key) => {
      const snapshot = await serviceFor(ctx).snapshot();
      const item = snapshot.items.find((entry) => entry.key === key);
      if (!item) throw new Error("This skill no longer exists.");
      if (item.source && snapshot.folders.find((entry) => entry.location === item.location)?.readOnly) return ctx.app.reveal(item.source);
      throw new Error("Only skills found on this computer have a folder to show.");
    },
    undo: (ctx) => changed(ctx, serviceFor(ctx).undo()),
    proposal: async (ctx, id) => { const found = (await readProposals(ctx)).find((entry) => entry.id === id); return found ? viewOf(found) : null; },
    decide: (ctx, id, enable) => changed(ctx, (async () => {
      if (enable === true) return afterEnabled(ctx, id, await applyProposal(ctx, serviceFor(ctx), id));
      const name = await editProposals(ctx, (items) => {
        const item = items.find((entry) => entry.id === id);
        if (!item || item.status !== "waiting") throw new Error("This proposal was already decided.");
        item.status = "discarded";
        return item.name;
      });
      return { notice: `Discarded the change to ${name}.` };
    })()),
    undoProposal: (ctx, id) => changed(ctx, undoProposal(ctx, serviceFor(ctx), id).then((notice) => ({ notice }))),
    learnNow: (ctx, chat) => changed(ctx, (async () => {
      const record = chat as CrewChat;
      const roster = ctx.roster();
      const conversationId = (record?.kind === "bot" ? roster.bots : roster.channels).find((entry) => entry.id === record?.id)?.conversationId;
      if (!conversationId) throw new Error("Choose a bot or channel.");
      return learn(ctx, conversationId, "saved");
    })()),
    settings: async (ctx) => settingsOf(await serviceFor(ctx).store.load()),
    setSettings: async (ctx, value) => {
      const input = (value ?? {}) as Partial<Record<keyof SkillsSettings, unknown>>;
      const steps = input.reviewSteps === undefined ? undefined : checkReviewSteps(input.reviewSteps);
      const store = serviceFor(ctx).store;
      await store.update((state) => {
        if (typeof input.proposalsAllowed === "boolean") state.proposalsAllowed = input.proposalsAllowed;
        if (typeof input.learnAutomatically === "boolean") state.learnAutomatically = input.learnAutomatically;
        if (steps !== undefined) state.reviewSteps = steps;
        if (SHARE_LEARNED.includes(input.shareLearned as ShareLearned)) state.shareLearned = input.shareLearned as ShareLearned;
        if (TEAMMATE_SKILLS.includes(input.teammateSkills as TeammateSkills)) state.teammateSkills = input.teammateSkills as TeammateSkills;
      });
      return settingsOf(store.state);
    },
    setGrant: (ctx, departmentId, name, granted) => changed(ctx, (async () => {
      const grants = await setGrant(ctx, departmentId, name, granted === true);
      // Granting is the department's explicit choice: the skill goes back on its bots' lists. A bot can take it off again afterwards.
      if (granted === true) {
        const botIds = new Set((await departmentsOf(ctx)).find((entry) => entry.id === departmentId)?.botIds ?? []);
        await serviceFor(ctx).store.update((state) => {
          for (const conversationId of Object.keys(state.unassigned)) {
            const botId = botOfConversation(ctx.roster(), conversationId);
            if (botId && botIds.has(botId)) serviceFor(ctx).store.setListed("unassigned", conversationId, name as string, false);
          }
        });
      }
      return grants;
    })()),
    shareWithDepartment: (ctx, key) => changed(ctx, shareWithDepartment(ctx, serviceFor(ctx), key)),
  },
  tools: (plan, ctx) => [proposeTool(plan, ctx), manageTool(plan, ctx), listTool(plan, ctx)],
  /** Points the turn at the one enabled skill its message is clearly about (by words, no model call). */
  context: async (plan, ctx) => {
    speakers.set(plan.conversationId, plan.speaker.id);
    const note = await takeShareNote(ctx, serviceFor(ctx), plan.conversationId).catch(() => undefined);
    if (note) return note;
    try {
      const mine = await serviceFor(ctx).botSkills({ kind: "bot", id: plan.speaker.id });
      const best = topicSkill(plan.prompt, [...mine.own, ...mine.library].filter((item) => item.on && !item.manualOnly));
      return best ? `This message looks like a task for your skill "${best}". Read that skill first and follow it.` : undefined;
    } catch { return undefined; }
  },
  onReady: (ctx) => {
    // Crew's defaults leave out the developer and test skills the CLI bundles (installable like any skill).
    ctx.app.skillLibrary.hideBuiltins(CREW_HIDDEN_BUILTINS);
    const store = serviceFor(ctx).store;
    provideCrewSetup("skills", setupSkills(serviceFor(ctx)));
    // Department grants scope library skills (skills-departments.ts); an unreadable grants file changes nothing.
    ctx.app.skillLibrary.excludeAppSkills(async (conversationId) => {
      const state = await store.load();
      return excludedWithGrants({ off: state.off[conversationId] ?? [], unassigned: state.unassigned[conversationId] ?? [], deferred: state.deferred[conversationId] ?? [],
        botId: botOfConversation(ctx.roster(), conversationId), grants: await readGrants(ctx), departments: await departmentsOf(ctx) });
    });
  },
  onRunEnd: async (run, ctx) => {
    if (!ctx.app.history) return;
    const service = serviceFor(ctx);
    const state = await service.store.load();
    const turn = (await ctx.app.history(run.conversationId)).find((entry) => entry.id === run.runId);
    const used = skillsUsed(turn);
    const steps = toolSteps(turn);
    const speaker = speakers.get(run.conversationId);
    await service.store.update((next) => {
      for (const name of used) next.usage = { ...next.usage, [name]: { count: (next.usage[name]?.count ?? 0) + 1, lastAt: Date.now(), ...(speaker ? { lastBotId: speaker } : {}) } };
      if (next.learnAutomatically && run.status === "complete") {
        const current = next.learn[run.conversationId] ?? { steps: 0, lastAt: 0 };
        next.learn = { ...next.learn, [run.conversationId]: { ...current, steps: current.steps + steps } };
      }
    });
    if (used.length) ctx.emit("changed");
    const counter = state.learn[run.conversationId];
    if (!state.learnAutomatically || run.status !== "complete" || !counter || counter.steps < state.reviewSteps || Date.now() - counter.lastAt < LEARN_EVERY_MS) return;
    // Background review: quiet when signed out, at the daily cap, or already running.
    await learn(ctx, run.conversationId, "review").then(() => ctx.emit("changed"), () => {});
  },
  onRemoved: async (_kind, record, ctx) => {
    await serviceFor(ctx).store.forget(record.conversationId);
    await editProposals(ctx, (items) => { items.splice(0, items.length, ...items.filter((entry) => entry.conversationId !== record.conversationId && entry.location !== `bot:${record.id}`)); });
  },
});
