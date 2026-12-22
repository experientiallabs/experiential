import { randomUUID } from "node:crypto";
import { crewAgentName, type CrewBot, type SkillDraft } from "../../shared.js";
import { applyProposal, readProposals, stageProposal, type SkillProposal } from "./skills-proposals.js";
import type { SkillItem, SkillsService } from "./skills-service.js";
import { checkName, normalizeName, parseSkillText } from "./skills-text.js";
import { TEAMMATE_SKILLS, type TeammateSkills } from "./skills-store.js";
import type { CrewFeatureContext, CrewRunPlan, CrewTool } from "./types.js";

/**
 * The skill tools a bot calls: `skill_manage` (its own skills, or a teammate's as a channel's lead),
 * `skills_list` (ranked, with where to read each) and `skill_teammates` (a lead switching its
 * teammates' library skills). Every change to a skill's text waits for the person's review.
 */

export const BATCH_MIN = 2, BATCH_MAX = 20;
const LIST_TOP = 8;

const text = (value: unknown, label: string, max: number) => {
  if (typeof value !== "string" || !value.trim()) throw new Error(`Give the skill ${label}.`);
  if (value.length > max) throw new Error(`The skill's ${label} is longer than ${max} characters.`);
  return value.trim();
};
const stagedLine = (proposal: SkillProposal, what: string) => `Staged: ${what}. Nothing changes until the person reviews it; until then the skill is not loaded. (proposal ${proposal.id})`;
const teammateRule = (value: unknown): TeammateSkills => TEAMMATE_SKILLS.includes(value as TeammateSkills) ? value as TeammateSkills : "ask";

async function allowed(service: SkillsService): Promise<SkillsService> {
  if (!(await service.store.load()).proposalsAllowed) throw new Error("Skill proposals are turned off in Settings. Tell the person instead.");
  return service;
}

/** The teammate a lead names in `bot`, or null for the speaker itself. Only a channel's lead reaches its members. */
export function teammateTarget(plan: CrewRunPlan, ctx: CrewFeatureContext, value: unknown): CrewBot | null {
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

/** One new skill from `skill_md`, or from `name`, `description` and `instructions`. */
function draftOf(input: Record<string, unknown>): SkillDraft {
  if (typeof input.skill_md === "string" && input.skill_md.trim()) return parseSkillText(text(input.skill_md, "SKILL.md text", 40_000));
  return { name: checkName(normalizeName(String(input.name ?? input.skill_name ?? ""))), description: text(input.description, "a description", 1024), instructions: text(input.instructions, "instructions", 20_000) };
}

export function manageTool(plan: CrewRunPlan, ctx: CrewFeatureContext, service: SkillsService): CrewTool {
  return {
    name: "skill_manage",
    description: "Manage your own skills (or, as a channel's lead, a teammate's with `bot`): create (a new skill), batch (2 to 20 new skills at once, reviewed together), update (full new SKILL.md text), patch (replace one exact, unique piece of its text), rename, enable, disable or delete. Set person_rules on create when you write down rules the person gave you (\"always...\", \"never...\"): once enabled, its whole text is in every run and you follow it exactly. A change to your own skills is staged for the person to review; a teammate's follows the person's setting (at once, staged, or not allowed). Use skills_list to see your skills.",
    approval: "never",
    parameters: { type: "object", properties: {
      action: { type: "string", enum: ["create", "batch", "update", "patch", "rename", "enable", "disable", "delete"] },
      skill_name: { type: "string" },
      skill_md: { type: "string", description: "For create and update: the whole SKILL.md, frontmatter included." },
      description: { type: "string", description: "For create without skill_md: one line, what it does and when to use it." },
      instructions: { type: "string", description: "For create without skill_md: the steps, in Markdown." },
      person_rules: { type: "boolean", description: "For create: these are the person's own rules, to be followed exactly in every run." },
      source: { type: "string", description: "For create and batch: where this came from (a link, a document, the person's words)." },
      skills: { type: "array", description: `For batch: ${BATCH_MIN} to ${BATCH_MAX} skills, each { skill_md } or { name, description, instructions }.`, items: { type: "object" } },
      old_string: { type: "string", description: "For patch: text that appears exactly once in the skill." },
      new_string: { type: "string", description: "For patch: its replacement." },
      new_name: { type: "string", description: "For rename." },
      bot: { type: "string", description: "A teammate's name or id, for a channel's lead changing that teammate's skill; yourself when absent." },
    }, required: ["action"] },
    run: async (args) => {
      await allowed(service);
      const target = teammateTarget(plan, ctx, args.bot);
      const rule = target ? teammateRule((await service.store.load()).teammateSkills) : "ask";
      if (target && rule === "no") throw new Error(`The person does not let a lead change its teammates' skills. Ask ${target.name} or the person instead.`);
      const location = `bot:${(target ?? plan.speaker).id}`;
      const source = typeof args.source === "string" ? args.source : undefined;
      const base = { location, conversationId: target ? target.conversationId : plan.conversationId, botName: (target ?? plan.speaker).name, by: "bot" as const,
        ...(target ? { reason: `${plan.speaker.name} changed this as ${target.name}'s lead.` } : {}) };
      // A teammate's change under "yes" applies at once; the person can still undo it from the skill's card.
      const staged = async (proposal: SkillProposal, what: string) => {
        if (!target || rule !== "yes") return stagedLine(proposal, what);
        await applyProposal(ctx, service, proposal.id);
        return `Done: ${what} for ${target.name}. (proposal ${proposal.id})`;
      };
      if (args.action === "create") {
        const draft = draftOf(args);
        const proposal = await stageProposal(ctx, service, { ...base, action: "create", draft, personRules: args.person_rules === true, ...(source ? { source } : {}) });
        return staged(proposal, `${proposal.replaces ? "a replacement for" : "the new skill"} ${draft.name}${args.person_rules === true ? " (the person's rules, followed exactly once enabled)" : ""}`);
      }
      if (args.action === "batch") {
        if (!Array.isArray(args.skills) || args.skills.length < BATCH_MIN || args.skills.length > BATCH_MAX) throw new Error(`A batch holds ${BATCH_MIN} to ${BATCH_MAX} skills.`);
        const drafts = args.skills.map((entry) => draftOf((entry ?? {}) as Record<string, unknown>));
        const names = drafts.map((draft) => draft.name);
        if (new Set(names).size !== names.length) throw new Error("Give each skill of the batch its own name.");
        const batch = randomUUID();
        for (const draft of drafts) await stageProposal(ctx, service, { ...base, action: "create", draft, batch, ...(source ? { source } : {}) });
        if (target && rule === "yes") {
          for (const proposal of (await readProposals(ctx)).filter((entry) => entry.batch === batch)) await applyProposal(ctx, service, proposal.id);
          return `Done: added ${names.join(", ")} for ${target.name}. (batch ${batch})`;
        }
        return `Staged ${names.length} skills (${names.join(", ")}) as one batch. Nothing changes until the person reviews them; until then none is loaded. (batch ${batch})`;
      }
      const name = checkName(String(args.skill_name ?? ""));
      const current = (await service.store.entries(service.store.writable(location))).get(name);
      if (!current) throw new Error(target ? `${target.name} has no skill named ${name}.` : `You have no skill named ${name}. Use create for a new one.`);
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
        default: throw new Error("Use one of: create, batch, update, patch, rename, enable, disable, delete.");
      }
    },
  };
}

/** How well a skill matches the query's words: its name counts most, then its description. */
export function matchScore(entry: { name: string; description: string }, words: readonly string[]): number {
  if (!words.length) return 1;
  const name = entry.name.replace(/-/g, " "), description = entry.description.toLowerCase();
  let score = 0;
  for (const word of words) {
    if (name.split(" ").includes(word)) score += 4;
    else if (name.includes(word)) score += 3;
    if (description.split(/[^a-z0-9]+/).includes(word)) score += 2;
    else if (description.includes(word)) score += 1;
  }
  return score;
}

export function listTool(plan: CrewRunPlan, ctx: CrewFeatureContext, service: SkillsService): CrewTool {
  return {
    name: "skills_list",
    description: `List your skills: which are on (loaded into your runs), which are off, and skill changes waiting for the person. With a query, the ${LIST_TOP} best matches come first, each with the file to read before you follow it.`,
    approval: "never",
    readOnly: true,
    parameters: { type: "object", properties: { query: { type: "string", description: "Words to match, up to 300 characters." } } },
    run: async (args) => {
      const words = typeof args.query === "string" ? args.query.slice(0, 300).toLowerCase().split(/[^a-z0-9]+/).filter((word) => word.length > 1) : [];
      const skills = await service.botSkills({ kind: "bot", id: plan.speaker.id });
      const pathOf = async (item: SkillItem) => service.ctx.app.skillLibrary.pathOf(item.location === "library" ? null : plan.conversationId,
        { scope: item.location === "library" ? "app" : "chat", name: item.name }).catch(() => null);
      const line = async (item: SkillItem, withPath: boolean) => {
        const path = withPath && item.on ? await pathOf(item) : null;
        return `- ${item.name}${item.on ? "" : " (off)"}: ${item.description}${path ? `\n  Read: ${path}` : ""}`;
      };
      const waiting = (await readProposals(ctx)).filter((entry) => entry.status === "waiting" && entry.location === `bot:${plan.speaker.id}`);
      if (words.length) {
        const ranked = [...skills.own, ...skills.library].map((item) => ({ item, score: matchScore(item, words) })).filter((entry) => entry.score > 0)
          .sort((a, b) => b.score - a.score || Number(b.item.on) - Number(a.item.on) || a.item.name.localeCompare(b.item.name));
        if (!ranked.length) return "No skills match.";
        const top = await Promise.all(ranked.slice(0, LIST_TOP).map((entry) => line(entry.item, true)));
        const more = ranked.length > LIST_TOP ? `\n\n${ranked.length - LIST_TOP} more match; narrow the query to see them.` : "";
        return `Best matches:\n${top.join("\n")}${more}`;
      }
      const sections: [string, SkillItem[]][] = [
        ["On (your own)", skills.own.filter((entry) => entry.on)],
        ["On (shared library)", skills.library.filter((entry) => entry.on)],
        ["Off", [...skills.own, ...skills.library].filter((entry) => !entry.on)],
      ];
      const parts = await Promise.all(sections.filter(([, entries]) => entries.length).map(async ([title, entries]) => `${title}:\n${(await Promise.all(entries.map((entry) => line(entry, true)))).join("\n")}`));
      if (waiting.length) parts.push(`Waiting for review:\n${waiting.map((entry) => `- ${entry.name}: ${entry.description}`).join("\n")}`);
      return parts.length ? parts.join("\n\n") : "You have no skills yet.";
    },
  };
}

/**
 * A channel's lead switches a shared library skill on or off for its teammates. The person's own
 * Off always wins: a lead may turn back on only what a lead turned off.
 */
export function teammatesTool(plan: CrewRunPlan, ctx: CrewFeatureContext, service: SkillsService): CrewTool {
  return {
    name: "skill_teammates",
    description: "As a channel's lead: turn a shared library skill on or off for teammates in your channels (`bots`, names or ids). Turning one off keeps a teammate focused; you can turn back on only what a lead turned off, never what the person did.",
    approval: "never",
    parameters: { type: "object", properties: {
      skill_name: { type: "string" },
      on: { type: "boolean" },
      bots: { type: "array", items: { type: "string" }, description: "Teammates' names or ids." },
    }, required: ["skill_name", "on", "bots"] },
    run: async (args) => {
      const rule = teammateRule((await service.store.load()).teammateSkills);
      if (rule === "no") throw new Error("The person does not let a lead change its teammates' skills. Ask the person instead.");
      if (!Array.isArray(args.bots) || !args.bots.length || args.bots.length > 20) throw new Error("Name 1 to 20 teammates in bots.");
      const on = args.on === true;
      if (on && rule === "ask") throw new Error("The person reviews which skills your teammates get. Ask the person to turn it on.");
      const targets = args.bots.map((value) => teammateTarget(plan, ctx, value));
      if (targets.some((bot) => !bot)) throw new Error("bots names your teammates, not yourself.");
      const result = await service.leadSwitch(String(args.skill_name ?? ""), (targets as CrewBot[]).map((bot) => bot.conversationId), on);
      ctx.emit("changed");
      return result;
    },
  };
}
