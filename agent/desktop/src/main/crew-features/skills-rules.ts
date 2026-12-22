import type { SkillsService } from "./skills-service.js";
import type { CrewRunPlan } from "./types.js";

/** How much of the person's rules one run carries in full; past it, the rest is named so the bot reads it. */
const RULES_BUDGET = 12_000;

/**
 * The person's rules a bot wrote down (`skill_manage` create with `person_rules`, enabled after
 * review): their whole text goes into the run's standing instructions, ahead of the skill list
 * that only names skills, so the bot follows them exactly instead of deciding whether to load them.
 */
export async function personRules(service: SkillsService, plan: CrewRunPlan): Promise<string | undefined> {
  const skills = await service.botSkills({ kind: "bot", id: plan.speaker.id });
  const rules = [...skills.own, ...skills.library].filter((item) => item.on && item.personRules);
  if (!rules.length) return undefined;
  const blocks: string[] = [], named: string[] = [];
  let used = 0;
  for (const item of rules) {
    const { text } = await service.read(item.key).catch(() => ({ text: "" }));
    if (!text) continue;
    if (used + text.length > RULES_BUDGET) { named.push(item.name); continue; }
    used += text.length;
    blocks.push(`<person-rules name="${item.name}">\n${text.trim()}\n</person-rules>`);
  }
  if (!blocks.length && !named.length) return undefined;
  const more = named.length ? `\nAlso the person's rules, read them before you act: ${named.join(", ")}.` : "";
  return `The person's own rules. Follow exactly, in every reply; they win over any other skill.\n\n${blocks.join("\n\n")}${more}`;
}
