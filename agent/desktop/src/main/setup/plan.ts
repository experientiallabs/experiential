import { randomUUID } from "node:crypto";
import { crewAgentName } from "../../shared.js";
import { CREW_ONLY_GROUPS, type ItemGroup, type ItemState, type PlanItem, type SetupBundle, type SetupPlan } from "./types.js";

/** What is already here, as the review compares it: names, and the text that decides "the same". */
export interface Existing {
  variant: "classic" | "crew";
  skills: { name: string; instructions: string }[];
  /** Custom servers and directory connectors that are set up. */
  connectors: { id: string; name: string; where?: string }[];
  bots: { id: string; name: string; personality: string }[];
  automations: string[];
  channels: string[];
  /** Standing instructions (classic) or the About memory (Crew). */
  instructions: string;
  person: string;
}

const same = (a: string, b: string) => a.replace(/\s+/g, " ").trim() === b.replace(/\s+/g, " ").trim();
const firstLine = (text: string, max = 80) => { const line = (text.trim().split("\n").find((entry) => entry.replace(/^[#>*\-\s]+/, "").trim()) ?? "").replace(/^[#>*\-\s]+/, "").trim(); return line.length > max ? `${line.slice(0, max - 1)}…` : line; };
const lower = (text: string) => text.trim().toLowerCase();

/** Item ids are stable per bundle: the group and the item's index there. */
export const itemId = (group: ItemGroup, index: number) => `${group}:${index}`;

/**
 * The review: one item per thing a bundle holds, marked new, already here (the same), or a conflict
 * (something different here has its name). Unsupported groups (classic, a Crew-only group) are listed
 * unchecked with `unsupported`, so the review can say they open in Crew.
 */
export function planOf(bundle: SetupBundle, here: Existing, token: string = randomUUID()): SetupPlan {
  const items: PlanItem[] = [];
  const push = (group: ItemGroup, index: number, name: string, detail: string, state: ItemState, extra: Partial<PlanItem> = {}) => {
    const unsupported = here.variant === "classic" && CREW_ONLY_GROUPS.has(group);
    items.push({ id: itemId(group, index), group, name, detail, state, checked: !unsupported && state !== "same", ...(unsupported ? { unsupported } : {}), ...extra });
  };
  const botNames = new Map(here.bots.map((bot) => [crewAgentName(bot), bot]));
  bundle.bots.forEach((bot, index) => {
    const there = botNames.get(crewAgentName(bot));
    const state: ItemState = !there ? "new" : same(there.personality, bot.personality) ? "same" : "conflict";
    push("bots", index, bot.name, bot.role || firstLine(bot.personality, 60), state);
  });
  bundle.bots.forEach((bot, index) => {
    if (!bot.memory || (!bot.memory.main.trim() && !bot.memory.topics.length)) return;
    const lines = bot.memory.main.split("\n").filter((line) => line.trim()).length + bot.memory.topics.length;
    push("memory", index, bot.name, `${lines}`, "new");
  });
  if (bundle.person?.trim()) {
    // About you: in Crew the memory every bot reads; in classic it joins Your instructions.
    const group: ItemGroup = here.variant === "crew" ? "memory" : "instructions";
    const already = here.variant === "crew" ? here.person : here.instructions;
    push(group, -1, "about", firstLine(bundle.person), already.includes(bundle.person.trim()) ? "same" : "new");
  }
  bundle.instructions.forEach((entry, index) => {
    push("instructions", index, entry.origin, firstLine(entry.text), here.instructions.includes(entry.text.trim()) ? "same" : "new");
  });
  const skills = new Map(here.skills.map((skill) => [skill.name, skill]));
  bundle.skills.forEach((skill, index) => {
    // A bot's own skill is compared with the library only when it goes there (classic, or a skill of no bot).
    const there = skill.bot && here.variant === "crew" ? undefined : skills.get(skill.draft.name);
    const state: ItemState = !there ? "new" : same(there.instructions, skill.draft.instructions) ? "same" : "conflict";
    push("skills", index, skill.draft.name, skill.bot && here.variant === "crew" ? skill.bot : skill.draft.description ? firstLine(skill.draft.description, 60) : skill.origin, state);
  });
  bundle.connectors.forEach((connector, index) => {
    const where = connector.catalogId ?? connector.spec?.url ?? [connector.spec?.command, ...(connector.spec?.args ?? [])].filter(Boolean).join(" ");
    const there = here.connectors.find((entry) => lower(entry.name) === lower(connector.name) || entry.id === connector.catalogId);
    const state: ItemState = !there ? "new" : (there.where && there.where === where) || there.id === connector.catalogId ? "same" : "conflict";
    // A directory connector named by its own id ("slack slack") needs no second word.
    const detail = connector.catalogId && lower(connector.name) === connector.catalogId ? "" : firstLine(where, 60);
    push("connectors", index, connector.name, detail, state, connector.needs.length || connector.catalogId ? { needsSignIn: true } : {});
  });
  const automations = new Set(here.automations.map(lower));
  bundle.automations.forEach((automation, index) => {
    push("automations", index, automation.name, automation.bot, automations.has(lower(automation.name)) ? "conflict" : "new");
  });
  const channels = new Set(here.channels.map(lower));
  bundle.channels.forEach((channel, index) => {
    push("channels", index, channel.name, [channel.lead, ...channel.members].join(", "), channels.has(lower(channel.name)) ? "conflict" : "new");
  });
  if (bundle.settings && Object.keys(bundle.settings).length) {
    push("settings", 0, "settings", Object.entries(bundle.settings).map(([key, value]) => `${key}: ${value}`).join(", "), "new");
  }
  return { token, source: bundle.source, items, secretsLeftOut: bundle.secretsLeftOut, notes: bundle.notes };
}
