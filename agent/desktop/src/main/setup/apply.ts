import { crewAgentName } from "../../shared.js";
import { itemId, type Existing } from "./plan.js";
import type { ApplyResult, BundleAutomation, BundleBot, BundleChannel, BundleConnector, BundleMemory, BundleSettings, BundleSkill, Choice, ItemGroup, PlanChoices, SetupBundle } from "./types.js";

/**
 * Where an import writes: the classic app (instructions, skills, connectors, settings) or Crew (also
 * bots, memory, automations and channels). Every skill and connector lands switched off; automations
 * land paused. `replace` overwrites what has that name; otherwise a name already taken gets a free one.
 */
export interface SetupTarget {
  existing(): Promise<Existing>;
  /** Adds a skill switched off (to a bot's own skills when `botId` is set, Crew only). Returns the name it got. */
  addSkill(skill: BundleSkill, options: { replace: boolean; botId?: string }): Promise<string>;
  /** Adds a connector switched off. Returns its id and whether it needs a key or a sign-in to work. */
  addConnector(connector: BundleConnector, options: { replace: boolean }): Promise<{ id: string; name: string; needsSignIn: boolean }>;
  /** Appends to the standing instructions (classic) or the About memory (Crew), under a heading naming where it came from. */
  addInstructions(text: string, origin: string): Promise<void>;
  /** Appends to what every bot knows about the person (Crew), or to the instructions (classic). */
  addPerson(text: string): Promise<void>;
  applySettings?(settings: BundleSettings): Promise<void>;
  crew?: {
    /** Creates a bot, or overwrites `replaceId`. Model ids we do not serve fall back to the default model. */
    saveBot(bot: BundleBot, options: { replaceId?: string; name: string }): Promise<{ id: string; name: string }>;
    setConnectors(botId: string, connectorIds: string[]): Promise<void>;
    writeMemory(botId: string, memory: BundleMemory, replace: boolean): Promise<void>;
    addAutomation(automation: BundleAutomation, botId: string, options: { replace: boolean; name: string }): Promise<void>;
    saveChannel(channel: BundleChannel, ids: { leadId: string; memberIds: string[] }, options: { replace: boolean; name: string }): Promise<void>;
  };
}

/** The first free name: "Name", then "Name 2", "Name 3"... (skills and connectors: "name-2"). */
export function freeName(name: string, taken: (candidate: string) => boolean, slug = false): string {
  if (!taken(name)) return name;
  for (let n = 2; n < 1000; n++) {
    const candidate = slug ? `${name.slice(0, 28)}-${n}` : `${name} ${n}`;
    if (!taken(candidate)) return candidate;
  }
  throw new Error(`Too many copies of ${name}.`);
}

/** Applies the person's choices to a bundle. One failed item is reported and the rest go on. */
export async function applyBundle(bundle: SetupBundle, choices: PlanChoices["choices"], target: SetupTarget): Promise<ApplyResult> {
  const here = await target.existing();
  const result: ApplyResult = { added: [], replaced: [], skipped: [], needsSignIn: [] };
  const choiceOf = (group: ItemGroup, index: number): Choice => choices[itemId(group, index)] ?? "skip";
  const crew = here.variant === "crew" ? target.crew : undefined;
  const record = (group: ItemGroup, name: string, choice: Choice) => (choice === "replace" ? result.replaced : result.added).push({ group, name });
  const run = async (group: ItemGroup, name: string, choice: Choice, action: () => Promise<void>) => {
    if (choice === "skip") return;
    try { await action(); record(group, name, choice); }
    catch (error) { result.skipped.push({ group, name, reason: (error as Error).message }); }
  };

  if (bundle.settings && target.applySettings) await run("settings", "settings", choiceOf("settings", 0), () => target.applySettings!(bundle.settings!));
  for (const [index, entry] of bundle.instructions.entries()) await run("instructions", entry.origin, choiceOf("instructions", index), () => target.addInstructions(entry.text, entry.origin));
  if (bundle.person?.trim()) await run(crew ? "memory" : "instructions", "about", choiceOf(crew ? "memory" : "instructions", -1), () => target.addPerson(bundle.person!));

  // Connectors first, so a bot can be given the ones it lists.
  const connectorIds = new Map<string, string>();
  const takenConnectors = new Set(here.connectors.map((entry) => entry.name.toLowerCase()));
  for (const [index, connector] of bundle.connectors.entries()) {
    const choice = choiceOf("connectors", index);
    await run("connectors", connector.name, choice, async () => {
      const name = choice === "keepBoth" ? freeName(connector.name, (candidate) => takenConnectors.has(candidate.toLowerCase()), true) : connector.name;
      const added = await target.addConnector({ ...connector, name, ...(connector.spec ? { spec: { ...connector.spec, name } } : {}) }, { replace: choice === "replace" });
      takenConnectors.add(name.toLowerCase());
      connectorIds.set(connector.name, added.id);
      if (added.needsSignIn) result.needsSignIn.push({ id: added.id, name: added.name });
    });
  }
  for (const entry of here.connectors) if (!connectorIds.has(entry.name)) connectorIds.set(entry.name, entry.id);

  const botIds = new Map<string, string>();
  for (const bot of here.bots) botIds.set(crewAgentName(bot), bot.id);
  if (crew) {
    const takenBots = new Set(here.bots.map((bot) => crewAgentName(bot)));
    for (const [index, bot] of bundle.bots.entries()) {
      const choice = choiceOf("bots", index);
      await run("bots", bot.name, choice, async () => {
        const name = choice === "keepBoth" ? freeName(bot.name, (candidate) => takenBots.has(crewAgentName({ name: candidate }))) : bot.name;
        const replaceId = choice === "replace" ? botIds.get(crewAgentName(bot)) : undefined;
        const saved = await crew.saveBot(bot, { name, ...(replaceId ? { replaceId } : {}) });
        takenBots.add(crewAgentName(saved));
        botIds.set(crewAgentName(bot), saved.id);
        result.firstBot ??= saved.id;
        // A bot keeps the connectors it lists that exist here (imported now, or already set up).
        const known = new Set([...connectorIds.values(), ...here.connectors.map((entry) => entry.id)]);
        const ids = [...new Set(bot.connectors.map((entry) => connectorIds.get(entry) ?? entry))].filter((id) => known.has(id));
        if (ids.length) await crew.setConnectors(saved.id, ids);
      });
    }
    for (const [index, bot] of bundle.bots.entries()) {
      if (!bot.memory) continue;
      const choice = choiceOf("memory", index);
      const botId = botIds.get(crewAgentName(bot));
      if (choice !== "skip" && !botId) { result.skipped.push({ group: "memory", name: bot.name, reason: "Its bot was not imported." }); continue; }
      await run("memory", bot.name, choice, () => crew.writeMemory(botId!, bot.memory!, choice === "replace"));
    }
  }

  const takenSkills = new Set(here.skills.map((skill) => skill.name));
  for (const [index, skill] of bundle.skills.entries()) {
    const choice = choiceOf("skills", index);
    const botId = crew && skill.bot ? botIds.get(crewAgentName({ name: skill.bot })) : undefined;
    if (crew && skill.bot && !botId && choice !== "skip") { result.skipped.push({ group: "skills", name: skill.draft.name, reason: "Its bot was not imported." }); continue; }
    await run("skills", skill.draft.name, choice, async () => {
      const name = choice === "keepBoth" && !botId ? freeName(skill.draft.name, (candidate) => takenSkills.has(candidate), true) : skill.draft.name;
      const added = await target.addSkill({ ...skill, draft: { ...skill.draft, name } }, { replace: choice === "replace", ...(botId ? { botId } : {}) });
      if (!botId) takenSkills.add(added);
    });
  }

  if (crew) {
    const takenChannels = new Set(here.channels.map((name) => name.toLowerCase()));
    for (const [index, channel] of bundle.channels.entries()) {
      const choice = choiceOf("channels", index);
      const id = (name: string) => botIds.get(crewAgentName({ name }));
      const leadId = id(channel.lead);
      const memberIds = channel.members.map(id).filter((entry): entry is string => !!entry);
      if (choice !== "skip" && (!leadId || !memberIds.length)) { result.skipped.push({ group: "channels", name: channel.name, reason: "Its bots were not imported." }); continue; }
      await run("channels", channel.name, choice, () => crew.saveChannel(channel, { leadId: leadId!, memberIds }, {
        replace: choice === "replace", name: choice === "keepBoth" ? freeName(channel.name, (candidate) => takenChannels.has(candidate.toLowerCase())) : channel.name,
      }));
    }
    const takenAutomations = new Set(here.automations.map((name) => name.toLowerCase()));
    for (const [index, automation] of bundle.automations.entries()) {
      const choice = choiceOf("automations", index);
      const botId = botIds.get(crewAgentName({ name: automation.bot }));
      if (choice !== "skip" && !botId) { result.skipped.push({ group: "automations", name: automation.name, reason: "Its bot was not imported." }); continue; }
      await run("automations", automation.name, choice, async () => {
        const name = choice === "keepBoth" ? freeName(automation.name, (candidate) => takenAutomations.has(candidate.toLowerCase())) : automation.name;
        await crew.addAutomation(automation, botId!, { replace: choice === "replace", name });
        takenAutomations.add(name.toLowerCase());
      });
    }
  }
  return result;
}
