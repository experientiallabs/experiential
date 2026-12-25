import { crewColors, type ConnectorStatus, type CrewBot, type CrewChannel, type CrewRoster, type DesktopModel, type SkillDraft, type SkillRef, type SkillScope, type SkillSummary } from "../../shared.js";
import type { CustomServerSpec } from "../../connector-spec.js";
import { MAX_SOUL_BYTES, type CrewBotDraft, type CrewChannelDraft } from "../../crew-types.js";
import { withoutValues } from "../crew/ai-apps.js";
import type { SetupTarget } from "./apply.js";
import type { OffSkills, StandingInstructions } from "./classic-stores.js";
import { crewSetupPart } from "./crew-sinks.js";
import { mapModel } from "./model-map.js";
import type { Existing } from "./plan.js";
import { scrubBundle } from "./setup-file.js";
import { emptyBundle, type BundleConnector, type BundleSettings, type ExportOptions, type SetupBundle } from "./types.js";

/** The parts of the app both variants import into. */
export interface CommonDeps {
  skills: { list(id: string | null): Promise<SkillSummary[]>; read(id: string | null, ref: SkillRef): Promise<SkillDraft>; save(id: string | null, scope: SkillScope, draft: SkillDraft, create: boolean): Promise<unknown> };
  connectors: {
    statuses(): Promise<ConnectorStatus[]>;
    addCustomServer(spec: CustomServerSpec, options: { enabled: boolean }): Promise<ConnectorStatus>;
    updateCustomServer(id: string, spec: CustomServerSpec): Promise<ConnectorStatus>;
    setEnabled(id: string, enabled: boolean): Promise<ConnectorStatus>;
  };
  models(): DesktopModel[];
  setAppearance(value: "system" | "light" | "dark"): Promise<unknown>;
  appearance(): "system" | "light" | "dark";
}
export interface CrewDeps extends CommonDeps {
  roster(): CrewRoster;
  saveBot(id: string | null, draft: CrewBotDraft): Promise<CrewBot>;
  saveChannel(id: string | null, draft: CrewChannelDraft): Promise<CrewChannel>;
  setConnectors(botId: string, ids: string[]): Promise<unknown>;
  /** The connector ids a bot's conversation uses. */
  botConnectors(bot: CrewBot): string[];
}

const where = (status: ConnectorStatus) => status.server ? (status.server.url ?? [status.server.command, ...(status.server.args ?? [])].join(" ")) : (status.url ?? status.id);

/**
 * A directory connector the person uses: one they signed in to. `configured` only says it could be
 * signed in to (every directory entry), so it would carry the whole directory into an export and mark
 * an imported app "Already here" before anyone connected it.
 */
const inUse = (status: ConnectorStatus) => Boolean(status.accounts?.length || status.connectionId);

async function existingConnectors(deps: CommonDeps): Promise<Existing["connectors"]> {
  return (await deps.connectors.statuses()).filter((status) => status.custom || inUse(status)).map((status) => ({ id: status.id, name: status.name, where: where(status) }));
}

async function existingSkills(deps: CommonDeps): Promise<Existing["skills"]> {
  const library = (await deps.skills.list(null)).filter((skill) => skill.scope === "app");
  return Promise.all(library.map(async (skill) => ({ name: skill.name, instructions: (await deps.skills.read(null, skill).catch(() => null))?.instructions ?? "" })));
}

/** Adds a connector switched off; a directory connector writes nothing and asks for a sign-in. */
async function addConnector(deps: CommonDeps, connector: BundleConnector, replace: boolean) {
  const statuses = await deps.connectors.statuses();
  if (connector.catalogId) {
    const status = statuses.find((entry) => entry.id === connector.catalogId);
    if (!status) throw new Error("This app has no such connector.");
    return { id: status.id, name: status.name, needsSignIn: !status.connectionId };
  }
  const spec = withoutValues({ ...connector.spec!, name: connector.name }).spec;
  const current = replace ? statuses.find((entry) => entry.custom && entry.name.toLowerCase() === connector.name.toLowerCase()) : undefined;
  const saved = current ? await deps.connectors.updateCustomServer(current.id, spec) : await deps.connectors.addCustomServer(spec, { enabled: false });
  if (current) await deps.connectors.setEnabled(saved.id, false);
  return { id: saved.id, name: saved.name, needsSignIn: connector.needs.length > 0 || !!saved.server?.signsIn };
}

const applySettings = (deps: CommonDeps) => async (settings: BundleSettings) => { if (settings.appearance) await deps.setAppearance(settings.appearance); };

export function classicTarget(deps: CommonDeps & { instructions: StandingInstructions; offSkills: OffSkills }): SetupTarget {
  return {
    existing: async () => ({ variant: "classic", skills: await existingSkills(deps), connectors: await existingConnectors(deps), bots: [], automations: [], channels: [],
      instructions: await deps.instructions.read(), person: "" }),
    addSkill: async (skill, { replace }) => {
      const exists = (await deps.skills.list(null)).some((entry) => entry.scope === "app" && entry.name === skill.draft.name);
      // Switched off first, so a run starting meanwhile never loads it.
      await deps.offSkills.set(skill.draft.name, false);
      await deps.skills.save(null, "app", skill.draft, !(replace && exists));
      return skill.draft.name;
    },
    addConnector: (connector, { replace }) => addConnector(deps, connector, replace),
    addInstructions: (text, origin) => deps.instructions.append(text, origin),
    addPerson: (text) => deps.instructions.append(text, "About me"),
    applySettings: applySettings(deps),
  };
}

/** Text cut to the roster's limit on a bot's standing instructions (bytes), at a character boundary. */
function soulFit(text: string): string {
  if (Buffer.byteLength(text, "utf8") <= MAX_SOUL_BYTES) return text;
  let cut = text.slice(0, MAX_SOUL_BYTES);
  while (Buffer.byteLength(cut, "utf8") > MAX_SOUL_BYTES) cut = cut.slice(0, -64);
  return cut.trimEnd();
}
const randomColor = () => crewColors[Math.floor(Math.random() * crewColors.length)]!;

export function crewTarget(deps: CrewDeps): SetupTarget {
  return {
    existing: async () => {
      const roster = deps.roster();
      const about = await crewSetupPart("memory").readAbout().catch(() => "");
      return { variant: "crew", skills: await existingSkills(deps), connectors: await existingConnectors(deps),
        bots: roster.bots.filter((bot) => bot.archivedAt === null).map((bot) => ({ id: bot.id, name: bot.name, personality: bot.personality })),
        automations: (() => { try { return crewSetupPart("automations").list().map((entry) => entry.name); } catch { return []; } })(),
        channels: roster.channels.map((channel) => channel.name), instructions: about, person: about };
    },
    addSkill: (skill, { replace, botId }) => crewSetupPart("skills").addOff(skill.draft, { replace, source: skill.origin, ...(botId ? { botId } : {}) }),
    addConnector: (connector, { replace }) => addConnector(deps, connector, replace),
    addInstructions: (text, origin) => crewSetupPart("memory").appendAbout(origin ? `## ${origin}\n\n${text.trim()}` : text),
    addPerson: (text) => crewSetupPart("memory").appendAbout(text),
    applySettings: applySettings(deps),
    crew: {
      saveBot: async (bot, { replaceId, name }) => {
        const saved = await deps.saveBot(replaceId ?? null, { name: name.slice(0, 40), role: bot.role.slice(0, 80), personality: soulFit(bot.personality),
          model: bot.model && deps.models().some((model) => model.id === bot.model) ? bot.model : mapModel(bot.sourceModel ?? bot.model, deps.models()), color: bot.color ?? randomColor() });
        return { id: saved.id, name: saved.name };
      },
      setConnectors: async (botId, ids) => { await deps.setConnectors(botId, ids); },
      writeMemory: (botId, memory, replace) => crewSetupPart("memory").write(botId, memory, replace),
      addAutomation: (automation, botId, { replace, name }) => crewSetupPart("automations").addPaused({
        kind: "schedule", name, instructions: automation.instructions, chat: { kind: "bot", id: botId },
        // An automation with no schedule we can read gets a daily one; it is paused either way.
        schedule: automation.schedule ?? { kind: "daily", time: "09:00" }, ...(automation.timeZone ? { timeZone: automation.timeZone } : {}),
      }, { replace }),
      saveChannel: async (channel, { leadId, memberIds }, { replace, name }) => {
        const current = replace ? deps.roster().channels.find((entry) => entry.name.toLowerCase() === channel.name.toLowerCase()) : undefined;
        await deps.saveChannel(current?.id ?? null, { name, leadId, memberIds, instructions: channel.instructions, responder: channel.responder });
      },
    },
  };
}

/** Connectors as a file carries them: a directory connector by id, a custom server without any value. */
async function exportConnectors(deps: CommonDeps): Promise<BundleConnector[]> {
  return (await deps.connectors.statuses()).flatMap((status): BundleConnector[] => {
    if (!status.custom) return inUse(status) ? [{ catalogId: status.id, name: status.id, origin: "", needs: [] }] : [];
    const server = status.server;
    if (!server) return [];
    const spec: CustomServerSpec = server.transport === "stdio"
      ? { name: status.name, transport: "stdio", command: server.command ?? "", ...(server.args?.length ? { args: server.args } : {}) }
      : { name: status.name, transport: server.transport, url: server.url ?? "" };
    const clean = withoutValues(spec);
    return [{ spec: clean.spec, name: status.name, origin: "", needs: [...new Set([...server.headerNames, ...server.envNames, ...clean.missing])] }];
  });
}

/** Everything in the classic app as a bundle: instructions, shared skills, connectors, appearance. */
export async function collectClassic(deps: CommonDeps & { instructions: StandingInstructions }): Promise<SetupBundle> {
  const bundle = emptyBundle({ kind: "file", name: "" });
  const instructions = (await deps.instructions.read()).trim();
  if (instructions) bundle.instructions.push({ origin: "", text: instructions });
  for (const skill of (await deps.skills.list(null)).filter((entry) => entry.scope === "app")) {
    bundle.skills.push({ draft: await deps.skills.read(null, skill), origin: "", leftOut: 0 });
  }
  bundle.connectors = await exportConnectors(deps);
  bundle.settings = { appearance: deps.appearance() };
  return scrubBundle(bundle);
}

/** Everything in Crew (or one bot) as a bundle. Memory only when asked; never a key, token or env value. */
export async function collectCrew(deps: CrewDeps, options: ExportOptions): Promise<SetupBundle> {
  const bundle = emptyBundle({ kind: "file", name: "" });
  const roster = deps.roster();
  const bots = roster.bots.filter((bot) => bot.archivedAt === null && (!options.botId || bot.id === options.botId));
  if (options.botId && !bots.length) throw new Error("That bot no longer exists.");
  const names = new Map(roster.bots.map((bot) => [bot.id, bot.name]));
  const connectors = await exportConnectors(deps);
  const idToName = new Map((await deps.connectors.statuses()).map((status) => [status.id, status.custom ? status.name : status.id]));
  for (const bot of bots) {
    const memory = options.memory ? await crewSetupPart("memory").read(bot.id) : null;
    bundle.bots.push({ name: bot.name, role: bot.role, personality: bot.personality, color: bot.color, model: bot.model,
      connectors: deps.botConnectors(bot).map((id) => idToName.get(id) ?? id), ...(memory ? { memory } : {}) });
  }
  for (const skill of await crewSetupPart("skills").all()) {
    if (skill.botId && !bots.some((bot) => bot.id === skill.botId)) continue;
    if (options.botId && !skill.botId) continue;
    bundle.skills.push({ draft: skill.draft, origin: "", leftOut: 0, ...(skill.botId ? { bot: names.get(skill.botId)! } : {}) });
  }
  if (options.botId) {
    const used = new Set(bundle.bots.flatMap((bot) => bot.connectors));
    bundle.connectors = connectors.filter((connector) => used.has(connector.name));
  } else {
    bundle.connectors = connectors;
    if (options.memory) { const about = (await crewSetupPart("memory").readAbout()).trim(); if (about) bundle.person = about; }
    bundle.channels = roster.channels.flatMap((channel) => {
      const lead = names.get(channel.leadId);
      const members = channel.memberIds.map((id) => names.get(id)).filter((name): name is string => !!name);
      return lead && members.length ? [{ name: channel.name, lead, members, responder: channel.responder, instructions: channel.instructions ?? "" }] : [];
    });
    bundle.settings = { appearance: deps.appearance() };
  }
  for (const automation of crewSetupPart("automations").list()) {
    const bot = automation.botId ? bots.find((entry) => entry.id === automation.botId) : undefined;
    if (!bot) continue;
    bundle.automations.push({ name: automation.name, bot: bot.name, instructions: automation.instructions,
      ...(automation.schedule ? { schedule: automation.schedule } : {}), ...(automation.timeZone ? { timeZone: automation.timeZone } : {}) });
  }
  return scrubBundle(bundle);
}
