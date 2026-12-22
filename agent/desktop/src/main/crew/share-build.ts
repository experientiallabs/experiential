import { crewAgentName, type ConnectorStatus, type CrewBot, type CrewChannel, type CrewRoster, type DesktopModel, type SkillDraft } from "../../shared.js";
import { skillFiles } from "../crew-features/skills-text.js";
import { CUSTOM_CONNECTOR_ID } from "../../connector-directory.js";
import type { CrewAppServices } from "../crew-features/services.js";
import { defaultNotes, MAX_SKILLS_PER_BOT, scrubFile, type CrewFile, type CrewFileBot, type CrewFileKind } from "./share-format.js";

/** What to export: one bot, one channel with its bots, or the whole roster (or chosen parts of it). */
export type ExportTarget =
  | { kind: "bot"; id: string }
  | { kind: "channel"; id: string }
  | { kind: "team"; name?: string; botIds?: string[]; channelIds?: string[] };

/**
 * A bot's file entry: its profile, its skills (its own, then the shared library skills it uses, so
 * the bot works the same wherever it is imported), and the connectors it uses (ids only).
 */
async function fileBot(bot: CrewBot, app: CrewAppServices): Promise<CrewFileBot> {
  const conversation = app.conversation(bot.conversationId);
  const own = (await app.skills.list(bot.conversationId)).filter((skill) => skill.scope === "chat");
  const shared = (await app.skills.shared?.(bot.conversationId) ?? []).filter((skill) => !own.some((entry) => entry.name === skill.name));
  const skills: SkillDraft[] = [];
  // A file holds a bot's first MAX_SKILLS_PER_BOT skills; its own come first.
  for (const skill of [...own, ...shared].slice(0, MAX_SKILLS_PER_BOT)) skills.push(await app.skills.read(bot.conversationId, skill));
  return { name: bot.name, role: bot.role, personality: bot.personality, color: bot.color, model: bot.model,
    // Only connectors anyone can connect travel: a custom server's id names this computer's own setup.
    connectors: [...new Set((conversation.connectors ?? []).map((account) => account.id).filter((id) => !CUSTOM_CONNECTOR_ID.test(id)))], skills };
}

/** Builds a Crew file from the roster, scrubbed of credentials. `removed` counts what was taken out. */
export async function buildCrewFile(target: ExportTarget, roster: CrewRoster, app: CrewAppServices): Promise<{ file: CrewFile; removed: number }> {
  const botById = (id: string) => roster.bots.find((bot) => bot.id === id) ?? (() => { throw new Error("This bot no longer exists."); })();
  let kind: CrewFileKind = target.kind;
  let name: string;
  let bots: CrewBot[];
  let channels: CrewChannel[];
  if (target.kind === "bot") {
    const bot = botById(target.id);
    name = bot.name; bots = [bot]; channels = [];
  } else if (target.kind === "channel") {
    const channel = roster.channels.find((entry) => entry.id === target.id);
    if (!channel) throw new Error("This channel no longer exists.");
    name = channel.name; channels = [channel];
    bots = [channel.leadId, ...channel.memberIds].map(botById);
  } else {
    kind = "team";
    channels = target.channelIds ? target.channelIds.map((id) => roster.channels.find((entry) => entry.id === id) ?? (() => { throw new Error("A chosen channel no longer exists."); })()) : roster.channels;
    const wanted = new Set(target.botIds ?? roster.bots.map((bot) => bot.id));
    for (const channel of channels) for (const id of [channel.leadId, ...channel.memberIds]) wanted.add(id);
    bots = roster.bots.filter((bot) => wanted.has(bot.id));
    if (!bots.length) throw new Error("Add a bot before exporting your team.");
    name = (target.name ?? "My crew").trim().slice(0, 60) || "My crew";
  }
  const entries = await Promise.all(bots.map((bot) => fileBot(bot, app)));
  const nameOf = (id: string) => botById(id).name;
  const file: CrewFile = {
    kind, name, description: "", notes: "", bots: entries,
    channels: channels.map((channel) => ({ name: channel.name, lead: nameOf(channel.leadId), members: channel.memberIds.map(nameOf), responder: channel.responder, instructions: channel.instructions })),
  };
  file.notes = defaultNotes(file);
  const { file: scrubbed, count } = scrubFile(file);
  return { file: scrubbed, removed: count };
}

/** One bot an import would add (or, when applying, update). */
export interface PlannedBot {
  /** The bot's name in the file. */
  source: string;
  name: string;
  /** Adding: renamed because a bot already uses the name. Applying: an existing bot of this name is updated. */
  action: "add" | "rename" | "update" | "unchanged";
  existingId?: string;
  role: string;
  color: CrewBot["color"];
  personality: string;
  model: string;
  /** Set when the file's model is not in this account's catalog. */
  modelNote?: string;
  /** `files`: the files a skill carries besides its SKILL.md (its references), listed in the review. */
  skills: { name: string; description: string; manualOnly: boolean; files: string[] }[];
  connectors: { id: string; name: string; connected: boolean }[];
}
export interface PlannedChannel {
  source: string;
  name: string;
  action: "add" | "rename" | "update" | "unchanged";
  existingId?: string;
  lead: string;
  members: string[];
  responder: CrewChannel["responder"];
  instructions: string;
}
/** What an import or apply will do, shown on the review screen before anything changes. */
export interface ImportPlan {
  kind: CrewFileKind;
  name: string;
  description: string;
  notes: string;
  mode: "add" | "apply";
  bots: PlannedBot[];
  channels: PlannedChannel[];
  /** Credentials the import removed from the file's text. */
  removedSecrets: number;
  /** Apply with prune: bots and channels this roster has that the file does not name; removed last. */
  removals?: { kind: "bot" | "channel"; id: string; name: string }[];
}

/** The bots and channels a file does not name, for `apply --prune`. A removal cannot be undone. */
export function pruneList(plan: ImportPlan, roster: CrewRoster): NonNullable<ImportPlan["removals"]> {
  const bots = new Set(plan.bots.flatMap((bot) => bot.existingId ? [bot.existingId] : []));
  const channels = new Set(plan.channels.flatMap((channel) => channel.existingId ? [channel.existingId] : []));
  return [
    ...roster.channels.filter((channel) => !channels.has(channel.id)).map((channel) => ({ kind: "channel" as const, id: channel.id, name: channel.name })),
    ...roster.bots.filter((bot) => !bots.has(bot.id)).map((bot) => ({ kind: "bot" as const, id: bot.id, name: bot.name })),
  ];
}

function freeName(base: string, taken: Set<string>, limit: number): string {
  if (!taken.has(crewAgentName({ name: base }))) return base;
  const stem = base.replace(/ \d+$/, "").slice(0, limit - 3);
  let number = 2;
  while (taken.has(crewAgentName({ name: `${stem} ${number}` }))) number += 1;
  return `${stem} ${number}`;
}

/** The account's default model: experiential-large when listed, else the first. */
export function defaultModel(models: readonly DesktopModel[]): string {
  return models.find((model) => model.id === "experiential-large")?.id ?? models[0]?.id ?? "";
}

/**
 * The review of a file against this roster. `add` (Import, templates) always creates new bots and
 * channels with fresh ids, renaming on a clash. `apply` (the CLI) updates the bots and channels that
 * already carry a file name and creates the rest, so applying the same file twice changes nothing.
 */
export function planImport(source: CrewFile, roster: CrewRoster, models: readonly DesktopModel[], connectors: readonly ConnectorStatus[], mode: "add" | "apply"): ImportPlan {
  const { file, count } = scrubFile(source);
  const fallback = defaultModel(models);
  if (!fallback) throw new Error("Sign in to choose models for the imported bots.");
  const taken = new Set(roster.bots.map((bot) => crewAgentName(bot)));
  const finalName = new Map<string, string>();
  const bots = file.bots.map((bot): PlannedBot => {
    const existing = mode === "apply" ? roster.bots.find((entry) => crewAgentName(entry) === crewAgentName(bot)) : undefined;
    const listed = bot.model && models.some((model) => model.id === bot.model);
    const model = listed ? bot.model! : fallback;
    let name = bot.name;
    let action: PlannedBot["action"] = "add";
    if (existing) {
      name = existing.name;
      const same = existing.role === bot.role && existing.personality === bot.personality && existing.color === bot.color && existing.model === model;
      action = same && !bot.skills.length ? "unchanged" : "update";
    } else {
      name = freeName(bot.name, taken, 40);
      if (name !== bot.name) action = "rename";
      taken.add(crewAgentName({ name }));
    }
    finalName.set(bot.name, name);
    return {
      source: bot.name, name, action, ...(existing ? { existingId: existing.id } : {}), role: bot.role, color: bot.color, personality: bot.personality, model,
      ...(bot.model && !listed ? { modelNote: `${bot.model} is not available on this account` } : {}),
      skills: bot.skills.map((skill) => ({ name: skill.name, description: skill.description, manualOnly: skill.manualOnly === true,
        files: skillFiles(skill).slice(1).map((file) => file.path) })),
      connectors: bot.connectors.map((id) => {
        const status = connectors.find((entry) => entry.id === id);
        return { id, name: status?.name ?? id, connected: !!status?.connectionId };
      }),
    };
  });
  const channelNames = new Set(roster.channels.map((channel) => channel.name.toLowerCase()));
  const channels = file.channels.map((channel): PlannedChannel => {
    const existing = mode === "apply" ? roster.channels.find((entry) => entry.name.toLowerCase() === channel.name.toLowerCase()) : undefined;
    let name = channel.name;
    let action: PlannedChannel["action"] = existing ? "update" : "add";
    if (!existing && channelNames.has(name.toLowerCase())) {
      let number = 2;
      const stem = name.replace(/ \d+$/, "").slice(0, 56);
      while (channelNames.has(`${stem} ${number}`.toLowerCase())) number += 1;
      name = `${stem} ${number}`; action = "rename";
    }
    channelNames.add(name.toLowerCase());
    const lead = finalName.get(channel.lead)!;
    const members = channel.members.map((member) => finalName.get(member)!);
    if (existing) {
      const names = (ids: string[]) => ids.map((id) => roster.bots.find((bot) => bot.id === id)?.name ?? "");
      const same = names([existing.leadId])[0] === lead && JSON.stringify(names(existing.memberIds)) === JSON.stringify(members)
        && existing.responder === channel.responder && existing.instructions === channel.instructions;
      if (same) action = "unchanged";
    }
    return { source: channel.name, name, action, ...(existing ? { existingId: existing.id } : {}), lead, members, responder: channel.responder, instructions: channel.instructions };
  });
  return { kind: file.kind, name: file.name, description: file.description, notes: file.notes, mode, bots, channels, removedSecrets: count };
}

/** Where an import keeps skills the user has not turned on yet. */
export interface PendingSkills {
  add(botId: string, skills: readonly SkillDraft[]): Promise<void>;
  /** Puts back what `add` replaced, when an import is undone. */
  restore(botId: string, previous: readonly SkillDraft[]): Promise<void>;
  list(botId: string): Promise<SkillDraft[]>;
}

/** What an import created and changed. */
export interface ImportResult { bots: CrewBot[]; channels: CrewChannel[]; updated: number; pendingSkills: number; enabledSkills: number }

/**
 * Carries out a plan. Bots get no connector access (the user grants it on each profile), and the
 * file's skills wait to be turned on unless `enableSkills` is set. All or nothing: when a step
 * fails, every bot and channel it created is removed, every one it changed is put back, and the
 * original error is thrown.
 */
export async function applyImport(plan: ImportPlan, file: CrewFile, app: CrewAppServices, roster: () => CrewRoster, pending: PendingSkills, enableSkills: boolean): Promise<ImportResult> {
  const { file: clean } = scrubFile(file);
  const result: ImportResult = { bots: [], channels: [], updated: 0, pendingSkills: 0, enabledSkills: 0 };
  const undo: (() => Promise<unknown>)[] = [];
  const ids = new Map<string, string>();
  try {
    for (const planned of plan.bots) {
      const entry = clean.bots.find((bot) => bot.name === planned.source)!;
      const draft = { name: planned.name, role: planned.role, personality: planned.personality, model: planned.model, color: planned.color };
      let bot: CrewBot;
      if (planned.existingId) {
        const before = roster().bots.find((candidate) => candidate.id === planned.existingId);
        if (!before) throw new Error(`${planned.name} was removed while the import ran.`);
        if (planned.action === "unchanged") bot = before;
        else {
          bot = await app.roster.saveBot(planned.existingId, draft);
          const { name, role, personality, model, color } = before;
          undo.push(() => app.roster.saveBot(before.id, { name, role, personality, model, color }));
          result.updated += 1;
        }
      } else {
        bot = await app.roster.saveBot(null, draft);
        undo.push(() => app.roster.removeBot(bot.id, true));
        result.bots.push(bot);
      }
      ids.set(planned.name, bot.id);
      if (!entry.skills.length) continue;
      if (enableSkills) {
        const present = new Set((await app.skills.list(bot.conversationId)).filter((skill) => skill.scope === "chat").map((skill) => skill.name));
        for (const skill of entry.skills) {
          if (present.has(skill.name)) continue;
          await app.skills.add(bot.conversationId, skill);
          if (planned.existingId) undo.push(() => app.skills.remove(bot.conversationId, skill.name));
          result.enabledSkills += 1;
        }
      } else {
        const previous = await pending.list(bot.id);
        await pending.add(bot.id, entry.skills);
        undo.push(() => pending.restore(bot.id, previous));
        result.pendingSkills += entry.skills.length;
      }
    }
    for (const planned of plan.channels) {
      const draft = { name: planned.name, leadId: ids.get(planned.lead)!, memberIds: planned.members.map((member) => ids.get(member)!), responder: planned.responder, instructions: planned.instructions };
      if (planned.existingId) {
        if (planned.action === "unchanged") continue;
        const before = roster().channels.find((channel) => channel.id === planned.existingId);
        if (!before) throw new Error(`The channel ${planned.name} was removed while the import ran.`);
        await app.roster.saveChannel(planned.existingId, draft);
        const { name, leadId, memberIds, responder, instructions } = before;
        undo.push(() => app.roster.saveChannel(before.id, { name, leadId, memberIds, responder, instructions }));
        result.updated += 1;
      } else {
        const channel = await app.roster.saveChannel(null, { ...draft, folder: { kind: "private" } });
        undo.push(() => app.roster.removeChannel(channel.id, true));
        result.channels.push(channel);
      }
    }
  } catch (error) {
    // Newest first, so channels go before the bots they name.
    const failed: string[] = [];
    for (const step of undo.reverse()) await step().catch((problem: Error) => failed.push(problem.message));
    const message = (error as Error).message;
    throw new Error(failed.length ? `${message} Undoing the import left ${failed.length} change${failed.length === 1 ? "" : "s"} in place: ${failed.join(" ")}` : `${message} Nothing was added.`);
  }
  return result;
}
