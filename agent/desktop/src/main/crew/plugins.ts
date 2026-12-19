import { randomUUID } from "node:crypto";
import type { SkillDraft } from "../../shared.js";
import type { CrewFeatureContext } from "../crew-features/types.js";
import { capabilityDelta, type ServerCapabilities } from "../../connector-capabilities.js";
import { readPluginFolder, reviewPlugin, type PluginReview, type PluginUpgrade, type ReviewedSkill } from "./plugins-read.js";

/**
 * Installed plugins. A plugin's skills and commands live in its record; a switched-on one is also
 * a skill in its target library (the app's, which every bot uses, or one bot's). Turning it off,
 * or the whole plugin off, removes that skill again; removing the plugin removes only its own skills.
 */
const FILE = "plugins.json";
const MAX_PLUGINS = 64;

export type PluginTarget = { kind: "app" } | { kind: "bot"; botId: string };
export interface PluginSkill { name: string; description: string; kind: "skill" | "command"; on: boolean; draft: SkillDraft; otherFiles: number; usesPluginFiles: boolean; problem?: string }
export interface InstalledPlugin {
  id: string;
  name: string;
  version?: string;
  description: string;
  digest: string;
  installedAt: number;
  target: PluginTarget;
  /** "Use this plugin": off removes every one of its skills from the library. */
  enabled: boolean;
  skills: PluginSkill[];
  /** Connectors it added (switched off), by name. */
  connectors: string[];
  /** What each server it declared would run, reach and receive, for the next version's review. Absent on plugins added before it was kept. */
  servers?: Record<string, ServerCapabilities>;
  /** Parts that were not added, for the inspector. */
  notAdded: PluginReview["notAdded"];
}

/** A review waiting for the person's choice, held in memory by token. */
interface PendingReview { review: PluginReview; target: PluginTarget; folder: string }
export interface InstallChoice { target: PluginTarget; skills: string[]; servers: string[] }
export interface InstallOutcome { plugin: InstalledPlugin; connectorsAdded: string[]; problems: string[] }

/** The manifest name a folder declares, read the same way the review reads it. */
function readName(read: Awaited<ReturnType<typeof readPluginFolder>>): string {
  return reviewPlugin(read, new Set(), new Set()).name;
}

/** What a new version changes against the added one: skills by name and text, servers by what they run, reach and receive. */
export function upgradeOf(installed: InstalledPlugin, review: PluginReview): PluginUpgrade {
  const next = new Map([...review.skills, ...review.commands].filter((skill) => skill.draft).map((skill) => [skill.name, skill.draft!]));
  const before = new Map(installed.skills.map((skill) => [skill.name, skill.draft]));
  const servers: PluginUpgrade["servers"] = [];
  const declared = new Map(review.servers.filter((server) => server.capabilities).map((server) => [server.name, server.capabilities!]));
  for (const [name, capabilities] of declared) {
    const was = installed.servers?.[name];
    if (!was) { servers.push({ name, kind: "new" }); continue; }
    const changes = capabilityDelta(was, capabilities);
    if (changes.length) servers.push({ name, kind: "changed", changes });
  }
  for (const name of Object.keys(installed.servers ?? {})) if (!declared.has(name)) servers.push({ name, kind: "removed" });
  return {
    id: installed.id, ...(installed.version ? { fromVersion: installed.version } : {}),
    skills: {
      added: [...next.keys()].filter((name) => !before.has(name)).sort(),
      changed: [...next].filter(([name, draft]) => before.has(name) && (before.get(name)!.instructions !== draft.instructions || before.get(name)!.description !== draft.description)).map(([name]) => name).sort(),
      removed: [...before.keys()].filter((name) => !next.has(name)).sort(),
    },
    servers,
  };
}

export class PluginService {
  private readonly pending = new Map<string, PendingReview>();
  private writing: Promise<unknown> = Promise.resolve();
  constructor(private readonly ctx: CrewFeatureContext) {}

  private get appSkills(): NonNullable<CrewFeatureContext["app"]["appSkills"]> {
    const skills = this.ctx.app.appSkills;
    if (!skills) throw new Error("This Crew host has no app skill library.");
    return skills;
  }

  list(): Promise<InstalledPlugin[]> { return this.ctx.readJson<InstalledPlugin[]>(FILE, []); }

  private change<T>(action: (list: InstalledPlugin[]) => Promise<[InstalledPlugin[], T]>): Promise<T> {
    const next = this.writing.then(async () => {
      const [list, result] = await action(await this.list());
      await this.ctx.writeJson(FILE, list);
      this.ctx.emit("changed");
      return result;
    });
    this.writing = next.catch(() => {});
    return next;
  }

  checkedTarget(value: unknown): PluginTarget {
    const target = value as PluginTarget;
    if (target?.kind === "app") return { kind: "app" };
    if (target?.kind === "bot" && typeof target.botId === "string" && this.ctx.roster().bots.some((bot) => bot.id === target.botId)) return { kind: "bot", botId: target.botId };
    throw new Error("Choose where the plugin's skills go: every bot, or one bot.");
  }

  private conversationOf(target: PluginTarget): string | null {
    if (target.kind === "app") return null;
    const bot = this.ctx.roster().bots.find((entry) => entry.id === target.botId);
    if (!bot) throw new Error("The bot this plugin was added to no longer exists.");
    return bot.conversationId;
  }

  private async libraryNames(target: PluginTarget): Promise<Set<string>> {
    const conversation = this.conversationOf(target);
    const skills = conversation === null ? await this.appSkills.list() : (await this.ctx.app.skills.list(conversation)).filter((skill) => skill.scope === "chat");
    return new Set(skills.map((skill) => skill.name));
  }

  /** Reads a folder and returns its review; nothing is added. */
  async open(folder: string, targetValue: unknown): Promise<{ token: string; review: PluginReview }> {
    const target = this.checkedTarget(targetValue);
    const read = await readPluginFolder(folder);
    const connectors = await this.ctx.app.connectors();
    const name = readName(read);
    const installed = (await this.list()).find((plugin) => plugin.name === name);
    // An update may keep its own skills and connectors: only other names count as taken.
    const own = new Set(installed?.skills.map((skill) => skill.name) ?? []);
    const ownServers = new Set((installed?.connectors ?? []).map((name) => name.toLowerCase()));
    const taken = new Set([...await this.libraryNames(target)].filter((name) => !own.has(name)));
    const review = reviewPlugin(read, taken, new Set(connectors.map((connector) => connector.name.toLowerCase()).filter((name) => !ownServers.has(name))));
    if (installed) review.upgrade = upgradeOf(installed, review);
    const token = randomUUID();
    this.pending.set(token, { review, target, folder });
    return { token, review };
  }

  /** Re-reads the review against another target (the names already taken differ). */
  async retarget(token: unknown, target: unknown): Promise<{ token: string; review: PluginReview }> {
    const pending = typeof token === "string" ? this.pending.get(token) : undefined;
    if (!pending) throw new Error("This review has expired. Open the plugin folder again.");
    this.pending.delete(token as string);
    return this.open(pending.folder, target);
  }

  async install(token: unknown, choice: unknown): Promise<InstallOutcome> {
    const pending = typeof token === "string" ? this.pending.get(token) : undefined;
    if (!pending) throw new Error("This review has expired. Open the plugin folder again.");
    const input = (choice ?? {}) as Partial<InstallChoice>;
    const picked = new Set(Array.isArray(input.skills) ? input.skills.filter((name) => typeof name === "string") : []);
    const servers = new Set(Array.isArray(input.servers) ? input.servers.filter((name) => typeof name === "string") : []);
    const { review, target } = pending;
    const usable = (entry: ReviewedSkill): entry is ReviewedSkill & { draft: SkillDraft } => entry.draft !== undefined && !entry.error;
    const skills: PluginSkill[] = [...review.skills, ...review.commands].filter(usable).map((entry) => ({
      name: entry.name, description: entry.description, kind: entry.kind, on: picked.has(entry.name), draft: entry.draft, otherFiles: entry.otherFiles, usesPluginFiles: entry.usesPluginFiles }));
    const problems: string[] = [];
    const connectorsAdded: string[] = [];
    const upgrade = review.upgrade;
    // An update never changes a connector it added before: a changed server is applied by editing that connector, which shows its own review.
    const keep = new Set(upgrade?.servers.filter((server) => server.kind !== "new").map((server) => server.name) ?? []);
    for (const server of review.servers) {
      if (!server.spec || !servers.has(server.name) || keep.has(server.name)) continue;
      try { await this.ctx.app.addCustomServer(server.spec, { enabled: false }); connectorsAdded.push(server.name); }
      catch (error) { problems.push(`${server.name}: ${(error as Error).message}`); }
    }
    this.pending.delete(token as string);
    const declared = Object.fromEntries(review.servers.flatMap((server) => server.capabilities ? [[server.name, server.capabilities] as const] : []));
    const plugin = await this.change(async (list) => {
      const previous = upgrade ? list.find((entry) => entry.id === upgrade.id) : undefined;
      if (upgrade && !previous) throw new Error(`The plugin ${review.name} was removed while you reviewed the update. Open it again.`);
      if (!previous && list.length >= MAX_PLUGINS) throw new Error(`Crew holds up to ${MAX_PLUGINS} plugins. Remove one first.`);
      if (!previous && list.some((entry) => entry.name === review.name)) throw new Error(`The plugin ${review.name} is already added.`);
      if (previous) {
        // The old version's skills leave the library first; the new version's chosen ones go in.
        previous.enabled = false;
        await this.sync(previous);
      }
      const added: InstalledPlugin = { id: previous?.id ?? randomUUID(), name: review.name, ...(review.version ? { version: review.version } : {}), description: review.description, digest: review.digest,
        installedAt: Date.now(), target, enabled: true, skills, connectors: [...new Set([...(previous?.connectors ?? []), ...connectorsAdded])], servers: declared, notAdded: review.notAdded };
      await this.sync(added);
      return [[...list.filter((entry) => entry !== previous), added], added];
    });
    problems.push(...plugin.skills.flatMap((skill) => skill.problem ? [`${skill.name}: ${skill.problem}`] : []));
    return { plugin, connectorsAdded, problems };
  }

  /** Makes the target library match the plugin's switches. Records each skill's problem. */
  private async sync(plugin: InstalledPlugin): Promise<void> {
    const conversation = (() => { try { return this.conversationOf(plugin.target); } catch { return undefined; } })();
    if (conversation === undefined) {
      for (const skill of plugin.skills) skill.problem = "The bot this plugin was added to no longer exists.";
      return;
    }
    const present = await this.libraryNames(plugin.target);
    for (const skill of plugin.skills) {
      const want = plugin.enabled && skill.on;
      const owns = present.has(skill.name) && await this.sameSkill(conversation, skill);
      delete skill.problem;
      try {
        if (want && !present.has(skill.name)) {
          if (conversation === null) await this.appSkills.add(skill.draft);
          else await this.ctx.app.skills.add(conversation, skill.draft);
        } else if (want && !owns) skill.problem = `A different skill called ${skill.name} is already in this library.`;
        else if (!want && owns) {
          if (conversation === null) await this.appSkills.remove(skill.name);
          else await this.ctx.app.skills.remove(conversation, skill.name);
        }
      } catch (error) { skill.problem = (error as Error).message; }
    }
  }

  /** Whether the library's skill of this name is this plugin's (not one the person wrote). */
  private async sameSkill(conversation: string | null, skill: PluginSkill): Promise<boolean> {
    try {
      const current = conversation === null ? await this.appSkills.read(skill.name) : await this.ctx.app.skills.read(conversation, { scope: "chat", name: skill.name });
      return current.instructions.trim() === skill.draft.instructions.trim() && current.description === skill.draft.description;
    } catch { return false; }
  }

  private edit(id: unknown, change: (plugin: InstalledPlugin) => void): Promise<InstalledPlugin> {
    return this.change(async (list) => {
      const plugin = list.find((entry) => entry.id === id);
      if (!plugin) throw new Error("This plugin is no longer added.");
      change(plugin);
      await this.sync(plugin);
      return [list, plugin];
    });
  }

  /** "Use this plugin": on writes its switched-on skills; off removes them all. */
  setEnabled(id: unknown, enabled: unknown): Promise<InstalledPlugin> {
    if (typeof enabled !== "boolean") throw new Error("Choose on or off.");
    return this.edit(id, (plugin) => {
      if (enabled && !plugin.skills.some((skill) => skill.on)) throw new Error("All its skills are off. Turn one on first.");
      plugin.enabled = enabled;
    });
  }

  setSkill(id: unknown, name: unknown, on: unknown): Promise<InstalledPlugin> {
    if (typeof on !== "boolean") throw new Error("Choose on or off.");
    return this.edit(id, (plugin) => {
      const skill = plugin.skills.find((entry) => entry.name === name);
      if (!skill) throw new Error("This skill is not part of the plugin.");
      skill.on = on;
      if (on) plugin.enabled = true;
    });
  }

  /** Removes the plugin and only the skills it added; connectors it added stay in Apps. */
  remove(id: unknown): Promise<void> {
    return this.change(async (list) => {
      const plugin = list.find((entry) => entry.id === id);
      if (!plugin) return [list, undefined];
      plugin.enabled = false;
      await this.sync(plugin);
      return [list.filter((entry) => entry !== plugin), undefined];
    });
  }

  /** A bot was removed: its plugins have nowhere to put skills, so they go too. */
  async forgetBot(botId: string): Promise<void> {
    await this.change(async (list) => [list.filter((plugin) => !(plugin.target.kind === "bot" && plugin.target.botId === botId)), undefined]);
  }
}
