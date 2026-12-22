import { randomUUID } from "node:crypto";
import { readFile, stat } from "node:fs/promises";
import { basename } from "node:path";
import { ARCHIVE, expandArchive, findPlugin, splitPlugin, type PluginImport, type PluginNotAdded } from "./skills-archive.js";
import { describeLeftOut, readFolder, splitIntoSkills, type ImportedSkill, type IncomingFile, type LeftOut } from "./skills-import.js";
import type { ChangeResult, SkillsService } from "./skills-service.js";
import type { Meta } from "./skills-store.js";
import { fetchSkillLink, skillLink } from "./skills-fetch.js";
import { skillText } from "./skills-text.js";

/**
 * Bringing skills in from this computer: pasted SKILL.md, a folder, dropped files, picked files and
 * `.zip` / `.skill` archives. Every skill lands OFF, waiting for review. A plugin (several skills
 * with a `plugin.json`) is staged first and shown in its own review dialog; links are never fetched.
 */

/** A staged plugin import, as the review dialog shows it. */
export interface StagedPlugin {
  id: string;
  location: string;
  plugin: { name: string; version?: string; description?: string };
  /** `command`: a plugin command, a skill only a person runs as /name. */
  skills: { name: string; description: string; warnings: string[]; files: string[]; command?: true }[];
  leftOut: LeftOut[];
  problems: string[];
  notAdded: PluginNotAdded;
}
/** `more`: further plugins of the same import (several archives at once), reviewed one after another. */
export type ImportOutcome = ChangeResult & { staged?: StagedPlugin; more?: StagedPlugin[] };

const STAGE_MS = 30 * 60_000;
const MAX_BYTES = 16 * 1024 * 1024;
const PICKED = ["md", "markdown", "txt", "json", "yaml", "yml", "zip", "skill"];

export class SkillsImporter {
  private readonly staged = new Map<string, { at: number; location: string; source: string; result: PluginImport }>();
  constructor(private readonly service: SkillsService, private readonly fetcher: typeof fetch = (...args) => fetch(...args)) {}

  /**
   * Pasted SKILL.md text, or a link to one (O-2): an https file, a GitHub file or folder page, or
   * `owner/repo`. A link is fetched here with the local import's limits and lands off like any import.
   * An install command (`npx ...`) is never run.
   */
  async importText(location: unknown, text: unknown): Promise<ImportOutcome> {
    if (typeof text !== "string" || !text.trim()) throw new Error("Paste the text of a SKILL.md, or a link to one.");
    const trimmed = text.trim();
    if (/^npx\s/i.test(trimmed)) throw new Error("Install commands are not run. Paste the SKILL.md text or a link to it.");
    const link = skillLink(trimmed);
    if (link) {
      this.service.store.writable(location);
      const fetched = await fetchSkillLink(link, this.fetcher);
      return this.bring(location, fetched.files, fetched.source, fetched.leftOut);
    }
    return this.bring(location, [{ path: "SKILL.md", text: trimmed }], "Pasted");
  }

  async importFolder(location: unknown): Promise<ImportOutcome | null> {
    this.service.store.writable(location);
    const [folder] = await this.service.ctx.app.pickFiles({ title: "Import a skill folder", folders: true });
    if (!folder) return null;
    const { files, leftOut } = await readFolder(folder);
    return this.bring(location, files, folder, leftOut);
  }

  /** Picked files: skill Markdown and `.zip` / `.skill` archives. */
  async importPicked(location: unknown): Promise<ImportOutcome | null> {
    this.service.store.writable(location);
    const paths = await this.service.ctx.app.pickFiles({ title: "Import skills", multiple: true, filters: [{ name: "Skills and archives", extensions: PICKED }] });
    if (!paths.length) return null;
    const files: IncomingFile[] = [], archives: { name: string; files: IncomingFile[] }[] = [];
    const leftOut: LeftOut[] = [];
    let total = 0;
    for (const path of paths.slice(0, 50)) {
      const info = await stat(path);
      total += info.size;
      if (!info.isFile() || info.size > MAX_BYTES || total > 4 * MAX_BYTES) { leftOut.push({ path: basename(path), reason: "too large" }); continue; }
      const bytes = await readFile(path);
      if (ARCHIVE.test(path)) { const expanded = expandArchive(basename(path), bytes); archives.push({ name: basename(path), files: expanded.files }); leftOut.push(...expanded.leftOut); }
      else files.push({ path: basename(path), text: new TextDecoder().decode(bytes) });
    }
    return this.bringEach(location, files, archives, paths.length === 1 ? basename(paths[0]!) : "Picked files", leftOut);
  }

  /** Dropped files; archives arrive as base64 and are read in memory. */
  importFiles(location: unknown, input: unknown, source = "Dropped files"): Promise<ImportOutcome> {
    const files: IncomingFile[] = [], archives: { name: string; files: IncomingFile[] }[] = [];
    const leftOut: LeftOut[] = [];
    for (const file of checkIncoming(input)) {
      if (file.base64 !== undefined && ARCHIVE.test(file.path)) {
        const expanded = expandArchive(basename(file.path), Buffer.from(file.base64, "base64"));
        archives.push({ name: basename(file.path), files: expanded.files.map((entry) => ({ ...entry, path: file.path.includes("/") ? `${file.path.replace(/\/[^/]*$/, "")}/${entry.path}` : entry.path })) });
        leftOut.push(...expanded.leftOut);
      } else files.push({ path: file.path, text: file.text, executable: file.executable });
    }
    return this.bringEach(location, files, archives, source, leftOut);
  }

  /**
   * One archive (or none) is one import, as before. Several archives are imported one by one, so
   * each plugin among them gets its own review; the first opens and the rest queue behind it.
   */
  private async bringEach(location: unknown, files: IncomingFile[], archives: { name: string; files: IncomingFile[] }[], source: string, leftOut: LeftOut[]): Promise<ImportOutcome> {
    if (archives.length <= 1) return this.bring(location, [...files, ...archives.flatMap((archive) => archive.files)], source, leftOut);
    const outcomes: ImportOutcome[] = [], problems: string[] = [];
    for (const [index, group] of [...(files.length ? [{ name: source, files }] : []), ...archives].entries()) {
      try { outcomes.push(await this.bring(location, group.files, group.name, index === 0 ? leftOut : [])); }
      catch (error) { problems.push(`${group.name}: ${(error as Error).message}`); }
    }
    if (!outcomes.length) throw new Error(problems.join(" "));
    const staged = outcomes.flatMap((outcome) => outcome.staged ? [outcome.staged] : []);
    return { notice: [...outcomes.map((outcome) => outcome.notice), ...problems].filter(Boolean).join(" "), keys: outcomes.flatMap((outcome) => outcome.keys ?? []),
      ...(staged.length ? { staged: staged[0], ...(staged.length > 1 ? { more: staged.slice(1) } : {}) } : {}) };
  }

  /** A plugin is staged for its own review; anything else lands now, off. */
  private async bring(location: unknown, files: IncomingFile[], source: string, earlier: LeftOut[] = []): Promise<ImportOutcome> {
    const place = this.service.store.writable(location);
    const plugin = findPlugin(files);
    if (plugin) {
      const result = splitPlugin(files, plugin, source);
      if (!result.skills.length) throw new Error(`The plugin ${plugin.name} has no skills to import.`);
      result.leftOut.unshift(...earlier);
      const id = randomUUID();
      for (const [key, entry] of this.staged) if (Date.now() - entry.at > STAGE_MS) this.staged.delete(key);
      this.staged.set(id, { at: Date.now(), location: place.id, source, result });
      return { notice: "", staged: { id, location: place.id, plugin: { name: plugin.name, ...(plugin.version ? { version: plugin.version } : {}), ...(plugin.description ? { description: plugin.description } : {}) },
        skills: result.skills.map((skill) => ({ name: skill.draft.name, description: skill.draft.description, warnings: skill.warnings, files: skill.files, ...(skill.draft.manualOnly ? { command: true as const } : {}) })),
        leftOut: result.leftOut, problems: result.problems, notAdded: result.notAdded } };
    }
    const result = splitIntoSkills(files, source);
    if (!result.skills.length) throw new Error(result.problems[0] ?? "No SKILL.md found. A skill is a folder or archive with a SKILL.md, or a Markdown file with name and description frontmatter.");
    const outcome = await this.land(place.id, result.skills, { origin: "imported", reviewed: false, source, at: Date.now() });
    return SkillsImporter.landed(place.id, outcome, (added) => added.length === 1 ? `Imported ${added[0]}, off until you review it.` : `Imported ${added.length} skills, off until you review them.`,
      [describeLeftOut([...earlier, ...result.leftOut]), result.problems.length ? `Not imported: ${result.problems.slice(0, 3).join("; ")}.` : ""]);
  }

  /**
   * Adds skills, off. A skill already here with the same text is not added twice (`same`); one with
   * the same name and different text is refused (`conflicts`) instead of landing under another name,
   * so two versions of one skill never sit side by side unnoticed.
   */
  private land(location: string, skills: readonly ImportedSkill[], meta: Meta): Promise<{ added: string[]; same: string[]; conflicts: string[] }> {
    return this.service.store.mutate("Import", async () => {
      const place = this.service.store.writable(location);
      const here = await this.service.store.entries(place);
      const added: string[] = [], same: string[] = [], conflicts: string[] = [];
      for (const skill of skills) {
        const existing = here.get(skill.draft.name);
        if (existing) { (skillText(existing.draft) === skillText(skill.draft) ? same : conflicts).push(skill.draft.name); continue; }
        await this.service.store.put(place, skill.draft.name, { draft: skill.draft, on: false });
        this.service.store.setMeta(place, skill.draft.name, { ...skill.facts, ...meta });
        added.push(skill.draft.name);
      }
      return { added, same, conflicts };
    });
  }

  /** What an import says: what landed (off), what was already here, and what clashes with a skill of the same name. */
  private static landed(location: string, outcome: { added: string[]; same: string[]; conflicts: string[] }, head: (added: string[]) => string, extra: string[] = []): ChangeResult {
    const { added, same, conflicts } = outcome;
    const clash = conflicts.length ? `A different skill named ${conflicts.join(", ")} is already here. Rename one of them, then import again.` : "";
    if (!added.length && conflicts.length) throw new Error(clash);
    const already = same.length ? `${same.join(", ")} ${same.length === 1 ? "already exists" : "already exist"} here.` : "";
    return { notice: [added.length ? head(added) : "", already, clash, ...extra].filter(Boolean).join(" "), keys: [...added, ...same].map((name) => `${location}/${name}`) };
  }

  /** Adds the chosen skills of a staged plugin. They start off; each is enabled after its own review. */
  async commitPlugin(id: unknown, names: unknown): Promise<ChangeResult> {
    const entry = typeof id === "string" ? this.staged.get(id) : undefined;
    if (!entry) throw new Error("This import expired. Import the plugin again.");
    const chosen = Array.isArray(names) ? new Set(names.filter((name): name is string => typeof name === "string")) : new Set<string>();
    const skills = entry.result.skills.filter((skill) => chosen.has(skill.draft.name));
    if (!skills.length) throw new Error("Choose at least one skill of the plugin.");
    const label = [entry.result.plugin.name, entry.result.plugin.version].filter(Boolean).join(" ");
    const outcome = await this.land(entry.location, skills, { origin: "imported", reviewed: false, source: entry.source, plugin: label, at: Date.now() });
    this.staged.delete(id as string);
    return SkillsImporter.landed(entry.location, outcome, (added) => `Added the plugin ${label}: ${added.length === 1 ? "1 skill" : `${added.length} skills`}, off until you review them.`);
  }

  /**
   * Turns every skill of a plugin on or off in one place. Turning on needs each skill reviewed first.
   * With `forLocation` (a library plugin, one bot or channel), it is that bot's use of the plugin.
   */
  setPlugin(location: unknown, plugin: unknown, on: unknown, forLocation?: unknown): Promise<ChangeResult> {
    return this.service.store.mutate(on ? "Turn plugin on" : "Turn plugin off", async () => {
      const place = this.service.store.writable(location);
      const members = await this.members(place.id, plugin);
      if (forLocation !== undefined && place.kind === "library") {
        const target = this.service.store.writable(forLocation);
        if (target.kind !== "chat") throw new Error("Choose a bot.");
        const live = members.filter(({ stored }) => stored.on);
        if (!live.length) throw new Error("All its skills are off. Turn one on first.");
        for (const { name } of live) {
          this.service.store.setListed("off", target.conversationId, name, on !== true);
          this.service.store.setListed("leadOff", target.conversationId, name, false);
        }
        return { notice: `${on ? "Turned on" : "Turned off"} the plugin ${plugin as string} for ${target.label}.` };
      }
      if (on === true && members.some(({ name }) => !this.service.store.meta(place, name)?.reviewed)) throw new Error("Review each of its skills before turning the plugin on.");
      for (const { name, stored } of members) await this.service.store.put(place, name, { draft: stored.draft, on: on === true });
      return { notice: `${on ? "Turned on" : "Turned off"} the plugin ${plugin as string}.` };
    });
  }

  removePlugin(location: unknown, plugin: unknown): Promise<ChangeResult> {
    return this.service.store.mutate("Remove plugin", async () => {
      const place = this.service.store.writable(location);
      const members = await this.members(place.id, plugin);
      for (const { name } of members) { await this.service.store.put(place, name, null); this.service.store.setMeta(place, name, undefined); }
      return { notice: `Removed the plugin ${plugin as string} (${members.length === 1 ? "1 skill" : `${members.length} skills`}).` };
    });
  }

  private async members(location: string, plugin: unknown) {
    if (typeof plugin !== "string" || !plugin) throw new Error("Choose a plugin.");
    const place = this.service.store.writable(location);
    const members = [...await this.service.store.entries(place)].filter(([name]) => this.service.store.meta(place, name)?.plugin === plugin).map(([name, stored]) => ({ name, stored }));
    if (!members.length) throw new Error(`The plugin ${plugin} has no skills here.`);
    return members;
  }
}

type Incoming = IncomingFile & { base64?: string };
function checkIncoming(input: unknown): Incoming[] {
  if (!Array.isArray(input) || !input.length || input.length > 400) throw new Error("Add between 1 and 400 files.");
  let total = 0;
  return input.map((file) => {
    const { path, text, executable, base64 } = (file ?? {}) as Record<string, unknown>;
    if (typeof path !== "string" || !path || path.length > 512) throw new Error("A dropped file has no usable name.");
    if (text !== null && typeof text !== "string") throw new Error("Dropped files arrive as text.");
    if (base64 !== undefined && typeof base64 !== "string") throw new Error("A dropped archive could not be read.");
    total += (typeof text === "string" ? text.length : 0) + (typeof base64 === "string" ? base64.length * 0.75 : 0);
    if (total > MAX_BYTES) throw new Error("Drop at most 16 MB at a time.");
    return { path, text, executable: executable === true, ...(typeof base64 === "string" ? { base64 } : {}) };
  });
}
