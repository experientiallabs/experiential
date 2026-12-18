import { randomUUID } from "node:crypto";
import { readFile, stat } from "node:fs/promises";
import { basename } from "node:path";
import { ARCHIVE, expandArchive, findPlugin, splitPlugin, type PluginImport } from "./skills-archive.js";
import { describeLeftOut, readFolder, splitIntoSkills, type ImportedSkill, type IncomingFile, type LeftOut } from "./skills-import.js";
import type { ChangeResult, SkillsService } from "./skills-service.js";
import type { Meta } from "./skills-store.js";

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
  skills: { name: string; description: string; warnings: string[]; files: string[] }[];
  leftOut: LeftOut[];
  problems: string[];
}
export type ImportOutcome = ChangeResult & { staged?: StagedPlugin };

const STAGE_MS = 30 * 60_000;
const MAX_BYTES = 16 * 1024 * 1024;
const PICKED = ["md", "markdown", "txt", "json", "yaml", "yml", "zip", "skill"];

export class SkillsImporter {
  private readonly staged = new Map<string, { at: number; location: string; source: string; result: PluginImport }>();
  constructor(private readonly service: SkillsService) {}

  /** Pasted SKILL.md text. Links are refused: nothing is fetched from the network. */
  importText(location: unknown, text: unknown): Promise<ImportOutcome> {
    if (typeof text !== "string" || !text.trim()) return Promise.reject(new Error("Paste the text of a SKILL.md."));
    const trimmed = text.trim();
    if (/^(?:https?:\/\/|npx\s|[\w.-]+\/[\w.-]+$)/i.test(trimmed)) {
      return Promise.reject(new Error("Links are not fetched: everything stays on this computer. Paste the SKILL.md text, or import its folder or archive."));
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
    const files: IncomingFile[] = [];
    const leftOut: LeftOut[] = [];
    let total = 0;
    for (const path of paths.slice(0, 50)) {
      const info = await stat(path);
      total += info.size;
      if (!info.isFile() || info.size > MAX_BYTES || total > 4 * MAX_BYTES) { leftOut.push({ path: basename(path), reason: "too large" }); continue; }
      const bytes = await readFile(path);
      if (ARCHIVE.test(path)) { const expanded = expandArchive(basename(path), bytes); files.push(...expanded.files); leftOut.push(...expanded.leftOut); }
      else files.push({ path: basename(path), text: new TextDecoder().decode(bytes) });
    }
    return this.bring(location, files, paths.length === 1 ? basename(paths[0]!) : "Picked files", leftOut);
  }

  /** Dropped files; archives arrive as base64 and are read in memory. */
  importFiles(location: unknown, input: unknown, source = "Dropped files"): Promise<ImportOutcome> {
    const files: IncomingFile[] = [];
    const leftOut: LeftOut[] = [];
    for (const file of checkIncoming(input)) {
      if (file.base64 !== undefined && ARCHIVE.test(file.path)) {
        const expanded = expandArchive(basename(file.path), Buffer.from(file.base64, "base64"));
        files.push(...expanded.files.map((entry) => ({ ...entry, path: file.path.includes("/") ? `${file.path.replace(/\/[^/]*$/, "")}/${entry.path}` : entry.path })));
        leftOut.push(...expanded.leftOut);
      } else files.push({ path: file.path, text: file.text, executable: file.executable });
    }
    return this.bring(location, files, source, leftOut);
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
        skills: result.skills.map((skill) => ({ name: skill.draft.name, description: skill.draft.description, warnings: skill.warnings, files: skill.files })),
        leftOut: result.leftOut, problems: result.problems } };
    }
    const result = splitIntoSkills(files, source);
    if (!result.skills.length) throw new Error(result.problems[0] ?? "No SKILL.md found. A skill is a folder or archive with a SKILL.md, or a Markdown file with name and description frontmatter.");
    const added = await this.land(place.id, result.skills, { origin: "imported", reviewed: false, source, at: Date.now() });
    const head = added.length === 1 ? `Imported ${added[0]}, off until you review it.` : `Imported ${added.length} skills, off until you review them.`;
    return { notice: [head, describeLeftOut([...earlier, ...result.leftOut]), result.problems.length ? `Not imported: ${result.problems.slice(0, 3).join("; ")}.` : ""].filter(Boolean).join(" "),
      keys: added.map((name) => `${place.id}/${name}`) };
  }

  private land(location: string, skills: readonly ImportedSkill[], meta: Meta): Promise<string[]> {
    return this.service.store.mutate("Import", async () => {
      const place = this.service.store.writable(location);
      const added: string[] = [];
      for (const skill of skills) {
        const name = await this.service.store.freeName(place, skill.draft.name);
        await this.service.store.put(place, name, { draft: { ...skill.draft, name }, on: false });
        this.service.store.setMeta(place, name, meta);
        added.push(name);
      }
      return added;
    });
  }

  /** Adds the chosen skills of a staged plugin. They start off; each is enabled after its own review. */
  async commitPlugin(id: unknown, names: unknown): Promise<ChangeResult> {
    const entry = typeof id === "string" ? this.staged.get(id) : undefined;
    if (!entry) throw new Error("This import expired. Import the plugin again.");
    const chosen = Array.isArray(names) ? new Set(names.filter((name): name is string => typeof name === "string")) : new Set<string>();
    const skills = entry.result.skills.filter((skill) => chosen.has(skill.draft.name));
    if (!skills.length) throw new Error("Choose at least one skill of the plugin.");
    const label = [entry.result.plugin.name, entry.result.plugin.version].filter(Boolean).join(" ");
    const added = await this.land(entry.location, skills, { origin: "imported", reviewed: false, source: entry.source, plugin: label, at: Date.now() });
    this.staged.delete(id as string);
    return { notice: `Added the plugin ${label}: ${added.length === 1 ? "1 skill" : `${added.length} skills`}, off until you review them.`, keys: added.map((name) => `${entry.location}/${name}`) };
  }

  /** Turns every skill of a plugin on or off in one place. Turning on needs each skill reviewed first. */
  setPlugin(location: unknown, plugin: unknown, on: unknown): Promise<ChangeResult> {
    return this.service.store.mutate(on ? "Turn plugin on" : "Turn plugin off", async () => {
      const place = this.service.store.writable(location);
      const members = await this.members(place.id, plugin);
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
