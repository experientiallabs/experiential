import { basename } from "node:path";
import { readZip } from "./files-docs.js";
import { splitIntoSkills, textOf, type ImportedSkill, type IncomingFile, type LeftOut } from "./skills-import.js";
import { checkDraft, scanWarnings, skillText } from "./skills-text.js";

/**
 * `.zip` and `.skill` archives and plugins (a folder or archive that bundles several skills with a
 * `plugin.json`). Archives are read in memory and never extracted to disk; every entry becomes text
 * or is left out by name, so nothing executable comes along.
 */

const ENTRY_BYTES = 2 * 1024 * 1024;
const TOTAL_BYTES = 16 * 1024 * 1024;
const MAX_ENTRIES = 400;
export const ARCHIVE = /\.(?:zip|skill)$/i;

/** An archive's entries as files under the archive's name (or its own single top folder). */
export function expandArchive(name: string, bytes: Buffer): { files: IncomingFile[]; leftOut: LeftOut[] } {
  let zip: ReturnType<typeof readZip>;
  try { zip = readZip(bytes); } catch { throw new Error(`${name} is not a readable zip archive.`); }
  const entries = zip.names.filter((entry) => !entry.endsWith("/") && !entry.startsWith("__MACOSX/") && !basename(entry).startsWith("._"));
  const tops = new Set(entries.map((entry) => entry.split("/")[0]));
  const prefix = tops.size === 1 && entries.every((entry) => entry.includes("/")) ? "" : `${name.replace(ARCHIVE, "")}/`;
  const files: IncomingFile[] = [];
  const leftOut: LeftOut[] = [];
  let total = 0;
  for (const entry of entries) {
    const path = `${prefix}${entry}`;
    if (entry.split("/").some((part) => part === "..") || entry.startsWith("/")) { leftOut.push({ path, reason: "unsafe name" }); continue; }
    if (files.length >= MAX_ENTRIES) { leftOut.push({ path, reason: "past the 400 file limit" }); continue; }
    let data: Buffer | null;
    try { data = zip.read(entry); } catch (error) { leftOut.push({ path, reason: (error as Error).message.replace(/document/g, "archive entry").toLowerCase() }); continue; }
    if (!data) continue;
    if (data.length > ENTRY_BYTES) { leftOut.push({ path, reason: "over 2 MB" }); continue; }
    total += data.length;
    if (total > TOTAL_BYTES) { leftOut.push({ path, reason: "past the 16 MB archive limit" }); continue; }
    files.push({ path, text: textOf(data) });
  }
  return { files, leftOut };
}

export interface PluginInfo { name: string; version?: string; description?: string; root: string }
/** Plugin parts a bot cannot use yet, by kind: they are named in the review and never added. */
export interface PluginNotAdded { agents: string[]; hooks: string[]; mcp: string[] }
export interface PluginImport { plugin: PluginInfo; skills: ImportedSkill[]; leftOut: LeftOut[]; problems: string[]; notAdded: PluginNotAdded }

/** A plugin in the files: `.claude-plugin/plugin.json` or `plugin.json` at a folder holding skills. */
export function findPlugin(files: readonly IncomingFile[]): PluginInfo | null {
  for (const file of files) {
    const match = /^(.*?)(?:\/)?(?:\.[a-z-]*plugin\/)?plugin\.json$/i.exec(file.path);
    if (!match || file.text === null) continue;
    try {
      const manifest = JSON.parse(file.text) as Record<string, unknown>;
      if (typeof manifest.name !== "string" || !manifest.name.trim()) continue;
      return { name: manifest.name.trim().slice(0, 64), root: match[1] ?? "",
        ...(typeof manifest.version === "string" ? { version: manifest.version.slice(0, 32) } : {}),
        ...(typeof manifest.description === "string" ? { description: manifest.description.slice(0, 300) } : {}) };
    } catch { /* not a manifest */ }
  }
  return null;
}

/** A plugin's command file (`commands/<name>.md`) as a skill only a person runs, as /name. */
function commandSkill(file: IncomingFile, source: string): ImportedSkill {
  const name = basename(file.path, ".md").toLowerCase().replace(/[^a-z0-9-]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 64);
  const text = (file.text ?? "").replace(/\r\n?/g, "\n");
  const front = /^---\n([\s\S]*?)\n---(?:\n|$)/.exec(text);
  const body = (front ? text.slice(front[0].length) : text).trim();
  const described = front ? /^description:\s*["']?(.+?)["']?\s*$/m.exec(front[1]!)?.[1] : undefined;
  const description = (described ?? body.split("\n").find((line) => line.trim())?.replace(/^#+\s*/, "") ?? name).slice(0, 200);
  const draft = checkDraft({ name, description, instructions: body || description, manualOnly: true });
  return { draft, files: ["SKILL.md"], warnings: scanWarnings(skillText(draft)), source };
}

/**
 * A plugin's parts: every SKILL.md below its root, and each `commands/*.md` as a skill a person runs
 * as /name. Agents, hooks and MCP servers are named as not added; the manifest is left out.
 */
export function splitPlugin(files: readonly IncomingFile[], plugin: PluginInfo, source: string): PluginImport {
  const inside = (path: string) => !plugin.root || path.startsWith(`${plugin.root}/`);
  const local = (path: string) => plugin.root ? path.slice(plugin.root.length + 1) : path;
  const notAdded: PluginNotAdded = { agents: [], hooks: [], mcp: [] };
  const commands: ImportedSkill[] = [], problems: string[] = [], rest: IncomingFile[] = [];
  for (const file of files.filter((entry) => inside(entry.path))) {
    const path = local(file.path);
    if (/^(?:\.[a-z-]*plugin\/)?plugin\.json$/i.test(path)) continue;
    if (/^agents\//i.test(path)) notAdded.agents.push(path);
    else if (/^hooks\//i.test(path) || /(^|\/)hooks\.json$/i.test(path)) notAdded.hooks.push(path);
    else if (/(^|\/)\.?mcp\.json$/i.test(path)) notAdded.mcp.push(path);
    else if (/^commands\/[^/]+\.md$/i.test(path) && file.text !== null) {
      try { commands.push(commandSkill(file, source)); } catch (error) { problems.push(`${path}: ${(error as Error).message}`); }
    } else rest.push(file);
  }
  const result = splitIntoSkills(rest, source);
  const taken = new Set(result.skills.map((skill) => skill.draft.name));
  return { plugin, skills: [...result.skills, ...commands.filter((skill) => !taken.has(skill.draft.name))], leftOut: result.leftOut, problems: [...result.problems, ...problems], notAdded };
}
