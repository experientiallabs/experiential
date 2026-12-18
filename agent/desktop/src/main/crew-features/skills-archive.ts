import { basename } from "node:path";
import { readZip } from "./files-docs.js";
import { splitIntoSkills, textOf, type ImportedSkill, type IncomingFile, type LeftOut } from "./skills-import.js";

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
export interface PluginImport { plugin: PluginInfo; skills: ImportedSkill[]; leftOut: LeftOut[]; problems: string[] }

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

/** The skills of a plugin: every SKILL.md below its root (its manifest and other plugin parts are left out by name). */
export function splitPlugin(files: readonly IncomingFile[], plugin: PluginInfo, source: string): PluginImport {
  const inside = (path: string) => !plugin.root || path.startsWith(`${plugin.root}/`);
  const relevant = files.filter((file) => inside(file.path));
  const result = splitIntoSkills(relevant.filter((file) => !/(^|\/)(?:\.[a-z-]*plugin\/)?plugin\.json$/i.test(file.path)), source);
  return { plugin, skills: result.skills, leftOut: result.leftOut, problems: result.problems };
}
