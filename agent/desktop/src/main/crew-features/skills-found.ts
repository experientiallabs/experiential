import { createHash } from "node:crypto";
import { lstat, readdir } from "node:fs/promises";
import { homedir } from "node:os";
import { basename, join } from "node:path";
import { readFolder, readOne, splitIntoSkills, type ImportedSkill } from "./skills-import.js";

/**
 * Skills that already exist on this computer, read only: other agents' skill folders and folders the
 * person linked. Shown in the Finder; copying one into the library imports it for review.
 */

export interface FoundSource {
  key: string; label: string; path: string; linked: boolean;
  /** A linked folder that is no longer on this computer (moved, deleted or on a drive not connected). */
  missing?: boolean;
}
export interface FoundSkill extends ImportedSkill { sourceKey: string; folder: string }

const MAX_PER_SOURCE = 64;
const KNOWN: readonly { key: string; label: string; path: string }[] = [
  { key: "claude", label: "Claude Code", path: ".claude/skills" },
  { key: "codex", label: "Codex", path: ".codex/skills" },
  { key: "agents", label: "Agents", path: ".agents/skills" },
  { key: "cursor", label: "Cursor", path: ".cursor/skills" },
  { key: "opencode", label: "OpenCode", path: ".config/opencode/skills" },
  { key: "gemini", label: "Gemini", path: ".gemini/skills" },
];

export const linkKey = (path: string) => `link-${createHash("sha256").update(path).digest("hex").slice(0, 12)}`;

/** The known agent skill folders that exist, then the linked ones. */
export async function foundSources(links: readonly string[], home = homedir()): Promise<FoundSource[]> {
  const known = await Promise.all(KNOWN.map(async (entry) => {
    const path = join(home, entry.path);
    const info = await lstat(path).catch(() => null);
    return info?.isDirectory() ? { key: entry.key, label: entry.label, path, linked: false } : null;
  }));
  const linked = await Promise.all(links.map(async (path) => {
    const there = (await lstat(path).catch(() => null))?.isDirectory() === true;
    return { key: linkKey(path), label: basename(path) || path, path, linked: true, ...(there ? {} : { missing: true }) };
  }));
  return [...known.filter((entry): entry is FoundSource => entry !== null), ...linked];
}

/** Skill folders a project keeps for its agents, under its working folder. */
const PROJECT: readonly string[] = [".skills", ".exp-code/skills", ".claude/skills", ".agents/skills"];

/**
 * The skills a bot's project folder carries (`.skills/<name>/SKILL.md` and the agent folders beside
 * it), read only like any found skill. A private folder the app made for the bot has none.
 */
export async function projectSkills(workspace: string): Promise<FoundSkill[]> {
  const key = `project-${createHash("sha256").update(workspace).digest("hex").slice(0, 12)}`;
  const skills = (await Promise.all(PROJECT.map((path) => scanSource({ key, label: basename(workspace) || workspace, path: join(workspace, path), linked: false })))).flat();
  const seen = new Set<string>();
  return skills.filter((skill) => !seen.has(skill.draft.name) && seen.add(skill.draft.name));
}

/** The skills of one source: its own SKILL.md, each child folder with one, and loose skill Markdown files. */
export async function scanSource(source: FoundSource): Promise<FoundSkill[]> {
  const info = await lstat(source.path).catch(() => null);
  if (!info?.isDirectory()) return [];
  const own = await lstat(join(source.path, "SKILL.md")).catch(() => null);
  const folders = own?.isFile() ? [source.path] : (await readdir(source.path, { withFileTypes: true }).catch(() => []))
    .filter((entry) => !entry.name.startsWith("."))
    .map((entry) => entry.isDirectory() ? join(source.path, entry.name) : entry.isFile() && entry.name.endsWith(".md") ? join(source.path, entry.name) : null)
    .filter((entry): entry is string => entry !== null).slice(0, MAX_PER_SOURCE);
  const found: FoundSkill[] = [];
  for (const folder of folders) {
    try {
      const isFile = folder.endsWith(".md") && (await lstat(folder)).isFile();
      const files = isFile ? [await readOne(folder, basename(folder), [])].filter((file) => file.path) : (await readFolder(folder)).files;
      for (const skill of splitIntoSkills(files, `${source.label}: ${folder}`).skills) found.push({ ...skill, sourceKey: source.key, folder });
    } catch { /* An unreadable folder is skipped; the source still lists the rest. */ }
  }
  return found;
}
