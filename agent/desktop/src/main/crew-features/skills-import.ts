import { constants } from "node:fs";
import { lstat, open, readdir } from "node:fs/promises";
import { basename, join } from "node:path";
import type { SkillDraft } from "../../shared.js";
import { joinSkillFiles, parseSkillText, scanWarnings, skillFacts, skillText, type SkillFileText } from "./skills-text.js";
import type { SkillFacts } from "./skills-store.js";

/**
 * Turns files from the computer (a picked folder, dropped files, pasted text) into skill drafts.
 * Only text is imported: scripts and executables are left out and named, so the person sees what
 * did not come along. Nothing is fetched from the network.
 */

/** One file offered for import. `text` is null for a file that is not UTF-8 text. */
export interface IncomingFile { path: string; text: string | null; executable?: boolean }
export interface LeftOut { path: string; reason: string }
export interface ImportedSkill { draft: SkillDraft; files: string[]; warnings: string[]; source: string; facts?: SkillFacts }
export interface ImportResult { skills: ImportedSkill[]; leftOut: LeftOut[]; problems: string[] }

const MAX_FILES = 400;
const MAX_DEPTH = 8;
const MAX_FILE_BYTES = 2 * 1024 * 1024;
const TEXT = /\.(?:md|markdown|txt|json|ya?ml|csv|tsv|xml|html?|css|toml|ini|cfg)$/i;
const SCRIPT = /\.(?:sh|bash|zsh|fish|py|js|mjs|cjs|ts|tsx|jsx|rb|pl|php|lua|ps1|bat|cmd|exe|bin|app|dylib|so|dll|jar|command|scpt|applescript)$/i;
const SKIPPED_DIRS = new Set(["node_modules", "__pycache__", ".git", ".venv", "venv", "dist", "build"]);

function reasonToSkip(file: IncomingFile): string | null {
  const name = basename(file.path);
  if (file.path.split("/").some((part) => part.startsWith(".") && part !== ".")) return "hidden";
  if (file.path.split("/").some((part) => SKIPPED_DIRS.has(part))) return "a cache or build folder";
  if (SCRIPT.test(name) || file.executable || file.text?.startsWith("#!")) return "a script; skills here are instructions only";
  if (file.text === null) return "not text";
  if (!TEXT.test(name)) return "not a text file type";
  return null;
}

/** Splits a tree into skills: every SKILL.md with the text files below it, and loose Markdown files that carry skill frontmatter. */
export function splitIntoSkills(files: readonly IncomingFile[], origin: string): ImportResult {
  const result: ImportResult = { skills: [], leftOut: [], problems: [] };
  const clean = files.map((file) => ({ ...file, path: file.path.replace(/\\/g, "/").replace(/^\/+/, "") }));
  const roots = clean.filter((file) => /(^|\/)skill\.md$/i.test(file.path)).map((file) => file.path.replace(/(^|\/)[^/]*$/, "")).sort((a, b) => b.length - a.length);
  const owner = (path: string) => roots.find((root) => root === "" || path.startsWith(`${root}/`));
  const groups = new Map<string, IncomingFile[]>();
  for (const file of clean) {
    const root = owner(file.path);
    if (root === undefined) {
      // A loose Markdown file is a skill on its own when it has skill frontmatter.
      if (/\.md$/i.test(file.path) && file.text?.startsWith("---")) groups.set(file.path, [file]);
      else result.leftOut.push({ path: file.path, reason: reasonToSkip(file) ?? "not inside a skill folder" });
      continue;
    }
    groups.set(root, [...groups.get(root) ?? [], file]);
  }
  for (const [root, members] of groups) {
    const main = members.find((file) => /(^|\/)skill\.md$/i.test(file.path)) ?? members[0]!;
    const label = root || basename(main.path);
    try {
      const draft = parseSkillText(main.text ?? "");
      const references: SkillFileText[] = [];
      for (const file of members) {
        if (file === main) continue;
        const relative = root ? file.path.slice(root.length + 1) : file.path;
        const skip = reasonToSkip({ ...file, path: relative });
        if (skip) { result.leftOut.push({ path: file.path, reason: skip }); continue; }
        references.push({ path: relative, text: file.text! });
      }
      let joined: SkillDraft;
      try { joined = joinSkillFiles(draft, references); }
      catch {
        // Too large together: keep the instructions and leave the references out by name.
        joined = draft;
        for (const file of references) result.leftOut.push({ path: `${label}/${file.path}`, reason: "over the 20,000 character limit" });
        references.length = 0;
      }
      const text = skillText(joined);
      result.skills.push({ draft: joined, files: ["SKILL.md", ...references.map((file) => file.path)], warnings: scanWarnings(text), source: origin, facts: skillFacts(main.text ?? "") });
    } catch (error) {
      result.problems.push(`${label}: ${(error as Error).message}`);
    }
  }
  return result;
}

/** A plugin's manifest folder (`.claude-plugin`): the one kind of dot folder an import reads. */
export const PLUGIN_DIR = /^\.[a-z-]*plugin$/i;

/** Reads a folder from the computer without following links: at most 400 files, 8 levels and 2 MB a file. */
export async function readFolder(folder: string): Promise<{ files: IncomingFile[]; leftOut: LeftOut[] }> {
  const files: IncomingFile[] = [];
  const leftOut: LeftOut[] = [];
  const info = await lstat(folder);
  if (!info.isDirectory()) throw new Error("Choose a folder that contains a SKILL.md.");
  async function walk(directory: string, prefix: string, depth: number): Promise<void> {
    let entries;
    try { entries = await readdir(directory, { withFileTypes: true }); }
    catch { leftOut.push({ path: prefix || ".", reason: "unreadable" }); return; }
    for (const entry of entries.sort((a, b) => a.name.localeCompare(b.name))) {
      const path = prefix ? `${prefix}/${entry.name}` : entry.name;
      if (entry.isSymbolicLink()) { leftOut.push({ path, reason: "a link" }); continue; }
      if (entry.isDirectory()) {
        if ((entry.name.startsWith(".") && !PLUGIN_DIR.test(entry.name)) || SKIPPED_DIRS.has(entry.name)) continue;
        if (depth >= MAX_DEPTH) { leftOut.push({ path, reason: "too deep" }); continue; }
        await walk(join(directory, entry.name), path, depth + 1);
        continue;
      }
      if (!entry.isFile()) continue;
      if (files.length >= MAX_FILES) { leftOut.push({ path, reason: "past the 400 file limit" }); continue; }
      files.push(await readOne(join(directory, entry.name), path, leftOut));
    }
  }
  await walk(folder, "", 0);
  return { files: files.filter((file) => file.path !== ""), leftOut };
}

/** Reads one file without following a link; a file over 2 MB comes back with an empty path and is named in `leftOut`. */
export async function readOne(path: string, relative: string, leftOut: LeftOut[]): Promise<IncomingFile> {
  const handle = await open(path, constants.O_RDONLY | constants.O_NOFOLLOW | constants.O_NONBLOCK);
  try {
    const info = await handle.stat();
    const executable = (info.mode & 0o111) !== 0;
    if (info.size > MAX_FILE_BYTES) { leftOut.push({ path: relative, reason: "over 2 MB" }); return { path: "", text: null }; }
    const bytes = Buffer.alloc(info.size);
    await handle.read(bytes, 0, info.size, 0);
    return { path: relative, text: textOf(bytes), executable };
  } finally { await handle.close(); }
}

/** UTF-8 text, or null for binary content. */
export function textOf(bytes: Uint8Array): string | null {
  if (bytes.includes(0)) return null;
  try { return new TextDecoder("utf-8", { fatal: true }).decode(bytes); } catch { return null; }
}

/** One line per file left out, for the import result. */
export function describeLeftOut(leftOut: readonly LeftOut[]): string {
  if (!leftOut.length) return "";
  const shown = leftOut.slice(0, 4).map((item) => `${item.path} (${item.reason})`).join(", ");
  return `Left out: ${shown}${leftOut.length > 4 ? ` and ${leftOut.length - 4} more` : ""}.`;
}
