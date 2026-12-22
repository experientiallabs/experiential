import { readdir } from "node:fs/promises";
import { basename, dirname, isAbsolute, join, relative, sep } from "node:path";
import { parse as parseYaml } from "yaml";
import type { CrewColor } from "../../../crew-types.js";
import { skillCategory } from "../../../shared.js";
import { noLinks, readText } from "../../crew/ai-apps.js";
import { scrubBundle } from "../setup-file.js";
import type { BundleBot, BundleConnector, BundleInstructions, BundleSkill, SetupBundle, SetupNote, SetupSource } from "../types.js";

/**
 * Shared reading for the coding-tool and project-folder sources: bounded folder walks that never
 * cross a link, Markdown frontmatter, skills, commands, agents and instruction files with their
 * `@path` imports. Every file goes through `readText`, which refuses links, hard links, oversized
 * and binary files, and anything outside `base`.
 */
export const LIMITS = {
  instructions: 1024 * 1024, agent: 256 * 1024, skill: 96 * 1024, config: 1024 * 1024, claudeJson: 256 * 1024 * 1024,
  skills: 200, bots: 64, connectors: 64, folders: 500, files: 1000,
  skillDescription: 1024, skillInstructions: 20_000, botName: 40, role: 80,
} as const;

/** Where reading may go (`base`, nothing outside it is opened), the person's home (for `~/` imports) and how a path is shown. */
export interface ReadContext { base: string; home: string; display(path: string): string }

/** `~/.claude/CLAUDE.md` for a path in the home folder, the path itself otherwise. */
export function homeDisplay(home: string): (path: string) => string {
  return (path) => {
    const rel = relative(home, path);
    return !rel || rel.startsWith("..") || isAbsolute(rel) ? path : `~/${rel.split(sep).join("/")}`;
  };
}

export const isRecord = (value: unknown): value is Record<string, unknown> => typeof value === "object" && value !== null && !Array.isArray(value);
export const str = (value: unknown): string | undefined => typeof value === "string" && value.trim() ? value.trim() : undefined;
/** YAML and TOML booleans as the tools accept them (true/yes/on/1, any case). */
export const truthy = (value: unknown): boolean => value === true || value === 1 || (typeof value === "string" && /^(true|yes|on|1)$/i.test(value.trim()));

const SKIP_DIRS = new Set(["node_modules", ".git"]);
const byName = (a: { name: string }, b: { name: string }) => a.name < b.name ? -1 : a.name > b.name ? 1 : 0;

/** Sub-folders of `folder` (no dot folders, no links), sorted. */
export async function subFolders(folder: string): Promise<string[]> {
  return (await readdir(folder, { withFileTypes: true }).catch(() => [])).filter((entry) => entry.isDirectory() && !entry.name.startsWith(".") && !SKIP_DIRS.has(entry.name))
    .sort(byName).map((entry) => entry.name);
}

/** Files under `root` whose name passes `test`, `maxDepth` levels deep (1 = only `root`), sorted; links and dot entries are skipped. */
export async function listFiles(ctx: ReadContext, root: string, test: (name: string) => boolean, maxDepth: number): Promise<string[]> {
  if (!await noLinks(ctx.base, root)) return [];
  const out: string[] = [];
  let budget: number = LIMITS.folders;
  const visit = async (folder: string, depth: number): Promise<void> => {
    if (budget-- <= 0) return;
    for (const entry of (await readdir(folder, { withFileTypes: true }).catch(() => [])).sort(byName)) {
      if (entry.name.startsWith(".") || out.length >= LIMITS.files) continue;
      if (entry.isFile() && test(entry.name)) out.push(join(folder, entry.name));
      else if (entry.isDirectory() && depth < maxDepth && !SKIP_DIRS.has(entry.name)) await visit(join(folder, entry.name), depth + 1);
    }
  };
  await visit(root, 1);
  return out;
}

/** The frontmatter (an empty map when there is none) and the body; null when the frontmatter is not valid YAML. */
export function frontmatter(source: string): { data: Record<string, unknown>; body: string } | null {
  const text = source.replace(/^\uFEFF/, "").replace(/\r\n?/g, "\n");
  const match = /^---\n([\s\S]*?)\n?---(?:\n|$)/.exec(text);
  if (!match) return { data: {}, body: text };
  try {
    const data: unknown = parseYaml(match[1]!, { maxAliasCount: 0 });
    return { data: isRecord(data) ? data : {}, body: text.slice(match[0].length) };
  } catch { return null; }
}

/** A skill name as the library takes it: lowercase letters, digits and single hyphens, at most 64; null when nothing is left. */
export function skillName(raw: string): string | null {
  const name = raw.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 64).replace(/-+$/, "");
  return /^[a-z0-9]+(-[a-z0-9]+)*$/.test(name) ? name : null;
}

/** Whether a prompt runs a shell command when used (`!\`cmd\``, a ```! block, Gemini's `!{cmd}`). */
export const hasShellBlocks = (text: string): boolean => /!`[^`\n]+`/.test(text) || /^\s*```!/m.test(text) || /!\{[^}\n]+\}/.test(text);

const CLAUDE_COLORS: Record<string, CrewColor> = { red: "rose", blue: "blue", green: "green", yellow: "amber", purple: "violet", orange: "coral", pink: "pink", cyan: "cyan" };
const firstLine = (text: string) => text.split("\n").map((line) => line.replace(/^#+\s*/, "").trim()).find(Boolean) ?? "";

/** What one source found, kept within the per-tool limits; `bundle` scrubs it and answers null when nothing was found. */
export class Gather {
  instructions: BundleInstructions[] = [];
  bots: BundleBot[] = [];
  skills: BundleSkill[] = [];
  connectors: BundleConnector[] = [];
  notes: SetupNote[] = [];
  removed = 0;
  private shellSkills = 0;
  private longSkills = 0;
  private unresolved: string[] = [];
  private botNames = new Set<string>();
  private skillNames = new Set<string>();
  private connectorNames = new Set<string>();

  addInstructions(origin: string, text: string, unresolved: readonly string[] = []): void {
    if (text.trim()) this.instructions.push({ origin, text: text.trim() });
    for (const path of unresolved) if (!this.unresolved.includes(path)) this.unresolved.push(path);
  }

  addBot(bot: Omit<BundleBot, "connectors"> & { connectors?: string[] }): void {
    const name = bot.name.trim().slice(0, LIMITS.botName).trim();
    if (!name || this.bots.length >= LIMITS.bots || this.botNames.has(name.toLowerCase())) return;
    this.botNames.add(name.toLowerCase());
    this.bots.push({ ...bot, name, role: firstLine(bot.role).slice(0, LIMITS.role).trim(), personality: bot.personality.trim(), connectors: bot.connectors ?? [] });
  }

  /** A skill from a file's parts; one whose name cannot be a skill name is dropped, one too long for the library is counted. */
  addSkill(raw: { name: string; description?: unknown; instructions: string; manualOnly?: boolean; category?: unknown; origin: string; leftOut?: number }): void {
    const name = skillName(raw.name);
    const instructions = raw.instructions.trim();
    if (!name || !instructions || this.skills.length >= LIMITS.skills || this.skillNames.has(name)) return;
    if (instructions.length > LIMITS.skillInstructions) { this.longSkills++; return; }
    let description = str(raw.description) ?? (firstLine(instructions).slice(0, 200) || `The ${name} skill.`);
    if (description.length > LIMITS.skillDescription) description = `${description.slice(0, LIMITS.skillDescription - 3)}...`;
    const category = skillCategory(raw.category);
    this.skillNames.add(name);
    if (hasShellBlocks(instructions)) this.shellSkills++;
    this.skills.push({ draft: { name, description, instructions, ...(category ? { category } : {}), ...(raw.manualOnly ? { manualOnly: true } : {}) }, origin: raw.origin, leftOut: raw.leftOut ?? 0 });
  }

  addConnector(connector: BundleConnector, removed: number): void {
    this.removed += removed;
    if (this.connectors.length >= LIMITS.connectors || this.connectorNames.has(connector.name)) return;
    this.connectorNames.add(connector.name);
    this.connectors.push(connector);
  }

  get empty(): boolean { return !this.instructions.length && !this.bots.length && !this.skills.length && !this.connectors.length; }

  bundle(source: SetupSource, extraNotes: SetupNote[] = []): SetupBundle | null {
    if (this.empty) return null;
    const notes = [...this.notes, ...extraNotes];
    if (this.shellSkills) notes.push({ key: "setup.note.shellBlocks", params: { count: this.shellSkills } });
    if (this.longSkills) notes.push({ key: "setup.note.skillsTooLong", params: { count: this.longSkills } });
    if (this.unresolved.length) notes.push({ key: "setup.note.unresolvedImports", params: { count: this.unresolved.length, files: this.unresolved.slice(0, 5).join(", ") } });
    return scrubBundle({ source, instructions: this.instructions, bots: this.bots, skills: this.skills, connectors: this.connectors,
      automations: [], channels: [], secretsLeftOut: this.removed, notes });
  }
}

/** Every folder under `root` holding a SKILL.md (a skill folder is not searched further), `maxDepth` levels down. */
export async function readSkillFolders(ctx: ReadContext, gather: Gather, root: string, options: { maxDepth: number; disabled?: (name: string, folder: string) => boolean; codex?: boolean }): Promise<void> {
  if (!await noLinks(ctx.base, root)) return;
  let budget: number = LIMITS.folders;
  const visit = async (folder: string, depth: number): Promise<void> => {
    if (budget-- <= 0) return;
    const text = await readText(ctx.base, join(folder, "SKILL.md"), LIMITS.skill);
    if (text === null) {
      if (depth < options.maxDepth) for (const inner of await subFolders(folder)) await visit(join(folder, inner), depth + 1);
      return;
    }
    const parsed = frontmatter(text);
    if (!parsed) return;
    const { data, body } = parsed;
    const name = str(data.name) ?? basename(folder);
    if (options.disabled?.(name, folder)) return;
    const metadata = isRecord(data.metadata) ? data.metadata : {};
    let manualOnly = truthy(data["disable-model-invocation"]) || metadata["opencode/autoinvoke"] === false;
    if (options.codex && !manualOnly) {
      const policy = await readText(ctx.base, join(folder, "agents", "openai.yaml"), LIMITS.skill);
      try { const parsedPolicy: unknown = policy ? parseYaml(policy, { maxAliasCount: 0 }) : null; manualOnly = isRecord(parsedPolicy) && isRecord(parsedPolicy.policy) && parsedPolicy.policy.allow_implicit_invocation === false; } catch { /* the skill still comes */ }
    }
    // Skills here are one file: anything beside SKILL.md stays behind (counted, never opened).
    const leftOut = (await readdir(folder).catch(() => [] as string[])).filter((entry) => entry !== "SKILL.md" && !entry.startsWith(".")).length;
    gather.addSkill({ name, description: data.description, instructions: body, manualOnly, category: metadata.category, origin: ctx.display(join(folder, "SKILL.md")), leftOut });
  };
  for (const folder of await subFolders(root)) await visit(join(root, folder), 1);
}

/** A command name from its path below the commands folder: `git/commit.md` is `git-commit`. */
export const commandName = (root: string, path: string, extension: string): string => relative(root, path).slice(0, -extension.length).split(sep).join("-");

/** Markdown command or prompt files under `root`, each a skill used only when asked for. */
export async function readCommandFiles(ctx: ReadContext, gather: Gather, root: string, maxDepth: number): Promise<void> {
  for (const path of await listFiles(ctx, root, (name) => name.endsWith(".md"), maxDepth)) {
    const text = await readText(ctx.base, path, LIMITS.skill);
    const parsed = text === null ? null : frontmatter(text);
    if (!parsed) continue;
    gather.addSkill({ name: commandName(root, path, ".md"), description: parsed.data.description, instructions: parsed.body, manualOnly: true, origin: ctx.display(path) });
  }
}

/** A bot from a Markdown agent file (Claude Code, Cursor, OpenCode, Gemini): frontmatter fields and the body as its instructions. */
export function botFromMarkdown(text: string, fallbackName: string): (Omit<BundleBot, "connectors">) | null {
  const parsed = frontmatter(text);
  if (!parsed) return null;
  const { data, body } = parsed;
  if (truthy(data.disable) || truthy(data.disabled) || data.kind === "remote") return null;
  const name = str(data.name) ?? fallbackName;
  const model = modelName(data.model);
  const color = typeof data.color === "string" ? CLAUDE_COLORS[data.color.trim().toLowerCase()] : undefined;
  return { name, role: str(data.description) ?? "", personality: body, ...(model ? { sourceModel: model } : {}), ...(color ? { color } : {}) };
}

/** A model a tool named (a string, or OpenCode's `{providerID, model}`); `inherit` and `default` name none. */
export function modelName(value: unknown): string | undefined {
  if (isRecord(value)) return str(value.providerID) && str(value.model) ? `${str(value.providerID)}/${str(value.model)}` : str(value.model);
  const model = str(value);
  return model && !/^(inherit|default)$/i.test(model) ? model : undefined;
}

/** Markdown agents under `root`, named by `nameOf` when the file has no `name`. */
export async function readMarkdownAgents(ctx: ReadContext, gather: Gather, root: string, maxDepth: number, nameOf: (path: string) => string = (path) => basename(path, ".md")): Promise<void> {
  for (const path of await listFiles(ctx, root, (name) => name.endsWith(".md"), maxDepth)) {
    const text = await readText(ctx.base, path, LIMITS.agent);
    const bot = text === null ? null : botFromMarkdown(text, nameOf(path));
    if (bot) gather.addBot(bot);
  }
}

/** `@path` references outside code blocks and code spans; quoted paths are not imports. */
export function importsOf(text: string): string[] {
  const found: string[] = [];
  let fence = false;
  for (const line of text.split("\n")) {
    if (/^\s*(```|~~~)/.test(line)) { fence = !fence; continue; }
    if (fence) continue;
    for (const match of line.replace(/`[^`]*`/g, " ").matchAll(/(?:^|\s)@((?:\\ |[^\s\\])+)/g)) {
      const raw = match[1]!.replace(/\\ /g, " ").replace(/[),;:!?]+$/, "").replace(/\.$/, "");
      if (/^["']/.test(raw) || !raw) continue;
      if (/^(~\/|\.{1,2}\/|\/)/.test(raw) || raw.includes("/") || /\.[A-Za-z0-9]{1,8}$/.test(raw)) found.push(raw);
    }
  }
  return found;
}

/**
 * An instruction file with its `@path` imports appended, each read at most once, `maxHops` deep.
 * Imports outside `ctx.base` (or missing, linked, oversized) are listed as unresolved, never read.
 */
export async function instructionsWithImports(ctx: ReadContext, path: string, maxHops: number): Promise<{ text: string; unresolved: string[] } | null> {
  const text = await readText(ctx.base, path, LIMITS.instructions);
  if (text === null) return null;
  const seen = new Set<string>([path]);
  const unresolved: string[] = [];
  const parts: string[] = [text];
  const follow = async (from: string, body: string, hops: number): Promise<void> => {
    if (hops >= maxHops) return;
    for (const raw of importsOf(body)) {
      const target = raw.startsWith("~/") ? join(ctx.home, raw.slice(2)) : isAbsolute(raw) ? raw : join(dirname(from), raw);
      if (seen.has(target)) continue;
      seen.add(target);
      const imported = await readText(ctx.base, target, LIMITS.instructions);
      if (imported === null) { unresolved.push(raw); continue; }
      parts.push(imported);
      await follow(target, imported, hops + 1);
    }
  };
  await follow(path, text, 0);
  return { text: parts.map((part) => part.trim()).filter(Boolean).join("\n\n"), unresolved };
}
