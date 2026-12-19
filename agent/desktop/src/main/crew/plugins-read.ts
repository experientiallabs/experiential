import { createHash } from "node:crypto";
import { serverCapabilities, type CapabilityChange, type ServerCapabilities } from "../../connector-capabilities.js";
import { constants } from "node:fs";
import { lstat, open, readdir } from "node:fs/promises";
import { join } from "node:path";
import { parsePaste } from "../../connector-paste.js";
import type { CustomServerSpec } from "../../connector-spec.js";
import type { SkillDraft } from "../../shared.js";
import { parseSkillMarkdown } from "../skills.js";
import { readBytes } from "../storage.js";

/**
 * Reads an agent-plugin folder for a person to review: `.claude-plugin/plugin.json` (the manifest),
 * `skills/<name>/SKILL.md`, `commands/*.md`, `agents/`, `hooks/` and `.mcp.json`. Nothing is
 * written and nothing runs. Links are never followed.
 */
export const PLUGIN_MANIFEST = ".claude-plugin/plugin.json";
export const PLUGIN_LIMITS = { files: 2000, fileBytes: 1024 * 1024, totalBytes: 24 * 1024 * 1024, depth: 8 } as const;
const SKIPPED = new Set([".DS_Store", "__MACOSX", ".git", "node_modules", "__pycache__"]);

export interface PluginFile { path: string; data: Buffer }
export interface PluginFolder { files: PluginFile[]; leftOut: number }

/** Every regular file of the folder within the limits; links, devices and oversized files are counted, not read. */
export async function readPluginFolder(root: string): Promise<PluginFolder> {
  const info = await lstat(root);
  if (!info.isDirectory()) throw new Error("Choose the plugin's folder.");
  const files: PluginFile[] = [];
  let leftOut = 0;
  let total = 0;
  const seen = new Set<string>();
  const walk = async (folder: string, prefix: string, depth: number): Promise<void> => {
    for (const entry of (await readdir(folder, { withFileTypes: true })).sort((a, b) => a.name.localeCompare(b.name))) {
      if (SKIPPED.has(entry.name)) continue;
      const path = prefix ? `${prefix}/${entry.name}` : entry.name;
      const key = path.toLowerCase();
      if (seen.has(key)) throw new Error(`This plugin has the file ${path} more than once.`);
      seen.add(key);
      if (entry.isDirectory()) {
        if (depth >= PLUGIN_LIMITS.depth) leftOut += 1;
        else await walk(join(folder, entry.name), path, depth + 1);
        continue;
      }
      if (!entry.isFile()) { leftOut += 1; continue; }
      const file = await open(join(folder, entry.name), constants.O_RDONLY | constants.O_NOFOLLOW | constants.O_NONBLOCK);
      try {
        const stats = await file.stat();
        if (!stats.isFile() || stats.size > PLUGIN_LIMITS.fileBytes || files.length >= PLUGIN_LIMITS.files || total + stats.size > PLUGIN_LIMITS.totalBytes) { leftOut += 1; continue; }
        total += stats.size;
        files.push({ path, data: await readBytes(file, stats.size) });
      } finally { await file.close(); }
    }
  };
  await walk(root, "", 0);
  return { files, leftOut };
}

export interface PluginManifest { name: string; version?: string; description: string; skills?: unknown; commands?: unknown; agents?: unknown; hooks?: unknown; mcpServers?: unknown }

/** One skill or command as the review shows it. `draft` is what installing adds; `error` why it is left out. */
export interface ReviewedSkill {
  name: string;
  description: string;
  kind: "skill" | "command";
  /** Files beside SKILL.md (scripts, references): Crew skills are one file, so these stay out. */
  otherFiles: number;
  /** Its instructions refer to the plugin's own folder, which is not kept. */
  usesPluginFiles: boolean;
  draft?: SkillDraft;
  error?: string;
}
export type { ServerCapabilities };
export interface ReviewedServer { name: string; where: string; spec?: CustomServerSpec; capabilities?: ServerCapabilities; error?: string }
export interface PluginReview {
  name: string;
  version?: string;
  description: string;
  digest: string;
  skills: ReviewedSkill[];
  commands: ReviewedSkill[];
  servers: ReviewedServer[];
  /** Parts Crew never adds: agents and hooks. */
  notAdded: { kind: "agents" | "hooks"; names: string[] }[];
  /** Files the reader left out (links, oversized, too deep). */
  leftOut: number;
  /** Set when a plugin of this name is already added: what this version changes, read without running anything. */
  upgrade?: PluginUpgrade;
}
/** A plugin's next version against the one added. */
export interface PluginUpgrade {
  id: string;
  fromVersion?: string;
  skills: { added: string[]; changed: string[]; removed: string[] };
  servers: ({ name: string; kind: "new" | "removed" } | { name: string; kind: "changed"; changes: CapabilityChange[] })[];
}

const decoder = new TextDecoder("utf-8", { fatal: true });
const text = (file: PluginFile | undefined): string | null => {
  if (!file) return null;
  try { const value = decoder.decode(file.data); return value.includes("\0") ? null : value; } catch { return null; }
};
const isRecord = (value: unknown): value is Record<string, unknown> => typeof value === "object" && value !== null && !Array.isArray(value);
const clean = (path: string) => path.replace(/\\/g, "/").split("/").filter((part) => part && part !== "." && part !== "..").join("/");
const pathsIn = (value: unknown): string[] => (Array.isArray(value) ? value : [value]).filter((item): item is string => typeof item === "string").map(clean);
const under = (path: string, folder: string) => folder === "" || path === folder || path.startsWith(`${folder}/`);
const base = (path: string) => path.split("/").at(-1)!.replace(/\.md$/i, "");

function json(files: readonly PluginFile[], path: string): unknown {
  const value = text(files.find((file) => file.path === path));
  if (value === null) return undefined;
  try { return JSON.parse(value.replace(/^\uFEFF/, "")); } catch { return undefined; }
}

export function readManifest(files: readonly PluginFile[]): PluginManifest {
  const raw = json(files, PLUGIN_MANIFEST);
  if (!files.some((file) => file.path === PLUGIN_MANIFEST)) throw new Error("This folder is not a plugin: it has no .claude-plugin/plugin.json.");
  if (!isRecord(raw)) throw new Error("This plugin's .claude-plugin/plugin.json cannot be read.");
  const name = typeof raw.name === "string" ? raw.name.trim() : "";
  if (!name || name.length > 100 || !/^[\p{L}\p{N}]/u.test(name)) throw new Error("This plugin's manifest has no usable name.");
  const version = typeof raw.version === "string" && raw.version.trim() && raw.version.length <= 40 ? raw.version.trim() : undefined;
  const description = typeof raw.description === "string" ? raw.description.trim().slice(0, 2000) : "";
  return { name, ...(version ? { version } : {}), description, skills: raw.skills, commands: raw.commands, agents: raw.agents, hooks: raw.hooks, mcpServers: raw.mcpServers };
}

/** sha256 over every file's path and content, in a fixed order: the same plugin gives the same digest. */
export function pluginDigest(files: readonly PluginFile[]): string {
  const hash = createHash("sha256");
  for (const line of files.map((file) => `${JSON.stringify(file.path)} ${createHash("sha256").update(file.data).digest("hex")}\n`).sort()) hash.update(line);
  return hash.digest("hex");
}

function reviewSkills(files: readonly PluginFile[], manifest: PluginManifest, taken: ReadonlySet<string>): ReviewedSkill[] {
  const places = ["skills", ...pathsIn(manifest.skills)];
  const skillFiles = files.filter((file) => /(^|\/)SKILL\.md$/i.test(file.path) && places.some((place) => under(file.path, place)));
  const seen = new Set<string>();
  return skillFiles.map((file): ReviewedSkill => {
    const folder = file.path.split("/").slice(0, -1).join("/");
    const otherFiles = files.filter((other) => other !== file && under(other.path, folder)).length;
    const source = text(file);
    const fallback = base(folder || file.path);
    try {
      if (source === null) throw new Error(`${file.path} can't be read as text.`);
      const draft = parseSkillMarkdown(source);
      const error = seen.has(draft.name) ? `Two skills of this plugin are called ${draft.name}.` : taken.has(draft.name) ? `A skill called ${draft.name} is already added.` : undefined;
      seen.add(draft.name);
      return { name: draft.name, description: draft.description, kind: "skill", otherFiles, usesPluginFiles: source.includes("CLAUDE_PLUGIN_ROOT"), ...(error ? { error } : { draft }) };
    } catch (error) {
      return { name: fallback, description: "", kind: "skill", otherFiles, usesPluginFiles: false, error: (error as Error).message };
    }
  }).sort((a, b) => a.name.localeCompare(b.name));
}

const commandName = (path: string) => base(path).toLowerCase().replace(/[^a-z0-9-]+/g, "-").replace(/-{2,}/g, "-").replace(/^-|-$/g, "").slice(0, 64);

/** Each command becomes a skill only a person runs: the model never picks it on its own. */
function reviewCommands(files: readonly PluginFile[], manifest: PluginManifest, skillNames: ReadonlySet<string>, taken: ReadonlySet<string>): ReviewedSkill[] {
  const places = ["commands", ...pathsIn(manifest.commands)];
  const seen = new Set<string>();
  return files.filter((file) => /\.md$/i.test(file.path) && places.some((place) => under(file.path, place))).map((file): ReviewedSkill => {
    const name = commandName(file.path);
    const source = text(file);
    const body = (source ?? "").replace(/^\uFEFF/, "").replace(/\r\n?/g, "\n");
    const front = /^---\n([\s\S]*?)\n---(?:\n|$)/.exec(body);
    const described = front ? /^description:\s*(.+)$/m.exec(front[1]!)?.[1]?.trim().replace(/^["']|["']$/g, "") : undefined;
    const instructions = (front ? body.slice(front[0].length) : body).trim();
    const firstLine = instructions.split("\n").find((line) => line.trim())?.replace(/^#+\s*/, "").trim();
    const description = (described || firstLine || `Runs /${name}.`).slice(0, 1024);
    const error = !name ? `${file.path} has no name that can be a command.`
      : source === null ? `${file.path} can't be read as text.`
      : !instructions ? `${file.path} is empty.`
      : instructions.length > 20_000 ? `${file.path} is longer than 20,000 characters.`
      : skillNames.has(name) ? `/${name} is also the name of a skill in this plugin.`
      : seen.has(name) ? `Two commands of this plugin are called /${name}.`
      : taken.has(name) ? `A skill called ${name} is already added.` : undefined;
    seen.add(name);
    const draft: SkillDraft = { name, description, instructions, manualOnly: true };
    return { name, description, kind: "command", otherFiles: 0, usesPluginFiles: body.includes("CLAUDE_PLUGIN_ROOT"), ...(error ? { error } : { draft }) };
  }).sort((a, b) => a.name.localeCompare(b.name));
}

/** The server entries of `.mcp.json`, files the manifest names, and what it holds inline. */
function serverEntries(files: readonly PluginFile[], manifest: PluginManifest): [string, unknown][] {
  const unwrap = (value: unknown) => isRecord(value) && isRecord(value.mcpServers) ? value.mcpServers : value;
  const sources: unknown[] = [];
  if (files.some((file) => file.path === ".mcp.json")) sources.push(json(files, ".mcp.json"));
  for (const path of pathsIn(manifest.mcpServers)) sources.push(json(files, path));
  for (const inline of (Array.isArray(manifest.mcpServers) ? manifest.mcpServers : [manifest.mcpServers]).filter(isRecord)) sources.push(inline);
  const out = new Map<string, unknown>();
  for (const source of sources.map(unwrap)) if (isRecord(source)) for (const [name, entry] of Object.entries(source)) if (!out.has(name)) out.set(name, entry);
  return [...out];
}

function reviewServers(files: readonly PluginFile[], manifest: PluginManifest, takenServers: ReadonlySet<string>): ReviewedServer[] {
  return serverEntries(files, manifest).map(([name, entry]): ReviewedServer => {
    if (JSON.stringify(entry ?? null).includes("CLAUDE_PLUGIN_ROOT")) return { name, where: "", error: "Runs a program from inside the plugin, which Crew does not keep." };
    const parsed = parsePaste(JSON.stringify({ mcpServers: { [name]: entry } }));
    if ("error" in parsed) return { name, where: "", error: parsed.error };
    const spec = parsed.servers[0]!.spec;
    const where = spec.transport === "stdio" ? [spec.command, ...(spec.args ?? [])].join(" ").slice(0, 80) : (spec.url ?? "");
    if (takenServers.has(spec.name.toLowerCase())) return { name: spec.name, where, error: `A connector called ${spec.name} is already added.` };
    return { name: spec.name, where, spec, capabilities: serverCapabilities(spec) };
  }).sort((a, b) => a.name.localeCompare(b.name));
}

function partNames(files: readonly PluginFile[], folder: string, declared: unknown, extension: RegExp): string[] {
  const places = [folder, ...pathsIn(declared)];
  const named = files.filter((file) => extension.test(file.path) && places.some((place) => under(file.path, place))).map((file) => base(file.path).replace(/\.json$/i, ""));
  const inline = isRecord(declared) ? Object.keys(declared) : [];
  return [...new Set([...named, ...inline])].sort().slice(0, 50);
}

/**
 * What installing would add: every skill and command (with the reason one is left out), every MCP
 * server (added as a switched-off connector), and the agents and hooks that are never added.
 * `takenSkills` are names already in the target library; `takenServers` lower-case connector names.
 */
export function reviewPlugin(folder: PluginFolder, takenSkills: ReadonlySet<string>, takenServers: ReadonlySet<string>): PluginReview {
  const files = folder.files.filter((file) => !file.path.split("/").some((part) => SKIPPED.has(part)));
  const manifest = readManifest(files);
  const skills = reviewSkills(files, manifest, takenSkills);
  const commands = reviewCommands(files, manifest, new Set(skills.map((skill) => skill.name)), takenSkills);
  // Hook events by name: from hooks/hooks.json, the files the manifest names, and what it holds inline.
  const hookKeys = (value: unknown, fallback: string) => {
    const inner = isRecord(value) && isRecord(value.hooks) ? value.hooks : value;
    return isRecord(inner) ? Object.keys(inner) : [fallback];
  };
  const hookFiles = new Set([...(files.some((file) => file.path === "hooks/hooks.json") ? ["hooks/hooks.json"] : []), ...pathsIn(manifest.hooks)]);
  const hooks = [...[...hookFiles].flatMap((path) => hookKeys(json(files, path), path)),
    ...(Array.isArray(manifest.hooks) ? manifest.hooks : [manifest.hooks]).filter(isRecord).flatMap((value) => hookKeys(value, "plugin.json"))].sort().slice(0, 50);
  const notAdded = [
    { kind: "agents" as const, names: partNames(files, "agents", manifest.agents, /\.md$/i) },
    { kind: "hooks" as const, names: [...new Set(hooks)] },
  ].filter((part) => part.names.length > 0);
  return { name: manifest.name, ...(manifest.version ? { version: manifest.version } : {}), description: manifest.description, digest: pluginDigest(files),
    skills, commands, servers: reviewServers(files, manifest, takenServers), notAdded, leftOut: folder.leftOut };
}
