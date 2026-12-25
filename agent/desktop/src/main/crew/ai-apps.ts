import { constants } from "node:fs";
import { lstat, open, readdir, realpath } from "node:fs/promises";
import { isAbsolute, join, relative, sep } from "node:path";
import { parse as parseYaml } from "yaml";
import { connectorDirectory } from "../../connector-directory.js";
import { parsePaste } from "../../connector-paste.js";
import type { CustomServerSpec } from "../../connector-spec.js";
import { builtinConnectorIds, type SkillDraft } from "../../shared.js";
import { parseSkillMarkdown } from "../skills.js";
import { readBytes } from "../storage.js";
import { liftSecretArgs, secretValue } from "../connector-args.js";
import { jsonMember, parseToml, relaxedJson } from "./ai-apps-parse.js";

/**
 * Finds the skills and MCP servers of other AI apps on this computer. Only the paths below are
 * opened, plus `SKILL.md` inside each skill folder: no credential, session, history or `.env`
 * file is listed or read, links are never followed, and nothing found leaves this computer.
 */
export type AiApp = "claudeCode" | "claudeDesktop" | "cursor" | "codex" | "gemini" | "hermes" | "openclaw";
export const AI_APP_NAMES: Record<AiApp, string> = {
  claudeCode: "Claude Code", claudeDesktop: "Claude Desktop", cursor: "Cursor", codex: "Codex", gemini: "Gemini CLI", hermes: "Hermes Agent", openclaw: "OpenClaw",
};
export const AI_APP_ORDER: readonly AiApp[] = ["claudeCode", "codex", "cursor", "claudeDesktop", "gemini", "hermes", "openclaw"];

const CONFIG_MAX = 1024 * 1024;
/** ~/.claude.json also keeps every project's history; only its top-level mcpServers member is parsed. */
const CLAUDE_JSON_MAX = 256 * 1024 * 1024;
const SKILL_MAX = 96 * 1024;
const MAX_FOLDERS = 500;

export interface Machine { home: string; platform: NodeJS.Platform; env: Record<string, string | undefined> }
interface SkillRoot { app: AiApp; root: string; label: string; nested?: boolean; bundled?: string }
interface ToolFile { app: AiApp; path: string; format: "claudeJson" | "json" | "toml" | "yaml"; max: number; key: string }

/** Every place finding looks, and nothing else. */
export function aiAppPaths({ home, platform, env }: Machine): { skills: SkillRoot[]; tools: ToolFile[] } {
  const absolute = (value: string | undefined) => value && isAbsolute(value) ? value : null;
  const codex = absolute(env.CODEX_HOME) ?? join(home, ".codex");
  const hermes = absolute(env.HERMES_HOME) ?? join(home, ".hermes");
  const openclaw = absolute(env.OPENCLAW_STATE_DIR) ?? join(home, ".openclaw");
  const desktop = platform === "darwin" ? join(home, "Library", "Application Support", "Claude") : join(home, ".config", "Claude");
  return {
    skills: [
      { app: "claudeCode", root: join(home, ".claude", "skills"), label: "~/.claude/skills" },
      { app: "codex", root: join(codex, "skills"), label: "Codex skills" },
      { app: "hermes", root: join(hermes, "skills"), label: "Hermes skills", nested: true, bundled: join(hermes, "skills", ".bundled_manifest") },
      { app: "openclaw", root: join(openclaw, "skills"), label: "OpenClaw skills", nested: true },
      { app: "openclaw", root: join(openclaw, "workspace", "skills"), label: "OpenClaw workspace skills", nested: true },
    ],
    tools: [
      { app: "claudeCode", path: join(home, ".claude.json"), format: "claudeJson", max: CLAUDE_JSON_MAX, key: "mcpServers" },
      { app: "claudeDesktop", path: join(desktop, "claude_desktop_config.json"), format: "json", max: CONFIG_MAX, key: "mcpServers" },
      { app: "cursor", path: join(home, ".cursor", "mcp.json"), format: "json", max: CONFIG_MAX, key: "mcpServers" },
      { app: "codex", path: join(codex, "config.toml"), format: "toml", max: CONFIG_MAX, key: "mcp_servers" },
      { app: "gemini", path: join(home, ".gemini", "settings.json"), format: "json", max: CONFIG_MAX, key: "mcpServers" },
      { app: "hermes", path: join(hermes, "config.yaml"), format: "yaml", max: CONFIG_MAX, key: "mcp_servers" },
      { app: "openclaw", path: absolute(env.OPENCLAW_CONFIG_PATH) ?? join(openclaw, "openclaw.json"), format: "json", max: CONFIG_MAX, key: "mcp.servers" },
    ],
  };
}

/**
 * Whether `path` is reached without crossing a link: every part below the home folder (and the
 * path itself) must be a real file or folder. Paths outside the home folder are refused.
 */
export async function noLinks(home: string, path: string): Promise<boolean> {
  const rel = relative(home, path);
  if (!rel || rel.startsWith("..") || isAbsolute(rel)) return false;
  let at = home;
  for (const part of rel.split(sep)) {
    at = join(at, part);
    const info = await lstat(at).catch(() => null);
    if (!info || info.isSymbolicLink()) return false;
  }
  return true;
}

const decoder = new TextDecoder("utf-8", { fatal: true });
/** A regular file with no other hard link, of at most `max` bytes, as text; null otherwise. Shared with the setup sources (main/setup). */
export async function readText(home: string, path: string, max: number): Promise<string | null> {
  if (!await noLinks(home, path)) return null;
  let file;
  try { file = await open(path, constants.O_RDONLY | constants.O_NOFOLLOW | constants.O_NONBLOCK); } catch { return null; }
  try {
    const info = await file.stat();
    if (!info.isFile() || info.size > max || info.nlink > 1) return null;
    const text = decoder.decode(await readBytes(file, info.size));
    return text.includes("\0") ? null : text;
  } catch { return null; } finally { await file.close(); }
}

export interface FoundSkill { app: AiApp; name: string; description: string; label: string; draft: SkillDraft; leftOut: number }

/** Skill folders with a valid SKILL.md, in the order above; a name found twice keeps its first. */
export async function findSkills(machine: Machine): Promise<FoundSkill[]> {
  const home = await realpath(machine.home).catch(() => machine.home);
  const found: FoundSkill[] = [];
  const names = new Set<string>();
  for (const root of aiAppPaths({ ...machine, home }).skills) {
    if (!await noLinks(home, root.root)) continue;
    const bundled = root.bundled ? new Set((await readText(home, root.bundled, 256 * 1024) ?? "").split(/\r?\n/).map((line) => line.split(":")[0]!.trim()).filter(Boolean)) : new Set<string>();
    let budget = MAX_FOLDERS;
    const listed = async (folder: string) => (await readdir(folder, { withFileTypes: true }).catch(() => [])).filter((entry) => entry.isDirectory() && !entry.name.startsWith(".")).map((entry) => entry.name).sort();
    const visit = async (folder: string, label: string, deeper: boolean): Promise<void> => {
      if (budget-- <= 0) return;
      const text = await readText(home, join(folder, "SKILL.md"), SKILL_MAX);
      if (text === null) {
        if (deeper) for (const inner of await listed(folder)) await visit(join(folder, inner), `${label}/${inner}`, false);
        return;
      }
      let draft: SkillDraft;
      try { draft = parseSkillMarkdown(text); } catch { return; }
      if (names.has(draft.name) || bundled.has(draft.name)) return;
      names.add(draft.name);
      // Crew skills are one file: anything beside SKILL.md stays behind (counted, never opened).
      const leftOut = (await readdir(folder).catch(() => [] as string[])).filter((name) => name !== "SKILL.md" && !name.startsWith(".")).length;
      found.push({ app: root.app, name: draft.name, description: draft.description, label, draft, leftOut });
    };
    for (const folder of await listed(root.root)) await visit(join(root.root, folder), `${root.label}/${folder}`, root.nested === true);
  }
  return found;
}

const isRecord = (value: unknown): value is Record<string, unknown> => typeof value === "object" && value !== null && !Array.isArray(value);
const RESERVED = new Set<string>(["experiential", ...builtinConnectorIds, ...connectorDirectory.map((entry) => entry.id)]);

/** The name a server gets here: lowercase letters, digits, `_` and `-`; one of Crew's own names gets an `mcp-` prefix. */
export function importedServerName(raw: string): string {
  const slug = raw.trim().toLowerCase().replace(/[^a-z0-9_-]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 32).replace(/-+$/, "");
  const named = /^[a-z]/.test(slug) ? slug : slug ? `mcp-${slug}`.slice(0, 32) : "mcp-server";
  return RESERVED.has(named) ? `mcp-${named}`.slice(0, 32) : named;
}

/** An app's entry in the shape a pasted `mcpServers` block has. Token variables stay unresolved. Shared with the setup sources. */
export function pasteEntry(app: AiApp, raw: Record<string, unknown>): Record<string, unknown> {
  const headers = app === "codex" ? raw.http_headers : raw.headers;
  const strings = (value: unknown) => isRecord(value) ? Object.fromEntries(Object.entries(value).filter(([, item]) => ["string", "number", "boolean"].includes(typeof item)).map(([key, item]) => [key, String(item)])) : undefined;
  const url = typeof raw.httpUrl === "string" ? raw.httpUrl : typeof raw.url === "string" ? raw.url : undefined;
  if (url !== undefined) {
    const kind = String(raw.type ?? raw.transport ?? "");
    return { type: /sse/i.test(kind) && typeof raw.httpUrl !== "string" ? "sse" : "http", url, ...(strings(headers) ? { headers: strings(headers) } : {}) };
  }
  return { command: raw.command, ...(Array.isArray(raw.args) ? { args: raw.args.map((arg) => typeof arg === "number" ? String(arg) : arg) } : {}), ...(strings(raw.env) ? { env: strings(raw.env) } : {}) };
}

/** The raw {name: entry} map one app keeps, or null when its file is missing or unreadable. */
async function toolEntries(home: string, tool: ToolFile): Promise<Record<string, unknown> | null> {
  const text = await readText(home, tool.path, tool.max);
  if (text === null) return null;
  try {
    const parsed: unknown = tool.format === "claudeJson" ? { mcpServers: jsonMember(text, "mcpServers") }
      : tool.format === "toml" ? parseToml(text) : tool.format === "yaml" ? parseYaml(text, { maxAliasCount: 100 }) : JSON.parse(relaxedJson(text));
    let servers: unknown = parsed;
    for (const part of tool.key.split(".")) servers = isRecord(servers) ? servers[part] : undefined;
    return isRecord(servers) ? servers : null;
  } catch { return null; }
}

export interface FoundTool { app: AiApp; name: string; where: string; spec: CustomServerSpec; identity: string; missing: string[] }

/** The spec with every env and header value blank, secret-shaped args and URL query values removed; `missing` names every blanked value. */
export function withoutValues(spec: CustomServerSpec, missing: readonly string[] = []): { spec: CustomServerSpec; missing: string[]; removed: number } {
  const names = new Set(missing);
  let removed = 0;
  const blank = (values: Record<string, string> | undefined) => {
    if (!values) return undefined;
    for (const [name, value] of Object.entries(values)) { names.add(name); if (value) removed++; }
    return Object.fromEntries(Object.keys(values).map((name) => [name, ""]));
  };
  const headers = blank(spec.headers);
  // A key among the arguments becomes a variable to fill in (masked), not a blanked argument.
  const lifted = liftSecretArgs(spec, { blank: true });
  for (const name of lifted.lifted) { names.add(name); removed++; }
  // Environment values stay unless they are secrets: a port or a folder is not a key, and retyping it helps nobody.
  const env = lifted.spec.env && Object.fromEntries(Object.entries(lifted.spec.env).map(([name, value]) => {
    if (!secretValue(name, value)) return [name, value];
    names.add(name); removed++;
    return [name, ""];
  }));
  const args = lifted.spec.args;
  let url = spec.url;
  if (url) {
    try {
      const parsed = new URL(url);
      for (const key of [...parsed.searchParams.keys()]) if (/key|token|secret|auth|password|sig/i.test(key)) { parsed.searchParams.set(key, ""); names.add(key); removed++; }
      if (parsed.username || parsed.password) { parsed.username = ""; parsed.password = ""; removed++; }
      url = parsed.toString();
    } catch { /* parsePaste already checked it */ }
  }
  return { spec: { ...spec, ...(headers ? { headers } : {}), ...(env ? { env } : {}), ...(args ? { args } : {}), ...(url ? { url } : {}) }, missing: [...names], removed };
}

const identityOf = (spec: CustomServerSpec) => spec.transport === "stdio" ? `command ${JSON.stringify([spec.command, ...(spec.args ?? [])])}` : `url ${spec.url}`;

/** Every server the apps list, normalized; a server two apps list (same address or command) is kept once. */
export async function findTools(machine: Machine): Promise<FoundTool[]> {
  const home = await realpath(machine.home).catch(() => machine.home);
  const found: FoundTool[] = [];
  const names = new Set<string>();
  const identities = new Set<string>();
  for (const tool of aiAppPaths({ ...machine, home }).tools) {
    for (const [rawName, raw] of Object.entries(await toolEntries(home, tool) ?? {})) {
      if (!isRecord(raw)) continue;
      const name = importedServerName(rawName);
      const parsed = parsePaste(JSON.stringify({ mcpServers: { [name]: pasteEntry(tool.app, raw) } }));
      if ("error" in parsed) continue;
      // Values never come along: an env or header value is a key or a token more often than not. Names stay, to fill in.
      const { spec, missing } = withoutValues(parsed.servers[0]!.spec, parsed.servers[0]!.missing);
      const identity = identityOf(spec);
      if (names.has(spec.name) || identities.has(identity)) continue;
      names.add(spec.name);
      identities.add(identity);
      const where = spec.transport === "stdio" ? [spec.command, ...(spec.args ?? [])].join(" ").slice(0, 80) : (spec.url ?? "");
      found.push({ app: tool.app, name: spec.name, where, spec, identity, missing });
    }
  }
  return found;
}
