import { realpath } from "node:fs/promises";
import { basename, isAbsolute, join, relative, resolve, sep } from "node:path";
import { readText } from "../../crew/ai-apps.js";
import { jsonMember, parseToml, relaxedJson, type TomlTable } from "../../crew/ai-apps-parse.js";
import type { SetupBundle, SetupNote, ToolId } from "../types.js";
import { detectByReading, type Machine, type SetupSourceReader } from "./source.js";
import { addServers } from "./tool-connectors.js";
import {
  commandName, frontmatter, Gather, homeDisplay, instructionsWithImports, isRecord, LIMITS, listFiles, modelName,
  readCommandFiles, readMarkdownAgents, readSkillFolders, str, type ReadContext,
} from "./tool-read.js";

/**
 * The coding tools on this computer as setup sources: each tool's own instructions, agents (bots),
 * skills and commands (skills used only when asked for), and MCP servers (connectors). Only the files
 * named in onboarding/formats.md are opened; credential stores, sessions, history, auth and `.env`
 * files never are. A folder two tools share (`~/.agents/skills`) is read by the first tool here that
 * reads it, so the same skill is not offered twice.
 */
export const TOOL_ORDER: readonly ToolId[] = ["claudeCode", "codex", "cursor", "opencode", "gemini", "claudeDesktop"];

interface ToolPaths {
  claude: string; claudeState: string; codex: string; cursor: string; opencode: string; gemini: string; agentsSkills: string; desktop: string;
}

/** The folders each tool keeps its things in, honouring the tools' own overrides (absolute paths only). */
export function toolPaths(machine: Machine, home: string): ToolPaths {
  // The overrides name paths through the home folder as given; reading goes through its real path.
  const rebase = (path: string) => path === machine.home ? home : path.startsWith(machine.home + sep) ? home + path.slice(machine.home.length) : path;
  const env = (name: string) => { const value = machine.env[name]; return value && isAbsolute(value) ? rebase(resolve(value)) : null; };
  const claudeDir = env("CLAUDE_CONFIG_DIR");
  const config = env("XDG_CONFIG_HOME") ?? join(home, ".config");
  const desktop = machine.platform === "darwin" ? join(home, "Library", "Application Support", "Claude")
    : machine.platform === "win32" ? join(env("APPDATA") ?? join(home, "AppData", "Roaming"), "Claude") : join(config, "Claude");
  return {
    claude: claudeDir ?? join(home, ".claude"), claudeState: claudeDir ? join(claudeDir, ".claude.json") : join(home, ".claude.json"),
    codex: env("CODEX_HOME") ?? join(home, ".codex"), cursor: join(home, ".cursor"), opencode: env("OPENCODE_CONFIG_DIR") ?? join(config, "opencode"),
    gemini: join(env("GEMINI_CLI_HOME") ?? home, ".gemini"), agentsSkills: join(home, ".agents", "skills"), desktop,
  };
}

/** The agent, skill and command folders each tool reads, in tool order: the first tool listing a folder owns it. */
function folderClaims(paths: ToolPaths): [ToolId, string][] {
  const { claude, codex, cursor, opencode, gemini, agentsSkills } = paths;
  const claims: [ToolId, string[]][] = [
    ["claudeCode", [join(claude, "agents"), join(claude, "skills"), join(claude, "commands"), join(claude, "rules")]],
    ["codex", [agentsSkills, join(codex, "skills"), join(codex, "agents"), join(codex, "prompts")]],
    ["cursor", [join(cursor, "agents"), join(cursor, "skills"), join(cursor, "commands")]],
    ["opencode", ["agent", "agents", "mode", "modes", "skill", "skills", "command", "commands"].map((name) => join(opencode, name))],
    ["gemini", [join(gemini, "agents"), join(gemini, "skills"), join(gemini, "commands")]],
  ];
  return claims.flatMap(([tool, folders]) => folders.map((folder): [ToolId, string] => [tool, resolve(folder)]));
}

interface ToolRead { tool: ToolId; ctx: ReadContext; paths: ToolPaths; gather: Gather; owns(folder: string): boolean }

async function begin(tool: ToolId, machine: Machine): Promise<ToolRead> {
  const home = await realpath(machine.home).catch(() => machine.home);
  const paths = toolPaths(machine, home);
  const claims = folderClaims(paths);
  return {
    tool, paths, gather: new Gather(), ctx: { base: home, home, display: homeDisplay(home) },
    owns: (folder) => claims.find(([, path]) => path === resolve(folder))?.[0] === tool,
  };
}

const finish = (read: ToolRead, notes: SetupNote[] = []): SetupBundle | null => read.gather.bundle({ kind: "tool", tool: read.tool }, notes);

async function readJson(ctx: ReadContext, path: string): Promise<Record<string, unknown> | null> {
  const text = await readText(ctx.base, path, LIMITS.config);
  if (text === null) return null;
  try { const parsed: unknown = JSON.parse(relaxedJson(text)); return isRecord(parsed) ? parsed : null; } catch { return null; }
}

async function readToml(ctx: ReadContext, path: string, max: number = LIMITS.config): Promise<TomlTable | null> {
  const text = await readText(ctx.base, path, max);
  if (text === null) return null;
  try { return parseToml(text); } catch { return null; }
}

async function addInstructionFile(read: ToolRead, path: string, hops: number): Promise<void> {
  const found = await instructionsWithImports(read.ctx, path, hops);
  if (found) read.gather.addInstructions(read.ctx.display(path), found.text, found.unresolved);
}

async function claudeCode(machine: Machine): Promise<SetupBundle | null> {
  const read = await begin("claudeCode", machine);
  const { ctx, gather, paths } = read;
  await addInstructionFile(read, join(paths.claude, "CLAUDE.md"), 4);
  const rules = join(paths.claude, "rules");
  if (read.owns(rules)) {
    for (const path of await listFiles(ctx, rules, (name) => name.endsWith(".md"), 4)) {
      const text = await readText(ctx.base, path, LIMITS.instructions);
      const parsed = text === null ? null : frontmatter(text);
      // A rule with `paths` loads only for matching files: it is not a standing instruction.
      if (parsed && parsed.data.paths === undefined) gather.addInstructions(ctx.display(path), parsed.body);
    }
  }
  if (read.owns(join(paths.claude, "agents"))) await readMarkdownAgents(ctx, gather, join(paths.claude, "agents"), 4);
  if (read.owns(join(paths.claude, "skills"))) await readSkillFolders(ctx, gather, join(paths.claude, "skills"), { maxDepth: 1 });
  if (read.owns(join(paths.claude, "commands"))) await readCommandFiles(ctx, gather, join(paths.claude, "commands"), 3);
  // ~/.claude.json also keeps every project's history: only its top-level mcpServers member is parsed, never projects.*.
  const state = await readText(ctx.base, paths.claudeState, LIMITS.claudeJson);
  const servers = state === null ? undefined : jsonMember(state, "mcpServers");
  addServers(gather, isRecord(servers) ? servers : null, "mcpServers", ctx.display(paths.claudeState));
  return finish(read);
}

const CODEX_BUILTIN_AGENTS = new Set(["default", "worker", "explorer"]);

async function codex(machine: Machine): Promise<SetupBundle | null> {
  const read = await begin("codex", machine);
  const { ctx, gather, paths } = read;
  const configPath = join(paths.codex, "config.toml");
  const config = await readToml(ctx, configPath);
  // Codex reads the first non-empty of AGENTS.override.md and AGENTS.md.
  for (const name of ["AGENTS.override.md", "AGENTS.md"]) {
    const text = await readText(ctx.base, join(paths.codex, name), LIMITS.instructions);
    if (text?.trim()) { gather.addInstructions(ctx.display(join(paths.codex, name)), text); break; }
  }
  const developer = str(config?.developer_instructions);
  if (developer) gather.addInstructions(`${ctx.display(configPath)} developer_instructions`, developer);

  const skillsTable = isRecord(config?.skills) ? config.skills : {};
  const switchedOff = (Array.isArray(skillsTable.config) ? skillsTable.config : []).filter((item) => isRecord(item) && item.enabled === false) as Record<string, unknown>[];
  const disabled = (name: string, folder: string) => switchedOff.some((item) => item.name === name
    || (typeof item.path === "string" && [folder, join(folder, "SKILL.md")].includes(resolve(paths.codex, item.path.replace(/^~(?=\/)/, ctx.home)))));
  for (const root of [paths.agentsSkills, join(paths.codex, "skills")]) {
    if (read.owns(root)) await readSkillFolders(ctx, gather, root, { maxDepth: 4, disabled, codex: true });
  }
  if (read.owns(join(paths.codex, "prompts"))) await readCommandFiles(ctx, gather, join(paths.codex, "prompts"), 1);

  const agentsRoot = join(paths.codex, "agents");
  const addRole = (role: TomlTable | null, fallbackName: string, description?: unknown) => {
    if (!role) return;
    const name = str(role.name) ?? fallbackName;
    if (CODEX_BUILTIN_AGENTS.has(name)) return;
    const model = modelName(role.model);
    gather.addBot({ name, role: str(role.description) ?? str(description) ?? "", personality: str(role.developer_instructions) ?? "", ...(model ? { sourceModel: model } : {}) });
  };
  if (read.owns(agentsRoot)) {
    for (const path of await listFiles(ctx, agentsRoot, (name) => name.endsWith(".toml"), 4)) addRole(await readToml(ctx, path, LIMITS.agent), basename(path, ".toml"));
  }
  // [agents.<name>] tables declare a role inline with a config_file layer; scalar [agents] keys are settings.
  for (const [name, entry] of Object.entries(isRecord(config?.agents) ? config.agents : {})) {
    if (!isRecord(entry)) continue;
    const file = str(entry.config_file);
    const layer = file ? await readToml(ctx, resolve(paths.codex, file.replace(/^~(?=\/)/, ctx.home)), LIMITS.agent) : null;
    addRole({ ...(layer ?? {}), name: str(layer?.name) ?? name }, name, entry.description);
  }
  addServers(gather, isRecord(config?.mcp_servers) ? config.mcp_servers : null, "codex", ctx.display(configPath));
  return finish(read);
}

async function cursor(machine: Machine): Promise<SetupBundle | null> {
  const read = await begin("cursor", machine);
  const { ctx, gather, paths } = read;
  if (read.owns(join(paths.cursor, "agents"))) await readMarkdownAgents(ctx, gather, join(paths.cursor, "agents"), 1);
  if (read.owns(join(paths.cursor, "skills"))) await readSkillFolders(ctx, gather, join(paths.cursor, "skills"), { maxDepth: 4 });
  if (read.owns(join(paths.cursor, "commands"))) await readCommandFiles(ctx, gather, join(paths.cursor, "commands"), 3);
  const mcp = await readJson(ctx, join(paths.cursor, "mcp.json"));
  addServers(gather, isRecord(mcp?.mcpServers) ? mcp.mcpServers : null, "mcpServers", ctx.display(join(paths.cursor, "mcp.json")));
  // Cursor keeps its user rules in the app, not on disk.
  return finish(read, [{ key: "setup.note.cursorUserRules" }]);
}

const OPENCODE_BUILTIN_AGENTS = new Set(["build", "plan", "general", "explore", "title", "summary", "compaction"]);

async function opencode(machine: Machine): Promise<SetupBundle | null> {
  const read = await begin("opencode", machine);
  const { ctx, gather, paths } = read;
  const root = paths.opencode;
  const configPath = [join(root, "opencode.json"), join(root, "opencode.jsonc")];
  let config: Record<string, unknown> | null = null;
  let configOrigin = ctx.display(configPath[0]!);
  for (const path of configPath) { config = await readJson(ctx, path); if (config) { configOrigin = ctx.display(path); break; } }
  // Without its own AGENTS.md OpenCode reads ~/.claude/CLAUDE.md: that file comes with Claude Code, not twice.
  await addInstructionFile(read, join(root, "AGENTS.md"), 0);

  for (const folder of ["agent", "agents"]) {
    const agents = join(root, folder);
    if (read.owns(agents)) await readMarkdownAgents(ctx, gather, agents, 4, (path) => relative(agents, path).slice(0, -3).split(sep).join("/"));
  }
  for (const folder of ["mode", "modes"]) if (read.owns(join(root, folder))) await readMarkdownAgents(ctx, gather, join(root, folder), 1);
  for (const [name, entry] of [...Object.entries(isRecord(config?.agents) ? config.agents : {}), ...Object.entries(isRecord(config?.agent) ? config.agent : {})]) {
    if (!isRecord(entry) || OPENCODE_BUILTIN_AGENTS.has(name) || entry.disabled === true || entry.disable === true) continue;
    const model = modelName(entry.model);
    // A `{file:...}` prompt points at another file: it is not read here.
    const prompt = str(entry.system) ?? str(entry.prompt);
    gather.addBot({ name, role: str(entry.description) ?? "", personality: prompt && !/^\{file:[^}]*\}$/.test(prompt) ? prompt : "", ...(model ? { sourceModel: model } : {}) });
  }

  for (const folder of ["skill", "skills"]) if (read.owns(join(root, folder))) await readSkillFolders(ctx, gather, join(root, folder), { maxDepth: 4 });
  for (const folder of ["command", "commands"]) if (read.owns(join(root, folder))) await readCommandFiles(ctx, gather, join(root, folder), 4);
  for (const [name, entry] of [...Object.entries(isRecord(config?.commands) ? config.commands : {}), ...Object.entries(isRecord(config?.command) ? config.command : {})]) {
    if (isRecord(entry) && typeof entry.template === "string") gather.addSkill({ name, description: entry.description, instructions: entry.template, manualOnly: true, origin: configOrigin });
  }

  // V2 keeps servers under mcp.servers; V1 lists them directly under mcp.
  const mcp = isRecord(config?.mcp) ? config.mcp : {};
  const v2 = isRecord(mcp.servers) && Object.values(mcp.servers).every((entry) => isRecord(entry) && (typeof entry.type === "string" || "command" in entry || "url" in entry));
  addServers(gather, v2 ? mcp.servers as Record<string, unknown> : mcp, "opencode", configOrigin);
  return finish(read);
}

async function gemini(machine: Machine): Promise<SetupBundle | null> {
  const read = await begin("gemini", machine);
  const { ctx, gather, paths } = read;
  const root = paths.gemini;
  const settings = await readJson(ctx, join(root, "settings.json"));
  const context = isRecord(settings?.context) ? settings.context : {};
  const fileNames = (Array.isArray(context.fileName) ? context.fileName : [context.fileName]).map(str).filter((name): name is string => !!name && !name.includes("/") && !name.includes("\\"));
  for (const name of fileNames.length ? fileNames : ["GEMINI.md"]) await addInstructionFile(read, join(root, name), 5);

  if (read.owns(join(root, "agents"))) await readMarkdownAgents(ctx, gather, join(root, "agents"), 1);
  const skillSettings = isRecord(settings?.skills) ? settings.skills : {};
  const disabledSkills = new Set((Array.isArray(skillSettings.disabled) ? skillSettings.disabled : []).map(str).filter(Boolean));
  if (read.owns(join(root, "skills"))) await readSkillFolders(ctx, gather, join(root, "skills"), { maxDepth: 4, disabled: (name) => disabledSkills.has(name) });
  const commands = join(root, "commands");
  if (read.owns(commands)) {
    for (const path of await listFiles(ctx, commands, (name) => name.endsWith(".toml"), 4)) {
      const command = await readToml(ctx, path, LIMITS.skill);
      if (command && typeof command.prompt === "string") gather.addSkill({ name: commandName(commands, path, ".toml"), description: command.description, instructions: command.prompt, manualOnly: true, origin: ctx.display(path) });
    }
  }

  // Switched-off servers: settings' mcp.excluded (and mcp.allowed when set), and the enablement file the CLI writes.
  const mcpSettings = isRecord(settings?.mcp) ? settings.mcp : {};
  const lower = (list: unknown) => Array.isArray(list) ? new Set(list.map(str).filter((name): name is string => !!name).map((name) => name.toLowerCase())) : null;
  const excluded = lower(mcpSettings.excluded) ?? new Set<string>();
  const allowed = lower(mcpSettings.allowed);
  const enablement = await readJson(ctx, join(root, "mcp-server-enablement.json")) ?? {};
  const off = (name: string) => {
    const id = name.trim().toLowerCase();
    const state = enablement[id];
    return excluded.has(id) || (allowed !== null && !allowed.has(id)) || (isRecord(state) && state.enabled === false);
  };
  addServers(gather, isRecord(settings?.mcpServers) ? settings.mcpServers : null, "gemini", ctx.display(join(root, "settings.json")), off);
  return finish(read);
}

async function claudeDesktop(machine: Machine): Promise<SetupBundle | null> {
  const read = await begin("claudeDesktop", machine);
  const path = join(read.paths.desktop, "claude_desktop_config.json");
  const config = await readJson(read.ctx, path);
  addServers(read.gather, isRecord(config?.mcpServers) ? config.mcpServers : null, "mcpServers", read.ctx.display(path));
  return finish(read);
}

const READS: Record<ToolId, (machine: Machine) => Promise<SetupBundle | null>> = { claudeCode, codex, cursor, opencode, gemini, claudeDesktop };

/** One reader per coding tool, in the order the start screen lists them. */
export function toolSources(): SetupSourceReader[] {
  return TOOL_ORDER.map((tool) => {
    const reader: SetupSourceReader = {
      id: `tool:${tool}`,
      read: (machine) => READS[tool](machine),
      detect: (machine) => detectByReading(reader, machine),
    };
    return reader;
  });
}
