import { realpath } from "node:fs/promises";
import { basename, join, relative, sep } from "node:path";
import { readText } from "../../crew/ai-apps.js";
import { parseToml, relaxedJson } from "../../crew/ai-apps-parse.js";
import { emptyBundle, type SetupBundle } from "../types.js";
import type { Machine } from "./source.js";
import { addServers } from "./tool-connectors.js";
import {
  frontmatter, Gather, instructionsWithImports, isRecord, LIMITS, listFiles, modelName, readMarkdownAgents, readSkillFolders, str, type ReadContext,
} from "./tool-read.js";

/**
 * A project folder the person picked: its instruction files, Cursor rules, agents, skills and MCP
 * servers. The folder may be outside the home folder, so it is the reading boundary itself: every
 * file is read through `readText` with the picked folder as base, which refuses a link at any level
 * below it, hard links, oversized and binary files. node_modules and .git are never entered and
 * nothing is read deeper than six levels.
 */
const INSTRUCTION_FILES = ["CLAUDE.md", "CLAUDE.local.md", join(".claude", "CLAUDE.md"), "AGENTS.md", "GEMINI.md"];
const MAX_DEPTH = 6;

export async function readProjectFolder(machine: Machine, path: string): Promise<SetupBundle> {
  const name = basename(path) || path;
  const source = { kind: "file" as const, name };
  const base = await realpath(path).catch(() => null);
  if (!base) return emptyBundle(source);
  const home = await realpath(machine.home).catch(() => machine.home);
  const ctx: ReadContext = { base, home, display: (file) => [name, ...relative(base, file).split(sep)].join("/") };
  const gather = new Gather();
  // Levels below `base` a walk starting at `root` may still go.
  const depthLeft = (root: string) => Math.max(1, MAX_DEPTH - relative(base, root).split(sep).length + 1);

  for (const file of INSTRUCTION_FILES) {
    const found = await instructionsWithImports(ctx, join(base, file), file.includes("CLAUDE") ? 4 : file === "GEMINI.md" ? 5 : 0);
    if (found) gather.addInstructions(ctx.display(join(base, file)), found.text, found.unresolved);
  }

  // Cursor rules: an always-applied rule (or one with no globs) is a standing instruction; the others are skills used when asked for.
  const rules = join(base, ".cursor", "rules");
  for (const file of await listFiles(ctx, rules, (entry) => entry.endsWith(".mdc"), depthLeft(rules))) {
    const text = await readText(base, file, LIMITS.instructions);
    const parsed = text === null ? null : frontmatter(text);
    if (!parsed || !parsed.body.trim()) continue;
    const globs = parsed.data.globs;
    const hasGlobs = Array.isArray(globs) ? globs.length > 0 : !!str(globs);
    if (parsed.data.alwaysApply === true || !hasGlobs) gather.addInstructions(ctx.display(file), parsed.body);
    else gather.addSkill({ name: basename(file, ".mdc"), description: parsed.data.description, instructions: parsed.body, manualOnly: true, origin: ctx.display(file) });
  }

  for (const folder of [".claude", ".cursor", ".opencode"]) {
    const agents = join(base, folder, "agents");
    await readMarkdownAgents(ctx, gather, agents, folder === ".cursor" ? 1 : depthLeft(agents));
  }
  const codexAgents = join(base, ".codex", "agents");
  for (const file of await listFiles(ctx, codexAgents, (entry) => entry.endsWith(".toml"), depthLeft(codexAgents))) {
    const text = await readText(base, file, LIMITS.agent);
    let role: Record<string, unknown> | null = null;
    try { role = text === null ? null : parseToml(text); } catch { role = null; }
    if (!role) continue;
    const model = modelName(role.model);
    gather.addBot({ name: str(role.name) ?? basename(file, ".toml"), role: str(role.description) ?? "", personality: str(role.developer_instructions) ?? "", ...(model ? { sourceModel: model } : {}) });
  }

  for (const folder of [".claude", ".agents", ".cursor", ".opencode"]) {
    const skills = join(base, folder, "skills");
    await readSkillFolders(ctx, gather, skills, { maxDepth: Math.min(4, depthLeft(skills)), codex: folder === ".agents" });
  }

  for (const file of [".mcp.json", join(".cursor", "mcp.json")]) {
    const text = await readText(base, join(base, file), LIMITS.config);
    let config: unknown = null;
    try { config = text === null ? null : JSON.parse(relaxedJson(text)); } catch { config = null; }
    if (isRecord(config) && isRecord(config.mcpServers)) addServers(gather, config.mcpServers, "mcpServers", ctx.display(join(base, file)));
  }

  return gather.bundle(source) ?? emptyBundle(source);
}
