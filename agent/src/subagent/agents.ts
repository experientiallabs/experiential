/**
 * Subagent definitions: Markdown files with frontmatter, adapted from the upstream agent's
 * subagent example (MIT licensed).
 *
 * A definition names an agent a task can run as:
 *
 *     ---
 *     name: reviewer
 *     description: Reviews a change for bugs
 *     model: neon            # optional, any spelling a task's `model` accepts
 *     tools: read, bash      # optional, a subset of the parent's tools
 *     ---
 *     The system prompt text the subagent gets on top of exp-code's own.
 *
 * User definitions live in `~/.exp-code/agents/` (`EXP_CODE_HOME/agents`), project definitions in
 * the nearest `.exp-code/agents/` above the working directory. A project definition is written by
 * whoever controls the repository, so running one needs the project to be trusted (or the user's
 * confirmation in the terminal UI); a project definition wins over a user one of the same name.
 */

import { readdirSync, readFileSync, realpathSync, statSync } from "node:fs";
import { dirname, join } from "node:path";
import { parseFrontmatter } from "@earendil-works/pi-coding-agent";

/** The project directory definitions are read from, under the project root. */
export const PROJECT_AGENTS_DIR = join(".exp-code", "agents");

export interface AgentDefinition {
  name: string;
  description: string;
  /** The model name the agent runs on when a task names none. */
  model?: string;
  /** The tools the agent may use (intersected with the parent's); all of the parent's when unset. */
  tools?: string[];
  /** Tools the agent may never use, even when the parent has them (a host's per-teammate setting). */
  excludeTools?: string[];
  /** The agent's own instructions, appended to the system prompt. */
  systemPrompt: string;
  /** `host`: supplied by the program running the session (a desktop teammate), not read from a file. */
  source: "user" | "project" | "host";
  filePath: string;
}

/** An agent definition a host hands a session directly, such as a desktop app's teammates. */
export interface HostAgent {
  name: string;
  description: string;
  model?: string;
  tools?: string[];
  excludeTools?: string[];
  systemPrompt: string;
}

/** Host definitions as session definitions; a later entry with the same name replaces an earlier one. */
export function hostAgentDefinitions(agents: readonly HostAgent[]): AgentDefinition[] {
  const byName = new Map<string, AgentDefinition>();
  for (const agent of agents) {
    const name = agent.name.trim();
    if (name === "") continue;
    byName.set(name, {
      name,
      description: agent.description.trim(),
      model: agent.model?.trim() || undefined,
      tools: agent.tools,
      ...(agent.excludeTools?.length ? { excludeTools: [...agent.excludeTools] } : {}),
      systemPrompt: agent.systemPrompt.trim(),
      source: "host",
      filePath: "(host)"
    });
  }
  return [...byName.values()];
}

/** Frontmatter values are whatever YAML parsed; a type alias so it satisfies `Record<string, unknown>`. */
type AgentFrontmatter = { name?: unknown; description?: unknown; model?: unknown; tools?: unknown };

/**
 * `tools: read, bash` and `tools: [read, bash]` are both in use. Without a `tools` field the agent
 * gets the parent's tools (undefined); a field that is present always narrows them, so an empty
 * list (`tools: []`) or a value that is not a list means no tools, never all of them.
 */
export function parseToolList(value: unknown): string[] | undefined {
  if (value === undefined || value === null) return undefined;
  const raw = Array.isArray(value) ? value : typeof value === "string" ? value.split(",") : [];
  return raw
    .filter((tool): tool is string => typeof tool === "string")
    .map((tool) => tool.trim())
    .filter(Boolean);
}

/** The definitions in one directory; a file that cannot be read or parsed is skipped. */
export function loadAgentsFromDir(dir: string, source: "user" | "project"): AgentDefinition[] {
  let entries: string[];
  try {
    entries = readdirSync(dir).filter((name) => name.endsWith(".md")).sort();
  } catch {
    return [];
  }
  const agents: AgentDefinition[] = [];
  for (const entry of entries) {
    const filePath = join(dir, entry);
    try {
      if (!statSync(filePath).isFile()) continue;
      const { frontmatter, body } = parseFrontmatter<AgentFrontmatter>(readFileSync(filePath, "utf8"));
      if (typeof frontmatter.name !== "string" || frontmatter.name.trim() === "" || typeof frontmatter.description !== "string") continue;
      agents.push({
        name: frontmatter.name.trim(),
        description: frontmatter.description.trim(),
        model: typeof frontmatter.model === "string" && frontmatter.model.trim() !== "" ? frontmatter.model.trim() : undefined,
        tools: parseToolList(frontmatter.tools),
        systemPrompt: body.trim(),
        source,
        filePath
      });
    } catch {
      // One bad file costs only itself.
    }
  }
  return agents;
}

function isDirectory(path: string): boolean {
  try {
    return statSync(path).isDirectory();
  } catch {
    return false;
  }
}

/** The nearest `.exp-code/agents` at or above `cwd`, if any. */
export function findProjectAgentsDir(cwd: string): string | undefined {
  let current = cwd;
  for (;;) {
    const candidate = join(current, PROJECT_AGENTS_DIR);
    if (isDirectory(candidate)) return candidate;
    const parent = dirname(current);
    if (parent === current) return undefined;
    current = parent;
  }
}

export interface AgentDiscovery {
  agents: AgentDefinition[];
  projectAgentsDir?: string;
}

/** Every definition the session can run, by name (a project definition replaces a user one). */
export function discoverAgents(cwd: string, userAgentsDir: string | undefined): AgentDiscovery {
  const projectAgentsDir = findProjectAgentsDir(cwd);
  const byName = new Map<string, AgentDefinition>();
  // The user directory is the home's own; it can sit inside a project tree (a home checkout).
  const sameDir = projectAgentsDir !== undefined && userAgentsDir !== undefined && realPath(projectAgentsDir) === realPath(userAgentsDir);
  if (userAgentsDir !== undefined) for (const agent of loadAgentsFromDir(userAgentsDir, "user")) byName.set(agent.name, agent);
  if (projectAgentsDir !== undefined && !sameDir) for (const agent of loadAgentsFromDir(projectAgentsDir, "project")) byName.set(agent.name, agent);
  return { agents: [...byName.values()], projectAgentsDir };
}

function realPath(path: string): string {
  try {
    return realpathSync(path);
  } catch {
    return path;
  }
}

/** One line per definition, for the tool description and errors. */
export function describeAgents(agents: readonly AgentDefinition[]): string {
  if (agents.length === 0) return "none";
  return agents.map((agent) => `${agent.name} (${agent.source}${agent.model ? `, model ${agent.model}` : ""}): ${agent.description}`).join("; ");
}
