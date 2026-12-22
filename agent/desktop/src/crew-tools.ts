/**
 * A Crew bot's tool settings (`extensions.tools` on the bot) and the tool policy they make. Pure
 * and shared: the host turns them into the run's `ToolPolicy`, the Tools tab edits them.
 */
import type { ToolPolicy, ToolScope } from "../../src/runner/tool-policy.js";

export const TOOLS_FEATURE_ID = "tools";

export type ToolGroupId = "web" | "images" | "audio" | "video" | "browser" | "files" | "apps" | "teammates";
export type AppAccess = "off" | "read" | "write";

export interface ToolGroup {
  id: ToolGroupId;
  label: string;
  /** What the group does, in a few words. */
  hint: string;
  /** Tool names and `prefix*` entries the group covers. */
  tools: readonly string[];
}

/** Connector tools: the built-in connectors' prefixes and every remote MCP server's namespace. */
const APP_TOOLS = ["github_*", "slack_*", "mcp__*"] as const;

export const TOOL_GROUPS: readonly ToolGroup[] = [
  { id: "web", label: "Web", hint: "Search the web and read pages", tools: ["web_search", "web_fetch"] },
  { id: "files", label: "Files and shell", hint: "Read, write and run commands in its folder", tools: ["read", "write", "edit", "bash", "grep", "find", "ls"] },
  { id: "images", label: "Images", hint: "Make and edit pictures", tools: ["generate_image", "edit_image"] },
  { id: "audio", label: "Audio", hint: "Speak and transcribe", tools: ["speak", "transcribe"] },
  { id: "video", label: "Video", hint: "Make video clips", tools: ["generate_video"] },
  { id: "browser", label: "Browser", hint: "Use your shared Chrome tabs", tools: ["host_browser"] },
  { id: "apps", label: "Connected apps", hint: "GitHub, Slack and your MCP servers", tools: APP_TOOLS },
  { id: "teammates", label: "Teammates", hint: "Hand work to subagents and teammates", tools: ["subagent"] },
];

/** exp-code's own tools, which `native:*` selects. */
export const NATIVE_TOOLS = ["read", "write", "edit", "bash", "grep", "find", "ls", "todo_write", "ask_user", "web_search", "web_fetch", "subagent",
  "host_browser", "generate_image", "edit_image", "speak", "transcribe", "generate_video"] as const;

export const DEFAULT_MAX_TOOL_CALLS = 200;
export const MIN_MAX_TOOL_CALLS = 10;
export const MAX_MAX_TOOL_CALLS = 1000;
export const MAX_SELECTORS = 256;
export const MAX_SELECTOR_CHARS = 1024;
/** The tool count most provider routes accept at once. */
export const PROVIDER_TOOL_LIMIT = 128;

export interface ToolSelection {
  /** On: only the Allow list (empty selects no tools). Off: every tool minus Exclude. Exclude always wins. */
  onlyAllowed: boolean;
  allow: string[];
  exclude: string[];
}

export interface ToolSettings {
  /** Groups turned off; every other group is on. */
  off?: ToolGroupId[];
  /** Absent: all current tools. */
  selection?: ToolSelection;
  maxToolCalls?: number;
  /** On: each connector gets the access in `apps` (default Read and write). */
  limitApps?: boolean;
  apps?: Record<string, AppAccess>;
  /** Per connector: only these of its tools (full tool names as the model sees them). */
  appTools?: Record<string, string[]>;
  /**
   * Sending on the person's behalf: absent asks every time (the default); true lets this bot's connector
   * writes that leave the computer (a message, an issue, a post) run without a card.
   */
  sendWithoutAsking?: true;
}

export const CORRUPT_SELECTION = "This bot's saved tool selection is damaged, so the bot can't start. Choose its tools again in its Tools tab to fix it.";

const GROUP_IDS = new Set<string>(TOOL_GROUPS.map((group) => group.id));
const CONNECTOR = /^[a-z0-9][a-z0-9-]{0,62}$/;
const TOOL_NAME = /^[A-Za-z0-9_.-]{1,128}$/;
const SELECTOR = /^(?:native:(?:\*|[A-Za-z0-9_.-]{1,128})|mcp:[a-z0-9][a-z0-9-]{0,62}:(?:\*|[A-Za-z0-9_.-]{1,128}))$/;

/** Why one Allow or Exclude line is not a selector, or null when it is. */
export function selectorProblem(line: string): string | null {
  if (line.length > MAX_SELECTOR_CHARS) return `is longer than ${MAX_SELECTOR_CHARS} characters`;
  if (SELECTOR.test(line)) return null;
  if (line.includes("*")) return "uses * inside a name; only a whole name may be *";
  return 'is not native:NAME or mcp:SERVER:NAME';
}

/** The selectors in a textarea, one per line (blank lines ignored), or the first problem. */
export function parseSelectors(text: string, label: string): { selectors: string[] } | { problem: string } {
  const lines = text.split("\n").map((line) => line.trim()).filter(Boolean);
  if (lines.length > MAX_SELECTORS) return { problem: `${label} has ${lines.length} lines; the most is ${MAX_SELECTORS}.` };
  for (const [index, line] of lines.entries()) {
    const problem = selectorProblem(line);
    if (problem) return { problem: `${label}, line ${index + 1}: “${line.slice(0, 60)}” ${problem}.` };
  }
  return { selectors: [...new Set(lines)] };
}

/** The name prefix of a connector's tools, as the model sees them. */
export function connectorPrefix(id: string): string {
  if (id === "github") return "github_";
  if (id === "slack") return "slack_";
  return `mcp__${id.replace(/[^A-Za-z0-9_]/g, "_")}__`;
}

/** The connector a tool belongs to, or null for exp-code's own and Crew's tools. */
export function connectorOf(name: string): string | null {
  if (name.startsWith("github_")) return "github";
  if (name.startsWith("slack_")) return "slack";
  const match = /^mcp__(.+?)__/.exec(name);
  return match ? match[1]!.replace(/_/g, "-") : null;
}

/** The runner's tool names and prefixes a selector stands for. */
export function selectorEntries(selector: string): string[] {
  if (selector === "native:*") return [...NATIVE_TOOLS];
  if (selector.startsWith("native:")) return [selector.slice("native:".length)];
  const [, server, tool] = selector.split(":") as [string, string, string];
  const prefix = connectorPrefix(server);
  if (tool === "*") return [`${prefix}*`];
  const name = tool.startsWith(prefix) ? tool : `${prefix}${tool}`;
  return [name.replace(/[^A-Za-z0-9_.-]/g, "_")];
}

function list(value: unknown, item: RegExp, max: number): string[] {
  if (!Array.isArray(value) || value.length > max || !value.every((entry) => typeof entry === "string" && item.test(entry))) throw new Error(CORRUPT_SELECTION);
  return value as string[];
}

/** A bot's saved settings, checked. Absent is every tool on; anything malformed throws `CORRUPT_SELECTION`. */
export function parseToolSettings(value: unknown): ToolSettings {
  if (value === undefined) return {};
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error(CORRUPT_SELECTION);
  const raw = value as Record<string, unknown>;
  const settings: ToolSettings = {};
  if (raw.off !== undefined) {
    const off = list(raw.off, /^[a-z]+$/, TOOL_GROUPS.length);
    if (!off.every((id) => GROUP_IDS.has(id))) throw new Error(CORRUPT_SELECTION);
    settings.off = off as ToolGroupId[];
  }
  if (raw.selection !== undefined) {
    const selection = raw.selection as Partial<ToolSelection> | null;
    if (!selection || typeof selection !== "object" || typeof selection.onlyAllowed !== "boolean") throw new Error(CORRUPT_SELECTION);
    const allow = list(selection.allow, SELECTOR, MAX_SELECTORS);
    const exclude = list(selection.exclude, SELECTOR, MAX_SELECTORS);
    settings.selection = { onlyAllowed: selection.onlyAllowed, allow, exclude };
  }
  if (raw.maxToolCalls !== undefined) {
    const max = raw.maxToolCalls;
    if (typeof max !== "number" || !Number.isInteger(max) || max < MIN_MAX_TOOL_CALLS || max > MAX_MAX_TOOL_CALLS) throw new Error(CORRUPT_SELECTION);
    settings.maxToolCalls = max;
  }
  if (raw.limitApps !== undefined) {
    if (typeof raw.limitApps !== "boolean") throw new Error(CORRUPT_SELECTION);
    settings.limitApps = raw.limitApps;
  }
  if (raw.sendWithoutAsking !== undefined) {
    if (raw.sendWithoutAsking !== true) throw new Error(CORRUPT_SELECTION);
    settings.sendWithoutAsking = true;
  }
  const record = <T>(value: unknown, check: (entry: unknown) => entry is T): Record<string, T> => {
    if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error(CORRUPT_SELECTION);
    const entries = Object.entries(value);
    if (entries.length > 200 || !entries.every(([key, entry]) => CONNECTOR.test(key) && check(entry))) throw new Error(CORRUPT_SELECTION);
    return Object.fromEntries(entries) as Record<string, T>;
  };
  if (raw.apps !== undefined) settings.apps = record(raw.apps, (entry): entry is AppAccess => entry === "off" || entry === "read" || entry === "write");
  if (raw.appTools !== undefined) {
    settings.appTools = record(raw.appTools, (entry): entry is string[] => Array.isArray(entry) && entry.length <= 500 && entry.every((name) => typeof name === "string" && TOOL_NAME.test(name)));
  }
  return settings;
}

/** The labels of the groups a bot has turned off, in display order. */
export function offGroups(settings: ToolSettings): ToolGroup[] {
  return TOOL_GROUPS.filter((group) => settings.off?.includes(group.id));
}

/** The run's tool policy from a bot's settings. */
export function toolPolicyFor(settings: ToolSettings): ToolPolicy {
  const deny = new Set<string>();
  for (const group of offGroups(settings)) for (const entry of group.tools) deny.add(entry);
  const policy: ToolPolicy = { maxToolCalls: settings.maxToolCalls ?? DEFAULT_MAX_TOOL_CALLS };
  if (settings.selection) {
    for (const selector of settings.selection.exclude) for (const entry of selectorEntries(selector)) deny.add(entry);
    if (settings.selection.onlyAllowed) policy.allow = [...new Set(settings.selection.allow.flatMap(selectorEntries))];
  }
  const scopes: ToolScope[] = [];
  if (settings.limitApps) {
    for (const [id, access] of Object.entries(settings.apps ?? {})) {
      if (access === "off") deny.add(`${connectorPrefix(id)}*`);
      else if (access === "read") scopes.push({ prefix: connectorPrefix(id), readOnly: true });
    }
  }
  for (const [id, names] of Object.entries(settings.appTools ?? {})) scopes.push({ prefix: connectorPrefix(id), allow: names });
  if (deny.size) policy.deny = [...deny];
  if (scopes.length) policy.scopes = scopes;
  return policy;
}

/** Whether settings say nothing beyond the defaults, so they need not be saved. */
export function isDefault(settings: ToolSettings): boolean {
  return !settings.off?.length && !settings.selection && settings.maxToolCalls === undefined && !settings.limitApps && !settings.apps && !settings.appTools && !settings.sendWithoutAsking;
}

/** What a bot's last turn offered its model: each tool and its definition size, in characters. */
export interface ToolBudget {
  at: number;
  tools: { name: string; chars: number; host?: boolean }[];
}

/** About how many tokens of definitions a set of tools costs on every message (4 characters a token). */
export function tokensOf(chars: number): number {
  return Math.round(chars / 4);
}
