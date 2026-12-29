/**
 * The one place a tool call becomes words a person reads: the step rows of a turn and approvals both
 * ask here. A tool id is never shown: a tool
 * this registry does not know reads "Using a tool" (or "Using <app>" when its app is known).
 *
 * Pure: it takes the word lookup (`words.ts`), so tests can call it directly.
 */

/** "now" for a step running ("Reading notes.md"), "past" for a finished one, "ask" to finish "Exp Desktop wants to ...". */
export type ToolTense = "now" | "past" | "ask";
type Translate = (key: string, vars?: Record<string, string | number>) => string;

/** Locale keys of each tense: steps use `chatui.step.<family>.now|past`, approvals `chatui.approval.verb.<family>`. */
function keyOf(family: string, tense: ToolTense): string {
  return tense === "ask" ? `chatui.approval.verb.${family}` : `chatui.step.${family}.${tense}`;
}

function text(args: Record<string, unknown>, ...keys: string[]): string | null {
  for (const key of keys) {
    const value = args[key];
    if (typeof value === "string" && value.trim()) return value.trim();
  }
  return null;
}

/** A path short enough for one line: as given when short, else its last two parts. */
export function shortPath(path: string): string {
  if (path.length <= 40) return path;
  const parts = path.split(/[\\/]/).filter(Boolean);
  return parts.length <= 2 ? path : `…/${parts.slice(-2).join("/")}`;
}

function clip(value: string, max = 48): string {
  const line = value.replace(/\s+/g, " ").trim();
  return line.length <= max ? line : `${line.slice(0, max - 1)}…`;
}

function host(url: string): string {
  try { return new URL(url).host || url; } catch { return url; }
}

/** The tool's own name: a connector slot suffix ("__2"), an MCP server prefix and a known app prefix removed. */
function bareName(tool: string): string {
  const parts = tool.split("__").filter((part) => part && !/^\d+$/.test(part));
  const last = parts.at(-1) ?? tool;
  return last.replace(/^(slack|github|linear|notion|gmail|google)_/, "");
}

const FAMILY_BY_TOOL: Readonly<Record<string, string>> = {
  host_browser: "browser", todo_write: "plan", subagent: "subagent", ask_user: "ask",
};
// A connector's tool, judged by its leading verb.
const SEND = /^(send|post|reply|message|notify|publish|share|forward|email|dm)(_|$)/;
const LOOKUP = /^(search|list|get|read|fetch|find|query|view|describe|lookup|show|check|count|download|export)(_|$)/;
const CHANGE = /^(create|add|update|edit|set|delete|remove|write|move|upload|merge|close|open|assign|comment|push|archive|rename|save|insert|mark|invite|schedule|cancel)(_|$)/;

/** The phrase family of a tool, or null for a tool the registry cannot name. */
function familyOf(tool: string): string | null {
  const known = FAMILY_BY_TOOL[tool];
  if (known) return known;
  switch (tool) {
    case "bash": case "read": case "write": case "edit": case "grep": case "find": case "ls": return tool;
    case "web_search": return "webSearch";
    case "web_fetch": return "webFetch";
    case "generate_image": return "generateImage";
    case "edit_image": return "editImage";
    case "generate_video": return "generateVideo";
    case "speak": case "transcribe": return tool;
  }
  const bare = bareName(tool);
  if (bare !== tool) { const again = FAMILY_BY_TOOL[bare]; if (again) return again; }
  if (SEND.test(bare)) return "send";
  if (LOOKUP.test(bare)) return "lookup";
  if (CHANGE.test(bare)) return "change";
  return null;
}

/** Whether the registry has words of its own for this tool (it is not "Using a tool"). */
export function knownTool(tool: string): boolean { return familyOf(tool) !== null; }

/**
 * A tool call in plain words. `app` is the connector the tool belongs to, when known: an unnamed tool
 * then reads "Using <app>"; `inApp` adds "in <app>" to a known one (an approval of a connector's action).
 */
export function toolPhrase(tr: Translate, tool: string, args: Record<string, unknown>, tense: ToolTense, options: { app?: string; inApp?: boolean } = {}): string {
  const family = familyOf(tool);
  const pair = (name: string, vars?: Record<string, string>) => tr(keyOf(name, tense), vars);
  const path = text(args, "path", "file_path");
  const file = path ? shortPath(path) : null;
  const query = text(args, "query", "pattern");
  let phrase: string;
  switch (family) {
    case null: return options.app ? tr(keyOf("app", tense), { app: options.app }) : tr(keyOf("tool", tense));
    case "read": case "write": case "edit": phrase = file && tense !== "ask" ? pair(`${family}File`, { file }) : pair(family); break;
    case "ls": phrase = file && tense !== "ask" ? pair("lsFile", { file }) : pair("ls"); break;
    case "grep": case "find": phrase = query && tense !== "ask" ? pair(`${family}Query`, { query: clip(query, 32) }) : pair(family); break;
    case "webSearch": phrase = query && tense !== "ask" ? pair("webSearchQuery", { query: clip(query, 40) }) : pair("webSearch"); break;
    case "webFetch": { const url = text(args, "url"); phrase = url && tense !== "ask" ? pair("webFetchHost", { host: host(url) }) : pair("webFetch"); break; }
    default: phrase = pair(family);
  }
  return options.inApp && options.app ? tr("chatui.approval.verb.remote", { action: phrase, provider: options.app }) : phrase;
}

/** The phrase with its first letter in capitals: a title or the start of a line. */
export function capitalized(phrase: string): string {
  return phrase ? `${phrase.charAt(0).toLocaleUpperCase()}${phrase.slice(1)}` : phrase;
}

/** What Exp Desktop asks to do in an approval, in words that finish "{name} wants to ...": a connector's action names its app. */
export function approvalPhrase(tr: Translate, review: { provider: string; providerName?: string; tool: string; arguments: Record<string, unknown> }): string {
  const connector = review.provider !== "local";
  return toolPhrase(tr, review.tool, review.arguments, "ask", connector ? { app: review.providerName ?? review.provider, inApp: true } : {});
}
