/**
 * The one place a tool call becomes words a person reads: the step rows and live line of a turn, the
 * sidebar status, approvals, notifications and the inbox all ask here. A tool id is never shown: a tool
 * this registry does not know reads "Using a tool" (or "Using <app>" when its app is known).
 *
 * Pure: it takes the translator, so the main process (notifications) and the window share it.
 */

/** "now" for a step running ("Reading notes.md"), "past" for a finished one, "ask" to finish "Nova wants to ...". */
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
  sandbox_exec: "bash", sandbox_exec_status: "bash", host_browser: "browser", todo_write: "plan", subagent: "subagent", swarm: "subagent", ask_user: "ask",
  computer_screenshot: "screen", computer_view_frame: "screen", computer_displays: "screen", request_computer: "computer",
  computer_click: "click", computer_move: "click", computer_drag: "click", computer_scroll: "click", computer_type: "type", computer_key: "type",
  board_list: "lookup", memory_recall: "recall", data_show: "show", show_widget: "show", show_draft: "show", show_notice: "show", crew_show_page: "show",
  attach_file: "files", talk_to_bot: "team", coordinate_bots: "team", post_to_room: "team", post_to_thread: "team", message_person: "team", hand_off: "team",
  send_voice_note: "team", hello_wave: "team", manage_room: "team", room_plan: "team", start_thread: "team", close_thread: "team", retry_thread: "team",
  rename_thread: "team", set_main_thread: "team", request_credential: "request", request_secret: "request", request_hand_off: "request",
  request_connector: "request", suggest_connector: "request", request_sign_in: "request", request_login: "request", browser_request_sign_in: "request",
  skills_list: "skills", skill_manage: "skills", skill_propose: "skills", session_search: "history", session_read: "history", what_changed: "history",
  list_threads: "history", trigger: "automation", propose_bot_deletion: "deleteBot", app_settings: "appSettings", react: "team", report_bug: "bugReport", chat_folders: "team", propose_team_memory: "memory", propose_department_memory: "memory",
};
const FAMILY_BY_PREFIX: readonly [string, string][] = [
  ["computer_", "computer"], ["browser_", "browser"], ["board_", "board"], ["memory_", "memory"], ["data_", "data"], ["team_files_", "files"],
  ["meeting_", "notes"], ["usage_", "lookup"], ["list_", "lookup"],
];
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
  const prefixed = FAMILY_BY_PREFIX.find(([prefix]) => tool.startsWith(prefix));
  if (prefixed) return prefixed[1];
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

/** What a bot asks to do in an approval, in words that finish "{name} wants to ...": a connector's action names its app. */
export function approvalPhrase(tr: Translate, review: { provider: string; providerName?: string; tool: string; arguments: Record<string, unknown> }): string {
  const connector = review.provider !== "local" && !review.provider.startsWith("crew-");
  return toolPhrase(tr, review.tool, review.arguments, "ask", connector ? { app: review.providerName ?? review.provider, inApp: true } : {});
}
