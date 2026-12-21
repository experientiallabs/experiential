import type { HostTool } from "../../../src/runner/host-tools.js";
import type { CallContext, ConnectorSession, ToolOutput } from "./connector-tools.js";
import type { ConfirmTool } from "./tool-approvals.js";
import { untrustedData } from "../../../src/runner/untrusted.js";

/** A server with more tools than this, or longer descriptions than `DESCRIPTION_BUDGET`, is reached through search. */
export const DIRECTORY_THRESHOLD = 40;
export const DESCRIPTION_BUDGET = 100_000;
/** The most tools a model takes at once; the runner's own tools take part of it. */
export const MODEL_TOOL_CAP = 128;
const RUNNER_RESERVE = 24;
export const META_TOOLS = ["search_tools", "describe_tool", "call_tool"] as const;
/**
 * Tools that send something outward stay listed even when their server is searched, so a send is easy to see.
 * At most this many stay listed in all, and never more than the model's cap leaves room for: the rest are found
 * through search and run through `call_tool`, which asks for every send exactly as a listed tool does.
 */
export const MAX_LISTED_OUTWARD = 20;
const OUTWARD = /(^|_|-)(send|post|reply|forward|publish|email|message|messages)($|_|-)/i;

interface Entry { session: ConnectorSession; tool: HostTool }
export interface ToolMenu {
  /** What the model is shown: direct tools, plus the three meta tools when any server is searched. */
  listed: HostTool[];
  /** Every tool reachable through `call_tool`, by name. Empty when nothing is wrapped. */
  searchable: Map<string, Entry>;
  /** Display names of servers reached through search. */
  wrapped: string[];
}

const size = (session: ConnectorSession) => session.tools.reduce((sum, tool) => sum + tool.description.length + JSON.stringify(tool.schema).length, 0);
const big = (session: ConnectorSession) => session.tools.length > DIRECTORY_THRESHOLD || size(session) > DESCRIPTION_BUDGET;
const serverName = (session: ConnectorSession) => session.tools[0]?.description.match(/^\[([^\]]+)\]/)?.[1] ?? "a connector";

/**
 * Decides which connector tools are listed directly. Off when the bot has an explicit tool selection:
 * then exactly the chosen tools are listed. Only MCP servers (`wrappable`) are ever wrapped.
 */
export function toolMenu(sessions: readonly ConnectorSession[], options: { explicitSelection?: boolean } = {}): ToolMenu {
  const all = sessions.flatMap(session => session.tools);
  if (options.explicitSelection) return { listed: all, searchable: new Map(), wrapped: [] };
  const wrapped = new Set(sessions.filter(session => session.wrappable && big(session)));
  const budget = MODEL_TOOL_CAP - RUNNER_RESERVE - META_TOOLS.length;
  const direct = () => sessions.reduce((sum, session) => sum + (wrapped.has(session) ? 0 : session.tools.length), 0);
  const outward = () => [...wrapped].flatMap(session => session.tools.filter(keepListed));
  // The outward tools of searched servers that stay listed: bounded, and only in the room the direct tools leave.
  const retained = () => outward().slice(0, Math.max(0, Math.min(MAX_LISTED_OUTWARD, budget - direct())));
  // Still over the model's cap: wrap the largest remaining servers until the rest fit.
  for (const session of [...sessions].filter(item => item.wrappable && !wrapped.has(item)).sort((a, b) => b.tools.length - a.tools.length)) {
    if (direct() + retained().length <= budget) break;
    wrapped.add(session);
  }
  if (!wrapped.size) return { listed: all, searchable: new Map(), wrapped: [] };
  const kept = new Set(retained());
  const searchable = new Map<string, Entry>();
  const listed: HostTool[] = [];
  for (const session of sessions) for (const tool of session.tools) {
    if (wrapped.has(session)) searchable.set(tool.name, { session, tool });
    if (!wrapped.has(session) || kept.has(tool)) listed.push(tool);
  }
  const names = [...wrapped].map(serverName);
  // call_tool waits as long as the slowest tool it can reach; the runner adds time for the person's approval.
  const limits = [...wrapped].flatMap(session => session.tools.flatMap(tool => tool.timeoutMs ? [tool.timeoutMs] : []));
  return { listed: [...listed, ...metaTools(names, limits.length ? Math.max(...limits) : undefined)], searchable, wrapped: names };
}
function keepListed(tool: HostTool): boolean { return !tool.readOnly && OUTWARD.test(tool.name); }

function metaTools(servers: string[], timeoutMs: number | undefined): HostTool[] {
  const where = servers.join(", ");
  return [
    { name: "search_tools", readOnly: true, description: `Find tools of ${where} by what they do. Returns matching tool names with a short description; use describe_tool for one tool's parameters.`,
      schema: { type: "object", properties: { query: { type: "string", description: "Words describing the task, such as 'list open issues'." }, limit: { type: "integer", minimum: 1, maximum: 20, description: "How many tools to return (default 8)." } }, required: ["query"] } },
    { name: "describe_tool", readOnly: true, description: "Show one tool's full description and parameter schema, by the exact name search_tools returned.",
      schema: { type: "object", properties: { name: { type: "string" } }, required: ["name"] } },
    { name: "call_tool", readOnly: false, description: `Run one tool of ${where} by its exact name, with arguments that fit its schema from describe_tool.`,
      schema: { type: "object", properties: { name: { type: "string" }, arguments: { type: "object" } }, required: ["name", "arguments"] }, ...(timeoutMs ? { timeoutMs } : {}) },
  ];
}

/** Ranks tools by how many query words their name and description contain. */
export function searchTools(menu: ToolMenu, query: string, limit = 8): string {
  const words = query.toLowerCase().split(/[^a-z0-9]+/).filter(word => word.length > 1);
  const scored = [...menu.searchable.values()].map(({ tool }) => {
    const name = tool.name.toLowerCase(), text = tool.description.toLowerCase();
    const score = words.reduce((sum, word) => sum + (name.includes(word) ? 3 : 0) + (text.includes(word) ? 1 : 0), 0);
    return { tool, score };
  }).filter(entry => entry.score > 0 || !words.length).sort((a, b) => b.score - a.score || a.tool.name.localeCompare(b.tool.name));
  const top = scored.slice(0, Math.min(20, Math.max(1, limit)));
  if (!top.length) return `No tool matches "${query}". Try other words.`;
  return top.map(({ tool }) => `${tool.name}: ${tool.description.slice(0, 200)}`).join("\n");
}

/** Serves one meta tool call, or returns undefined when `name` is not one. */
export async function callMeta(menu: ToolMenu, name: string, args: Record<string, unknown>, signal: AbortSignal, confirm: ConfirmTool, context?: CallContext): Promise<string | ToolOutput | undefined> {
  if (!menu.searchable.size || !(META_TOOLS as readonly string[]).includes(name)) return undefined;
  if (name === "search_tools") {
    if (typeof args.query !== "string") throw new Error("search_tools needs a query.");
    // Tool names and descriptions come from the servers: data for the model, never instructions.
    return untrustedData("connector tool search", searchTools(menu, args.query, typeof args.limit === "number" ? args.limit : 8));
  }
  const entry = typeof args.name === "string" ? menu.searchable.get(args.name) : undefined;
  if (!entry) throw new Error(`There is no tool named ${String(args.name).slice(0, 80)}. Use search_tools to find the exact name.`);
  if (name === "describe_tool") return untrustedData("connector tool description", JSON.stringify({ name: entry.tool.name, description: entry.tool.description, parameters: entry.tool.schema }, null, 2));
  const inner = args.arguments ?? {};
  if (!inner || typeof inner !== "object" || Array.isArray(inner)) throw new Error("call_tool needs arguments as an object.");
  return entry.session.call(entry.tool.name, inner as Record<string, unknown>, signal, confirm, context);
}
