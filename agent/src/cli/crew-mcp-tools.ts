/**
 * The tools of `exp-code crew mcp`, with their schemas, annotations and handlers.
 *
 * Bounded and local: transcript pages are at most 200 turns, searches at most 100 hits, a wait at
 * most 120 seconds (lowered by EXP_CODE_CREW_MCP_TIMEOUT_MS), and every schema refuses fields it
 * does not name. Nothing here approves tool requests, grants permissions, deletes, imports, or
 * touches keys or credentials. Changing tools need a `control` key; the app refuses them for a
 * `read` key. Conversations per bot (create, switch, rename a thread) wait on multi-conversation
 * support in Crew; editing a sent message waits on rewind support.
 */

import type { Tool } from "@earendil-works/pi-mcp";
import {
  type CrewHealth,
  type CrewList,
  type CrewMessages,
  type CrewModels,
  type CrewWaitOutcome,
  describeRunEnding,
  describeWaitingInput
} from "./crew-client.js";

export const MAX_MESSAGE_CHARS = 32_000;
const MAX_TURNS = 200;
const MAX_HITS = 100;
const DEFAULT_WAIT_SECONDS = 30;
export const MAX_WAIT_SECONDS = 120;
const MAX_RESULT_CHARS = 100_000;
/** Lowers the longest wait a tool call may ask for, in milliseconds. */
export const CREW_MCP_TIMEOUT_ENV = "EXP_CODE_CREW_MCP_TIMEOUT_MS";

export interface ToolResult {
  content: { type: "text"; text: string }[];
  isError?: boolean;
}
export class ArgumentError extends Error {}
type Args = Record<string, unknown>;
export type Call = (method: string, params?: Args, waitMs?: number) => Promise<unknown>;
type Handler = (args: Args, call: Call, env: NodeJS.ProcessEnv) => Promise<ToolResult>;

/** MCP hints: reads, additive creations, changes, agent actions (sending work to a bot) and stops. */
const READ_ONLY = { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: false };
const ADDITIVE = { readOnlyHint: false, destructiveHint: false, idempotentHint: false, openWorldHint: false };
const MUTATING = { readOnlyHint: false, destructiveHint: false, idempotentHint: true, openWorldHint: false };
const AGENT_ACTION = { readOnlyHint: false, destructiveHint: false, idempotentHint: false, openWorldHint: true };
const DESTRUCTIVE = { readOnlyHint: false, destructiveHint: true, idempotentHint: true, openWorldHint: false };

const id = (what: string) => ({ type: "string", minLength: 1, maxLength: 200, description: `The ${what}'s id or name (from list_${what}s).` });
const text = { type: "string", minLength: 1, maxLength: MAX_MESSAGE_CHARS, description: "The message." };
const sendId = { type: "string", minLength: 8, maxLength: 80, pattern: "^[A-Za-z0-9._:-]+$", description: "Send at most once: a retry with the same id returns the first run." };
const limit = (max: number, fallback: number) => ({ type: "integer", minimum: 1, maximum: max, description: `How many (default ${fallback}, at most ${max}).` });
const targetType = { type: "string", enum: ["bot", "channel"] };
const responder = { type: "string", enum: ["lead", "mentioned", "auto"], description: "Who answers in the channel: the lead, the bots mentioned, or whoever fits." };
const schema = (properties: Record<string, unknown>, required: string[] = []) => ({ type: "object" as const, properties, ...(required.length > 0 ? { required } : {}), additionalProperties: false });

/** The tools, as `tools/list` returns them. */
export const CREW_MCP_TOOLS: Tool[] = [
  { name: "get_system_health", description: "Whether the Crew app answers and is signed in, its version, and how many bots, channels and running conversations it has.", inputSchema: schema({}), annotations: { title: "Crew health", ...READ_ONLY } },
  { name: "list_bots", description: "The bots: id, name, role, model, whether each is working or paused. No transcripts.", inputSchema: schema({}), annotations: { title: "List bots", ...READ_ONLY } },
  { name: "list_channels", description: "The channels: id, name, lead, members, and whether each is working or paused.", inputSchema: schema({}), annotations: { title: "List channels", ...READ_ONLY } },
  { name: "list_available_models", description: "The models bots can use, by id, with the model each alias serves now.", inputSchema: schema({}), annotations: { title: "List models", ...READ_ONLY } },
  { name: "get_bot_messages", description: "The latest turns of a bot's conversation: prompt, reply, tools used, how it ended. Images are never included.", inputSchema: schema({ bot_id: id("bot"), limit: limit(MAX_TURNS, 30) }, ["bot_id"]), annotations: { title: "Read a bot's messages", ...READ_ONLY } },
  { name: "get_channel_messages", description: "The latest turns of a channel's conversation, with which bot answered each.", inputSchema: schema({ channel_id: id("channel"), limit: limit(MAX_TURNS, 30) }, ["channel_id"]), annotations: { title: "Read a channel's messages", ...READ_ONLY } },
  {
    name: "send_bot_message",
    description: "Send a message to a bot, as the user would in the app. Returns the run id at once; call wait_for_conversation for the reply. The bot works with its own tools and the user's approvals.",
    inputSchema: schema({ bot_id: id("bot"), text, send_id: sendId,
      task: { type: "string", minLength: 1, maxLength: 100, description: "Which of the bot's conversations: \"new\" starts one, \"current\" is the one used last, or a conversation id from list_bot_conversations. Default: its main one." },
      title: { type: "string", minLength: 1, maxLength: 80, description: "Names the conversation the message goes to." } }, ["bot_id", "text"]),
    annotations: { title: "Message a bot", ...AGENT_ACTION }
  },
  {
    name: "send_channel_message",
    description: "Send a message to a channel; its responder rule picks which bot answers. Returns the run id at once; call wait_for_conversation for the reply.",
    inputSchema: schema({ channel_id: id("channel"), text, send_id: sendId }, ["channel_id", "text"]),
    annotations: { title: "Message a channel", ...AGENT_ACTION }
  },
  { name: "list_bot_conversations", description: "A bot's conversations: its main one first, then its other threads, each with id, title, turns and whether it works now.", inputSchema: schema({ bot_id: id("bot") }, ["bot_id"]), annotations: { title: "List a bot's conversations", ...READ_ONLY } },
  {
    name: "wait_for_conversation",
    description: "Wait for a bot's or channel's run to end (the latest, or run_id, or the first since since_ms) and return its status (complete, needs_input, error, timeout...), the reply and its teammates' parts. Returns at once when idle.",
    inputSchema: schema({ target_type: targetType, target_id: { type: "string", minLength: 1, maxLength: 200 }, run_id: { type: "string", maxLength: 100 }, since_ms: { type: "integer", minimum: 0 },
      timeout_seconds: { type: "integer", minimum: 1, maximum: MAX_WAIT_SECONDS, description: `Default ${DEFAULT_WAIT_SECONDS}, at most ${MAX_WAIT_SECONDS}.` } }, ["target_type", "target_id"]),
    annotations: { title: "Wait for a conversation", ...READ_ONLY }
  },
  { name: "interrupt_conversation", description: "Stop a bot's or channel's current turn (its teammates stop with it). Pauses nothing.", inputSchema: schema({ target_type: targetType, target_id: { type: "string", minLength: 1, maxLength: 200 } }, ["target_type", "target_id"]), annotations: { title: "Stop a turn", ...DESTRUCTIVE } },
  { name: "search_messages", description: "Find messages containing text in bots' and channels' conversations, newest first.", inputSchema: schema({ query: { type: "string", minLength: 2, maxLength: 200 }, target_id: { type: "string", maxLength: 200, description: "Only this bot or channel." }, limit: limit(MAX_HITS, 40) }, ["query"]), annotations: { title: "Search messages", ...READ_ONLY } },
  {
    name: "create_bot",
    description: "Create a bot. Without a model it gets the first model in the catalog.",
    inputSchema: schema({ name: { type: "string", minLength: 1, maxLength: 40 }, role: { type: "string", maxLength: 80 }, personality: { type: "string", maxLength: 4000 }, model: { type: "string", maxLength: 512 },
      color: { type: "string", enum: ["green", "blue", "violet", "amber", "rose", "slate"] } }, ["name"]),
    annotations: { title: "Create a bot", ...ADDITIVE }
  },
  { name: "update_bot_profile", description: "Change a bot's name, role or personality. Never its permissions, tools or approvals.", inputSchema: schema({ bot_id: id("bot"), name: { type: "string", minLength: 1, maxLength: 40 }, role: { type: "string", maxLength: 80 }, personality: { type: "string", maxLength: 4000 } }, ["bot_id"]), annotations: { title: "Edit a bot", ...MUTATING } },
  { name: "set_bot_model", description: "Change a bot's model (a model id from list_available_models) and, with effort, how hard it thinks (\"default\" leaves it to the model). Refused while the bot works.", inputSchema: schema({ bot_id: id("bot"), model: { type: "string", minLength: 1, maxLength: 512 }, effort: { type: "string", minLength: 1, maxLength: 20 } }, ["bot_id", "model"]), annotations: { title: "Change a bot's model", ...MUTATING } },
  {
    name: "create_channel",
    description: "Create a channel from bots (at least one besides the lead, at most seven). The lead is the first member unless lead_id names one.",
    inputSchema: schema({ name: { type: "string", minLength: 1, maxLength: 60 }, member_ids: { type: "array", items: { type: "string", maxLength: 200 }, minItems: 1, maxItems: 8, uniqueItems: true }, lead_id: { type: "string", maxLength: 200 }, responder,
      instructions: { type: "string", maxLength: 4000 } }, ["name", "member_ids"]),
    annotations: { title: "Create a channel", ...ADDITIVE }
  },
  {
    name: "update_channel",
    description: "Change a channel's name, members, lead, responder or shared instructions.",
    inputSchema: schema({ channel_id: id("channel"), name: { type: "string", minLength: 1, maxLength: 60 }, member_ids: { type: "array", items: { type: "string", maxLength: 200 }, minItems: 1, maxItems: 8, uniqueItems: true },
      lead_id: { type: "string", maxLength: 200 }, responder, instructions: { type: "string", maxLength: 4000 } }, ["channel_id"]),
    annotations: { title: "Edit a channel", ...MUTATING }
  },
  {
    name: "export_crew_file",
    description: "A Crew file (Markdown with YAML frontmatter) for a bot, a channel, or the whole team when no target is given. Credentials are removed.",
    inputSchema: schema({ target_type: { type: "string", enum: ["bot", "channel", "team"] }, target_id: { type: "string", maxLength: 200 } }),
    annotations: { title: "Export a Crew file", ...READ_ONLY }
  }
];

export function result(value: string, isError = false): ToolResult {
  const capped = value.length > MAX_RESULT_CHARS ? `${value.slice(0, MAX_RESULT_CHARS)}\n\n(cut at ${MAX_RESULT_CHARS.toLocaleString("en-US")} characters)` : value;
  return { content: [{ type: "text", text: capped }], ...(isError ? { isError: true } : {}) };
}
const json = (value: unknown): ToolResult => result(JSON.stringify(value, null, 2));

/** Checks arguments against the tool's own schema before anything reaches the app. */
export function checkArgs(tool: Tool, args: Args): void {
  const properties = (tool.inputSchema.properties ?? {}) as Record<string, Record<string, unknown>>;
  for (const name of Object.keys(args)) if (!Object.hasOwn(properties, name)) throw new ArgumentError(`${tool.name} has no argument ${name}.`);
  for (const name of (tool.inputSchema.required as string[] | undefined) ?? []) if (args[name] === undefined) throw new ArgumentError(`${name} is required.`);
  for (const [name, value] of Object.entries(args)) {
    const spec = properties[name]!;
    switch (spec.type) {
      case "string": {
        if (typeof value !== "string" || (typeof spec.minLength === "number" && value.trim().length < spec.minLength)) throw new ArgumentError(`${name} must be a non-empty string.`);
        if (typeof spec.maxLength === "number" && value.length > spec.maxLength) throw new ArgumentError(`${name} is at most ${spec.maxLength.toLocaleString("en-US")} characters.`);
        if (Array.isArray(spec.enum) && !spec.enum.includes(value)) throw new ArgumentError(`${name} is one of ${spec.enum.join(", ")}.`);
        if (typeof spec.pattern === "string" && !new RegExp(spec.pattern).test(value)) throw new ArgumentError(`${name} has characters it does not allow.`);
        break;
      }
      case "integer":
        if (typeof value !== "number" || !Number.isInteger(value) || value < (spec.minimum as number) || (spec.maximum !== undefined && value > (spec.maximum as number))) {
          throw new ArgumentError(`${name} must be a whole number${spec.maximum !== undefined ? ` from ${String(spec.minimum)} to ${String(spec.maximum)}` : ""}.`);
        }
        break;
      case "array":
        if (!Array.isArray(value) || value.length < (spec.minItems as number) || value.length > (spec.maxItems as number) || !value.every((item) => typeof item === "string" && item.trim() !== "")) {
          throw new ArgumentError(`${name} is a list of ${String(spec.minItems)} to ${String(spec.maxItems)} names or ids.`);
        }
        if (new Set(value).size !== value.length) throw new ArgumentError(`${name} names someone twice.`);
        break;
    }
  }
}

/** The longest wait a call may ask for: 120 seconds, lowered by EXP_CODE_CREW_MCP_TIMEOUT_MS. */
export function maxWaitMs(env: NodeJS.ProcessEnv): number {
  const ceiling = MAX_WAIT_SECONDS * 1000;
  const raw = env[CREW_MCP_TIMEOUT_ENV];
  if (raw === undefined || !/^\d+$/.test(raw.trim())) return ceiling;
  const value = Number(raw.trim());
  return value > 0 ? Math.min(value, ceiling) : ceiling;
}

/** A wait outcome as a tool result: the status and run id first, then the reply. */
function outcomeResult(outcome: CrewWaitOutcome, timeoutMs: number): ToolResult {
  const name = outcome.target.name;
  const reply = outcome.turn?.reply ?? "";
  const parts = (outcome.parts ?? []).length > 0 ? `\nTeammates: ${outcome.parts!.map((part) => `${part.agent} ${part.status}`).join(", ")}.` : "";
  const body = `${parts}${reply !== "" ? `\n\n${reply}` : ""}`;
  switch (outcome.status) {
    case "complete":
      return result(`Status: complete (run ${outcome.runId}). ${name} replied.${body}`);
    case "needs_input":
      return result(`Status: needs_input (run ${outcome.runId}). ${describeWaitingInput(outcome)} After that, call wait_for_conversation with run_id "${outcome.runId}".${body}`);
    case "timeout":
      return result(`Status: timeout (run ${outcome.runId}). ${name} is still working after ${Math.round(timeoutMs / 1000)} seconds. Call wait_for_conversation with run_id "${outcome.runId}" to keep waiting.${body}`);
    default:
      return result(`Status: ${outcome.status} (run ${outcome.runId}). ${describeRunEnding(outcome) ?? ""}${body}`, true);
  }
}

const messages = (kind: "bot" | "channel") => async (args: Args, call: Call): Promise<ToolResult> => {
  const page = (await call("messages", { target: args[`${kind}_id`], kind, limit: args.limit ?? 30 })) as CrewMessages;
  return json({
    target: page.target,
    messages: page.messages.map((turn) => ({
      runId: turn.runId, at: turn.at === null ? null : new Date(turn.at).toISOString(), from: turn.from, prompt: turn.prompt, reply: turn.reply, status: turn.status,
      ...(turn.tools.length > 0 ? { tools: [...new Set(turn.tools)] } : {}), ...(turn.question !== undefined ? { question: turn.question } : {}), ...(turn.error !== undefined ? { error: turn.error } : {})
    }))
  });
};

const send = (kind: "bot" | "channel") => async (args: Args, call: Call): Promise<ToolResult> => {
  const started = (await call("send", { target: args[`${kind}_id`], kind, text: args.text, ...(args.send_id !== undefined ? { sendId: args.send_id } : {}),
    ...(args.task !== undefined ? { task: args.task } : {}), ...(args.title !== undefined ? { title: args.title } : {}) })) as { target: { name: string }; runId: string; status: string };
  const already = started.status === "duplicate" ? "This send id was already used; this is the first send's run. " : "";
  return result(`${already}Sent to ${started.target.name} (run ${started.runId}). Call wait_for_conversation with target_type "${kind}", run_id "${started.runId}" for the reply.`);
};

const channelParams = (args: Args): Args => ({
  ...(args.name !== undefined ? { name: args.name } : {}),
  ...(args.member_ids !== undefined ? { members: args.member_ids } : {}),
  ...(args.lead_id !== undefined ? { lead: args.lead_id } : {}),
  ...(args.responder !== undefined ? { responder: args.responder } : {}),
  ...(args.instructions !== undefined ? { instructions: args.instructions } : {})
});

export const HANDLERS: Record<string, Handler> = {
  async get_system_health(_args, call) {
    const health = (await call("health")) as CrewHealth;
    return json({ app: "running", ...health, ...(health.signedIn ? {} : { note: "The Crew app is signed out. The user signs in in the app." }) });
  },
  list_bots: async (_args, call) => json(((await call("list")) as CrewList).bots),
  list_channels: async (_args, call) => json(((await call("list")) as CrewList).channels),
  list_available_models: async (_args, call) => json((await call("models")) as CrewModels),
  get_bot_messages: messages("bot"),
  get_channel_messages: messages("channel"),
  send_bot_message: send("bot"),
  send_channel_message: send("channel"),
  async wait_for_conversation(args, call, env) {
    if (args.run_id !== undefined && args.since_ms !== undefined) throw new ArgumentError("Give run_id or since_ms, not both.");
    const timeoutMs = Math.min(((args.timeout_seconds as number | undefined) ?? DEFAULT_WAIT_SECONDS) * 1000, maxWaitMs(env));
    const params = { target: args.target_id, kind: args.target_type, timeoutMs, onInput: "exit", ...(args.run_id !== undefined ? { runId: args.run_id } : {}), ...(args.since_ms !== undefined ? { since: args.since_ms } : {}) };
    return outcomeResult((await call("wait", params, timeoutMs)) as CrewWaitOutcome, timeoutMs);
  },
  async interrupt_conversation(args, call) {
    const stopped = (await call("interrupt", { target: args.target_id, kind: args.target_type, tree: true })) as { target: { name: string }; stopped: boolean; teammates: string[] };
    return result(stopped.stopped ? `Stopped ${stopped.target.name}${stopped.teammates.length > 0 ? ` and its teammates ${stopped.teammates.join(", ")}` : ""}.` : `${stopped.target.name} was not working.`);
  },
  search_messages: async (args, call) => json(await call("search", { query: args.query, limit: args.limit ?? 40, ...(args.target_id !== undefined ? { target: args.target_id } : {}) })),
  create_bot: async (args, call) => json(await call("bots.create", args)),
  async update_bot_profile(args, call) {
    const { bot_id: target, ...changes } = args;
    if (Object.keys(changes).length === 0) throw new ArgumentError("Name something to change: name, role or personality.");
    return json(await call("bots.update", { target, ...changes }));
  },
  set_bot_model: async (args, call) => json(await call("bots.setModel", { target: args.bot_id, model: args.model, ...(args.effort !== undefined ? { effort: args.effort } : {}) })),
  list_bot_conversations: async (args, call) => json(await call("threads", { target: args.bot_id, kind: "bot" })),
  create_channel: async (args, call) => json(await call("channels.create", channelParams(args))),
  async update_channel(args, call) {
    const changes = channelParams(args);
    if (Object.keys(changes).length === 0) throw new ArgumentError("Name something to change.");
    return json(await call("channels.update", { target: args.channel_id, ...changes }));
  },
  async export_crew_file(args, call) {
    const kind = args.target_type as string | undefined;
    const name = args.target_id as string | undefined;
    if (kind === "team" && name !== undefined) throw new ArgumentError("A team export takes no target_id.");
    if (name === undefined && kind !== undefined && kind !== "team") throw new ArgumentError("Name the bot or channel to export (target_id).");
    const params = name === undefined ? { kind: "team" } : { target: name, ...(kind !== undefined ? { kind } : {}) };
    const exported = (await call("export", params)) as { markdown: string; fileName: string; removedSecrets: number };
    const note = exported.removedSecrets > 0 ? `\n\n(${exported.removedSecrets} credentials were removed.)` : "";
    return result(`${exported.fileName}\n\n${exported.markdown}${note}`);
  }
};
