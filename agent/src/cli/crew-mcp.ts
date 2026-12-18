/**
 * `exp-code crew mcp`: an MCP server on stdio that lets another agent talk to the user's Crew.
 *
 * A small, bounded control plane over the app's local control socket (crew-client.ts): read the
 * roster, models and recent messages, send a message and wait for the reply, stop a run, and export
 * a Crew file. Nothing creates, deletes or applies. Each tool call opens its own connection, so the
 * server stays up while the app is closed and reopened; a call made then reports that the app is
 * not running. JSON-RPC 2.0, one message per line.
 */

import type { Readable } from "node:stream";
import { JSON_RPC_ERROR_CODES, type JsonRpcId, type Tool } from "@earendil-works/pi-mcp";
import { EXP_CODE_VERSION } from "../version.js";
import {
  CrewControlClient,
  CrewControlError,
  type CrewHealth,
  type CrewList,
  type CrewMessages,
  type CrewModels,
  type CrewWaitOutcome,
  describeRunEnding,
  describeWaitingInput,
  NOT_RUNNING_MESSAGE
} from "./crew-client.js";

/** The protocol versions this server speaks, newest first. */
export const CREW_MCP_PROTOCOL_VERSIONS = ["2025-06-18", "2025-03-26"] as const;
export const CREW_MCP_SERVER_NAME = "exp-code-crew";
/** Lowers the longest wait a tool call may ask for, in milliseconds. */
export const CREW_MCP_TIMEOUT_ENV = "EXP_CODE_CREW_MCP_TIMEOUT_MS";

const MAX_CONCURRENT_CALLS = 4;
const MAX_INPUT_LINE = 1024 * 1024;
const MAX_MESSAGE_CHARS = 32_000;
const MAX_MESSAGES = 50;
const DEFAULT_WAIT_SECONDS = 300;
const MAX_WAIT_SECONDS = 600;
const MAX_RESULT_CHARS = 100_000;
/** How long past the app's own timeout a call waits for its answer. */
const CLIENT_GRACE_MS = 30_000;

/** Where the server reads and writes. */
export interface CrewMcpOptions {
  dataDir: string;
  env: NodeJS.ProcessEnv;
  input: Readable;
  output: { write(text: string): unknown };
  /** Stops the server. */
  signal?: AbortSignal;
}

interface ToolResult {
  content: { type: "text"; text: string }[];
  isError?: boolean;
}

const readOnly = { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: false };
const targetProps = {
  target: { type: "string", description: "A bot or channel name, id or slug." },
  kind: { type: "string", enum: ["bot", "channel"], description: "Say which, when a name is both a bot and a channel." }
};
const timeoutProp = { type: "integer", minimum: 1, maximum: MAX_WAIT_SECONDS, description: `Seconds to wait for the reply (default ${DEFAULT_WAIT_SECONDS}, at most ${MAX_WAIT_SECONDS}).` };

/** The tools, as `tools/list` returns them. */
export const CREW_MCP_TOOLS: Tool[] = [
  {
    name: "get_system_health",
    description: "Whether the Crew app is running and signed in, its version, and how many bots, channels and running conversations it has.",
    inputSchema: { type: "object", properties: {}, additionalProperties: false },
    annotations: { title: "Crew health", ...readOnly }
  },
  {
    name: "list_bots",
    description: "The bots on the user's Crew: name, id, role, model, and whether each is working.",
    inputSchema: { type: "object", properties: {}, additionalProperties: false },
    annotations: { title: "List bots", ...readOnly }
  },
  {
    name: "list_channels",
    description: "The channels on the user's Crew: name, id, lead, members, and whether each is working.",
    inputSchema: { type: "object", properties: {}, additionalProperties: false },
    annotations: { title: "List channels", ...readOnly }
  },
  {
    name: "list_models",
    description: "The models Crew bots can use.",
    inputSchema: { type: "object", properties: {}, additionalProperties: false },
    annotations: { title: "List models", ...readOnly }
  },
  {
    name: "get_messages",
    description: "The latest turns of a bot's or channel's conversation: each prompt, reply, tools used and how it ended.",
    inputSchema: {
      type: "object",
      properties: { ...targetProps, limit: { type: "integer", minimum: 1, maximum: MAX_MESSAGES, description: `How many turns (default 10, at most ${MAX_MESSAGES}).` } },
      required: ["target"],
      additionalProperties: false
    },
    annotations: { title: "Read messages", ...readOnly }
  },
  {
    name: "send_message",
    description:
      "Send a message to a bot or channel, as the user would in the app, and by default wait for the reply. The bot works with its own tools and the user's approvals. " +
      "When a tool approval or a question waits for the user, the result says so; the user answers it in the app, then call wait_for_reply.",
    inputSchema: {
      type: "object",
      properties: {
        ...targetProps,
        text: { type: "string", minLength: 1, maxLength: MAX_MESSAGE_CHARS, description: "The message." },
        wait: { type: "boolean", description: "Wait for the reply (default true). False returns the run id at once." },
        timeout_seconds: timeoutProp
      },
      required: ["target", "text"],
      additionalProperties: false
    },
    annotations: { title: "Send a message", readOnlyHint: false, destructiveHint: false, idempotentHint: false, openWorldHint: true }
  },
  {
    name: "wait_for_reply",
    description: "Wait for a bot's or channel's run to end (the latest one unless run_id names it) and return the reply.",
    inputSchema: {
      type: "object",
      properties: { ...targetProps, run_id: { type: "string", description: "The run to wait for, from send_message." }, timeout_seconds: timeoutProp },
      required: ["target"],
      additionalProperties: false
    },
    annotations: { title: "Wait for a reply", ...readOnly }
  },
  {
    name: "interrupt",
    description: "Stop what a bot or channel is doing.",
    inputSchema: { type: "object", properties: targetProps, required: ["target"], additionalProperties: false },
    annotations: { title: "Stop a run", readOnlyHint: false, destructiveHint: false, idempotentHint: true, openWorldHint: false }
  },
  {
    name: "export_crew_file",
    description: "A Crew file (Markdown with YAML frontmatter) for a bot, a channel, or the whole team when no target is given. Credentials are removed.",
    inputSchema: {
      type: "object",
      properties: { target: targetProps.target, kind: { type: "string", enum: ["bot", "channel", "team"], description: "What to export; team when no target." } },
      additionalProperties: false
    },
    annotations: { title: "Export a Crew file", ...readOnly }
  }
];

class ArgumentError extends Error {}

type Args = Record<string, unknown>;

function text(value: string, isError = false): ToolResult {
  const capped = value.length > MAX_RESULT_CHARS ? `${value.slice(0, MAX_RESULT_CHARS)}\n\n(cut at ${MAX_RESULT_CHARS.toLocaleString("en-US")} characters)` : value;
  return { content: [{ type: "text", text: capped }], ...(isError ? { isError: true } : {}) };
}

function json(value: unknown): ToolResult {
  return text(JSON.stringify(value, null, 2));
}

function stringArg(args: Args, name: string, required: boolean, max = 200): string | undefined {
  const value = args[name];
  if (value === undefined && !required) return undefined;
  if (typeof value !== "string" || value.trim() === "") throw new ArgumentError(`${name} must be a non-empty string.`);
  if (value.length > max) throw new ArgumentError(`${name} is at most ${max.toLocaleString("en-US")} characters.`);
  return value;
}

function intArg(args: Args, name: string, fallback: number, max: number): number {
  const value = args[name];
  if (value === undefined) return fallback;
  if (typeof value !== "number" || !Number.isInteger(value) || value < 1) throw new ArgumentError(`${name} must be a whole number of at least 1.`);
  if (value > max) throw new ArgumentError(`${name} is at most ${max}.`);
  return value;
}

function kindArg(args: Args, allowTeam: boolean): string | undefined {
  const kind = args.kind;
  if (kind === undefined) return undefined;
  if (kind === "bot" || kind === "channel" || (allowTeam && kind === "team")) return kind;
  throw new ArgumentError(`kind is ${allowTeam ? "bot, channel or team" : "bot or channel"}.`);
}

function target(args: Args): Args {
  const kind = kindArg(args, false);
  return { target: stringArg(args, "target", true), ...(kind !== undefined ? { kind } : {}) };
}

/** The longest wait a call may ask for: 600 seconds, lowered by EXP_CODE_CREW_MCP_TIMEOUT_MS. */
export function maxWaitMs(env: NodeJS.ProcessEnv): number {
  const ceiling = MAX_WAIT_SECONDS * 1000;
  const raw = env[CREW_MCP_TIMEOUT_ENV];
  if (raw === undefined || !/^\d+$/.test(raw.trim())) return ceiling;
  const value = Number(raw.trim());
  return value > 0 ? Math.min(value, ceiling) : ceiling;
}

function waitMs(args: Args, env: NodeJS.ProcessEnv): number {
  return Math.min(intArg(args, "timeout_seconds", DEFAULT_WAIT_SECONDS, MAX_WAIT_SECONDS) * 1000, maxWaitMs(env));
}

/** A wait outcome as a tool result: the status and run id first, then the reply. */
function outcomeResult(outcome: CrewWaitOutcome, timeoutMs: number): ToolResult {
  const name = outcome.target.name;
  const reply = outcome.turn?.reply ?? "";
  const body = reply !== "" ? `\n\n${reply}` : "";
  switch (outcome.status) {
    case "complete":
      return text(`${name} replied (run ${outcome.runId}).${body}`);
    case "needs_input":
      return text(`Status: needs_input (run ${outcome.runId}). ${describeWaitingInput(outcome)} After that, call wait_for_reply with run_id "${outcome.runId}".${body}`);
    case "timeout":
      return text(`Status: timeout (run ${outcome.runId}). ${name} is still working after ${Math.round(timeoutMs / 1000)} seconds. Call wait_for_reply with run_id "${outcome.runId}" to keep waiting.${body}`);
    default:
      return text(`Status: ${outcome.status} (run ${outcome.runId}). ${describeRunEnding(outcome) ?? ""}${body}`, true);
  }
}

type ToolHandler = (args: Args, call: (method: string, params?: Args, waitMs?: number) => Promise<unknown>, env: NodeJS.ProcessEnv) => Promise<ToolResult>;

const HANDLERS: Record<string, ToolHandler> = {
  async get_system_health(_args, call) {
    const health = (await call("health")) as CrewHealth;
    return json({ app: "running", ...health, ...(health.signedIn ? {} : { note: "The Crew app is signed out. The user signs in in the app." }) });
  },
  async list_bots(_args, call) {
    return json(((await call("list")) as CrewList).bots);
  },
  async list_channels(_args, call) {
    return json(((await call("list")) as CrewList).channels);
  },
  async list_models(_args, call) {
    return json((await call("models")) as CrewModels);
  },
  async get_messages(args, call) {
    const result = (await call("messages", { ...target(args), limit: intArg(args, "limit", 10, MAX_MESSAGES) })) as CrewMessages;
    return json({
      target: result.target,
      messages: result.messages.map((turn) => ({
        runId: turn.runId,
        at: turn.at === null ? null : new Date(turn.at).toISOString(),
        from: turn.from,
        prompt: turn.prompt,
        reply: turn.reply,
        status: turn.status,
        ...(turn.tools.length > 0 ? { tools: [...new Set(turn.tools)] } : {}),
        ...(turn.question !== undefined ? { question: turn.question } : {}),
        ...(turn.error !== undefined ? { error: turn.error } : {})
      }))
    });
  },
  async send_message(args, call, env) {
    const params = { ...target(args), text: stringArg(args, "text", true, MAX_MESSAGE_CHARS) };
    const wait = args.wait === undefined ? true : args.wait;
    if (typeof wait !== "boolean") throw new ArgumentError("wait must be true or false.");
    if (!wait) {
      const started = (await call("send", params)) as { target: { name: string }; runId: string };
      return text(`Sent to ${started.target.name} (run ${started.runId}). Call wait_for_reply with run_id "${started.runId}" for the reply.`);
    }
    const timeoutMs = waitMs(args, env);
    return outcomeResult((await call("send", { ...params, wait: true, timeoutMs, onInput: "exit" }, timeoutMs)) as CrewWaitOutcome, timeoutMs);
  },
  async wait_for_reply(args, call, env) {
    const runId = stringArg(args, "run_id", false);
    const timeoutMs = waitMs(args, env);
    const params = { ...target(args), timeoutMs, onInput: "exit", ...(runId !== undefined ? { runId } : {}) };
    return outcomeResult((await call("wait", params, timeoutMs)) as CrewWaitOutcome, timeoutMs);
  },
  async interrupt(args, call) {
    const result = (await call("stop", target(args))) as { target: { name: string }; stopped: boolean };
    return text(result.stopped ? `Stopped ${result.target.name}.` : `${result.target.name} was not working.`);
  },
  async export_crew_file(args, call) {
    const kind = kindArg(args, true);
    const name = stringArg(args, "target", false);
    if (kind === "team" && name !== undefined) throw new ArgumentError("A team export takes no target.");
    if (name === undefined && kind !== undefined && kind !== "team") throw new ArgumentError("Name the bot or channel to export.");
    const params = name === undefined ? { kind: "team" } : { target: name, ...(kind !== undefined ? { kind } : {}) };
    const result = (await call("export", params)) as { markdown: string; fileName: string; removedSecrets: number };
    const note = result.removedSecrets > 0 ? `\n\n(${result.removedSecrets} credentials were removed.)` : "";
    return text(`${result.fileName}\n\n${result.markdown}${note}`);
  }
};

/** Run one tool call against the app; any failure becomes an error result. */
async function callTool(name: string, args: Args, options: CrewMcpOptions, signal: AbortSignal): Promise<ToolResult> {
  const handler = HANDLERS[name]!;
  let client: CrewControlClient | undefined;
  const call = async (method: string, params: Args = {}, wait?: number): Promise<unknown> => {
    client ??= await CrewControlClient.open(options.dataDir);
    const bounded = wait === undefined ? signal : AbortSignal.any([signal, AbortSignal.timeout(wait + CLIENT_GRACE_MS)]);
    try {
      return await client.request(method, params, bounded);
    } catch (error) {
      if (error instanceof CrewControlError && error.code === "aborted" && !signal.aborted) throw new CrewControlError("timeout", "The Crew app did not answer in time.");
      throw error;
    }
  };
  try {
    return await handler(args, call, options.env);
  } catch (error) {
    if (error instanceof ArgumentError) return text(error.message, true);
    if (error instanceof CrewControlError) {
      if (error.code === "not_running" || error.code === "closed") return text(NOT_RUNNING_MESSAGE, true);
      if (error.code === "unavailable" && /sign in|signed out/i.test(error.message)) return text(`${error.message} The user signs in in the Crew app.`, true);
      return text(error.message, true);
    }
    return text((error as Error).message, true);
  } finally {
    client?.close();
  }
}

function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** Serve MCP on `input`/`output` until the input ends or the signal aborts. */
export async function runCrewMcpServer(options: CrewMcpOptions): Promise<void> {
  const write = (message: unknown): void => {
    options.output.write(`${JSON.stringify(message)}\n`);
  };
  const reply = (id: JsonRpcId, result: unknown): void => write({ jsonrpc: "2.0", id, result });
  const replyError = (id: JsonRpcId | null, code: number, message: string): void => write({ jsonrpc: "2.0", id, error: { code, message } });
  const calls = new Map<JsonRpcId, AbortController>();
  const running = new Set<Promise<void>>();
  const stopAll = new AbortController();

  const handle = (message: Record<string, unknown>): void => {
    const method = message.method;
    const hasId = typeof message.id === "string" || typeof message.id === "number";
    const id = hasId ? (message.id as JsonRpcId) : null;
    if (typeof method !== "string") {
      // A response to a request this server never sends, or junk.
      if (hasId && message.result === undefined && message.error === undefined) replyError(id, JSON_RPC_ERROR_CODES.invalidRequest, "Invalid request.");
      return;
    }
    const params = isObject(message.params) ? message.params : {};
    if (id === null) {
      if (method === "notifications/cancelled" && (typeof params.requestId === "string" || typeof params.requestId === "number")) calls.get(params.requestId)?.abort();
      return;
    }
    switch (method) {
      case "initialize": {
        const requested = params.protocolVersion;
        const version = (CREW_MCP_PROTOCOL_VERSIONS as readonly unknown[]).includes(requested) ? (requested as string) : CREW_MCP_PROTOCOL_VERSIONS[0];
        reply(id, {
          protocolVersion: version,
          capabilities: { tools: { listChanged: false } },
          serverInfo: { name: CREW_MCP_SERVER_NAME, title: "exp-code Crew", version: EXP_CODE_VERSION },
          instructions:
            "Talk to the user's Crew (a team of bots in the exp-code Crew desktop app). list_bots and list_channels name the targets; send_message waits for the reply. " +
            "The app must be running. Tool approvals and questions are answered by the user in the app."
        });
        return;
      }
      case "ping":
        reply(id, {});
        return;
      case "tools/list":
        reply(id, { tools: CREW_MCP_TOOLS });
        return;
      case "tools/call": {
        const name = params.name;
        if (typeof name !== "string" || HANDLERS[name] === undefined) {
          replyError(id, JSON_RPC_ERROR_CODES.invalidParams, `Unknown tool: ${String(name)}.`);
          return;
        }
        if (calls.has(id)) {
          replyError(id, JSON_RPC_ERROR_CODES.invalidRequest, "A request with this id is still running.");
          return;
        }
        if (calls.size >= MAX_CONCURRENT_CALLS) {
          reply(id, text(`At most ${MAX_CONCURRENT_CALLS} Crew tool calls run at once. Try again when one finishes.`, true));
          return;
        }
        const args = isObject(params.arguments) ? params.arguments : {};
        const controller = new AbortController();
        const signal = AbortSignal.any([controller.signal, stopAll.signal]);
        calls.set(id, controller);
        const done: Promise<void> = callTool(name, args, options, signal).then(
          (result) => {
            calls.delete(id);
            // A cancelled request gets no answer.
            if (!controller.signal.aborted && !stopAll.signal.aborted) reply(id, result);
          },
          (error: unknown) => {
            calls.delete(id);
            if (!stopAll.signal.aborted) replyError(id, JSON_RPC_ERROR_CODES.internalError, (error as Error).message);
          }
        ).finally(() => running.delete(done));
        running.add(done);
        return;
      }
      default:
        replyError(id, JSON_RPC_ERROR_CODES.methodNotFound, `Method not found: ${method}.`);
    }
  };

  const onLine = (line: string): void => {
    if (line.trim() === "") return;
    let message: unknown;
    try {
      message = JSON.parse(line) as unknown;
    } catch {
      replyError(null, JSON_RPC_ERROR_CODES.parseError, "Parse error.");
      return;
    }
    if (Array.isArray(message)) {
      replyError(null, JSON_RPC_ERROR_CODES.invalidRequest, "Batches are not supported.");
      return;
    }
    if (!isObject(message) || message.jsonrpc !== "2.0") {
      replyError(isObject(message) && (typeof message.id === "string" || typeof message.id === "number") ? message.id : null, JSON_RPC_ERROR_CODES.invalidRequest, "Invalid request.");
      return;
    }
    handle(message);
  };

  await new Promise<void>((resolve) => {
    let buffer = "";
    let finished = false;
    const finish = (): void => {
      if (finished) return;
      finished = true;
      options.input.off("data", onData);
      options.input.off("end", finish);
      options.input.off("close", finish);
      options.signal?.removeEventListener("abort", stop);
      resolve();
    };
    const stop = (): void => {
      stopAll.abort();
      finish();
    };
    const onData = (chunk: Buffer | string): void => {
      buffer += typeof chunk === "string" ? chunk : chunk.toString("utf8");
      let newline: number;
      while ((newline = buffer.indexOf("\n")) >= 0) {
        const line = buffer.slice(0, newline);
        buffer = buffer.slice(newline + 1);
        onLine(line);
      }
      if (buffer.length > MAX_INPUT_LINE) {
        buffer = "";
        replyError(null, JSON_RPC_ERROR_CODES.invalidRequest, "Message too large.");
      }
    };
    if (options.signal?.aborted === true) {
      stop();
      return;
    }
    options.signal?.addEventListener("abort", stop, { once: true });
    options.input.on("data", onData);
    options.input.once("end", finish);
    options.input.once("close", finish);
    options.input.resume();
  });
  // The input ended: answer the calls still running (they are bounded by their own timeouts).
  await Promise.all([...running]);
}
