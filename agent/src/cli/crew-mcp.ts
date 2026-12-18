/**
 * `exp-code crew mcp`: an MCP server on stdio that lets another agent talk to the user's Crew.
 *
 * A small, bounded control plane over the app's local control socket (crew-client.ts); the tools
 * are in crew-mcp-tools.ts. It uses the same key as the CLI (crew-auth.ts: EXP_CODE_CREW_TOKEN, else
 * the saved login; inside a bot's run, a key for that run only). Each tool call opens its own
 * connection, so the server stays up while the app is closed and reopened; a call made then reports
 * that the app is not running. JSON-RPC 2.0, one message per line.
 */

import type { Readable } from "node:stream";
import { JSON_RPC_ERROR_CODES, type JsonRpcId } from "@earendil-works/pi-mcp";
import { EXP_CODE_VERSION } from "../version.js";
import { resolveKey } from "./crew-auth.js";
import { CrewControlClient, CrewControlError, NOT_RUNNING_MESSAGE } from "./crew-client.js";
import { ArgumentError, checkArgs, CREW_MCP_TOOLS, HANDLERS, maxWaitMs, result as text, type ToolResult } from "./crew-mcp-tools.js";

/** The protocol versions this server speaks, newest first. */
export const CREW_MCP_PROTOCOL_VERSIONS = ["2025-06-18", "2025-03-26"] as const;
export const CREW_MCP_SERVER_NAME = "exp-code-crew";
export { CREW_MCP_TOOLS, maxWaitMs };

const MAX_CONCURRENT_CALLS = 4;
const MAX_INPUT_LINE = 1024 * 1024;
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

/** Run one tool call against the app; any failure becomes an error result. */
async function callTool(name: string, args: Record<string, unknown>, options: CrewMcpOptions, signal: AbortSignal): Promise<ToolResult> {
  const handler = HANDLERS[name]!;
  let client: CrewControlClient | undefined;
  const call = async (method: string, params: Record<string, unknown> = {}, wait?: number): Promise<unknown> => {
    client ??= await CrewControlClient.open(options.dataDir, (await resolveKey(options.env, options.dataDir, undefined, signal)).token);
    const bounded = wait === undefined ? signal : AbortSignal.any([signal, AbortSignal.timeout(wait + CLIENT_GRACE_MS)]);
    try {
      return await client.request(method, params, bounded);
    } catch (error) {
      if (error instanceof CrewControlError && error.code === "aborted" && !signal.aborted) throw new CrewControlError("timeout", "The Crew app did not answer in time.");
      throw error;
    }
  };
  try {
    checkArgs(CREW_MCP_TOOLS.find((tool) => tool.name === name)!, args);
    return await handler(args, call, options.env);
  } catch (error) {
    if (error instanceof ArgumentError) return text(error.message, true);
    if (error instanceof CrewControlError) {
      if (error.code === "not_running" || error.code === "closed") return text(NOT_RUNNING_MESSAGE, true);
      if (error.code === "unavailable" && /sign in|signed out/i.test(error.message)) return text(`${error.message} The user signs in in the Crew app.`, true);
      if (error.code === "unauthorized") return text(`${error.message} The user runs exp-code crew login once (the app asks them to allow it), or passes a key in EXP_CODE_CREW_TOKEN.`, true);
      if (error.code === "forbidden" && /read/i.test(error.message)) return text(`${error.message} This tool changes Crew, so it needs a control key.`, true);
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
            "Talk to the user's Crew (a team of bots in the exp-code Crew desktop app). list_bots and list_channels name the targets; send_bot_message and send_channel_message start work, wait_for_conversation returns the reply. " +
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
