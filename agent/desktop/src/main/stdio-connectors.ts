import { homedir } from "node:os";
import { delimiter } from "node:path";
import { McpClient, StdioTransport, type Tool } from "@earendil-works/pi-mcp";
import type { CustomServerSpec } from "../connector-spec.js";
import { startArgs } from "./connector-args.js";
import { mcpSession, type McpServerRef } from "./connector-session.js";
import type { ConnectorSession } from "./connector-tools.js";

/** How long a command server gets to start and list its tools (npx may download it first). */
export const STDIO_START_MS = 60_000;
const REFUSED = /^(EXP_|AGENT_|ELECTRON_|NODE_OPTIONS$)/i;
/** Where package runners usually live; a GUI app's own PATH often lacks them. */
const COMMON_BINS = ["/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/bin", "/usr/sbin", "/sbin"];
const WINDOWS_KEEP = ["SYSTEMROOT", "WINDIR", "APPDATA", "LOCALAPPDATA", "USERPROFILE", "TEMP", "TMP", "PATHEXT", "COMSPEC"];

/**
 * The environment a command server starts with: only the variables the person configured, plus a
 * minimal PATH and HOME (and the few Windows needs to run programs). Nothing of the app's own
 * environment reaches it: not the gateway key, not exp-code's settings, not proxies or tokens.
 */
export function serverEnvironment(env: Record<string, string> | undefined, parent: NodeJS.ProcessEnv = process.env, platform = process.platform): Record<string, string> {
  const result: Record<string, string> = {};
  const path = [...(parent.PATH ?? parent.Path ?? "").split(delimiter), ...(platform === "win32" ? [] : COMMON_BINS)].filter(Boolean);
  result.PATH = [...new Set(path)].join(delimiter);
  result.HOME = parent.HOME ?? homedir();
  if (platform === "win32") for (const name of WINDOWS_KEEP) { const value = parent[name]; if (value) result[name] = value; }
  for (const [name, value] of Object.entries(env ?? {})) {
    if (REFUSED.test(name) && !(name.toUpperCase() === "ELECTRON_RUN_AS_NODE" && value === "1")) continue;
    result[name] = value;
  }
  return result;
}

/** Starts the server, completes the handshake and lists its tools, within `STDIO_START_MS`. */
async function start(spec: CustomServerSpec, signal: AbortSignal): Promise<{ client: McpClient; tools: Tool[] }> {
  const transport = new StdioTransport({
    command: spec.command!, args: startArgs(spec), env: serverEnvironment(spec.env), inheritEnv: false, cwd: homedir(),
    stderr: "pipe", maxStderrBytes: 16 * 1024, maxMessageBytes: 32 * 1024 * 1024, closeTimeoutMs: 2_000,
  });
  const client = new McpClient({ name: "exp-code", version: "1", requestTimeoutMs: STDIO_START_MS });
  const bounded = AbortSignal.any([signal, AbortSignal.timeout(STDIO_START_MS)]);
  try {
    await new Promise<void>((resolve, reject) => {
      const stop = () => reject(signal.aborted ? signal.reason : new Error(`${spec.name} did not answer within ${STDIO_START_MS / 1000} seconds.`));
      bounded.addEventListener("abort", stop, { once: true });
      client.connect(transport).then(() => resolve(), reject).finally(() => bounded.removeEventListener("abort", stop));
    });
    const tools = await client.listTools({ signal: bounded });
    return { client, tools };
  } catch (error) {
    await client.close().catch(() => {});
    throw new Error(startFailure(spec, error));
  }
}

/** Why a command server did not start, without its stderr (which can echo secrets). */
export function startFailure(spec: CustomServerSpec, error: unknown): string {
  const code = (error as NodeJS.ErrnoException)?.code;
  if (code === "ENOENT") return `Could not find the command ${spec.command}. Install it, or give its full path.`;
  if (code === "EACCES") return `The command ${spec.command} is not allowed to run. Check its permissions.`;
  const message = (error as Error)?.message ?? "";
  if (/did not answer within/.test(message)) return message;
  if (/closed|exited|EPIPE/i.test(message)) return `${spec.name} stopped before it answered. Check its settings and environment variables.`;
  return `${spec.name} did not start: ${message.slice(0, 200) || "unknown error"}.`;
}

/** Starts, lists and stops a command server: the Test button and the background health check. */
export async function probeStdio(spec: CustomServerSpec, signal: AbortSignal): Promise<Tool[]> {
  const { client, tools } = await start(spec, signal);
  await client.close().catch(() => {});
  return tools;
}

/** A run's session with its own server process, stopped when the run ends. */
export async function openStdioSession(server: McpServerRef, spec: CustomServerSpec, signal: AbortSignal, authorization: AbortSignal): Promise<ConnectorSession> {
  const { client, tools } = await start(spec, signal);
  const close = () => client.close().catch(() => {});
  signal.addEventListener("abort", () => void close(), { once: true });
  return mcpSession(client, server, tools, { signal, authorization, close, signInHint: () => null });
}
