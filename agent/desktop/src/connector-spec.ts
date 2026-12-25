import { checkedConnectorName, checkedConnectorUrl } from "./connector-directory.js";

/**
 * The checked form of a custom MCP server, shared by the host (which saves and runs it) and the
 * settings form (which shows the same errors before anything is sent). Pure: no Node imports.
 */
export type ConnectorTransport = "http" | "sse" | "stdio";
export interface CustomServerSpec {
  name: string;
  transport: ConnectorTransport;
  url?: string;
  headers?: Record<string, string>;
  command?: string;
  args?: string[];
  env?: Record<string, string>;
  /** How long one tool call may run, 1 to 60 minutes. Default one minute. */
  timeoutMs?: number;
  /** Characters of one tool result the model reads; longer results go to a file. 0 never trims. */
  resultLimit?: number;
}

export const CALL_TIMEOUT = { min: 60_000, max: 60 * 60_000, default: 60_000 } as const;
export const RESULT_LIMIT = { max: 2_000_000, default: 40_000 } as const;
export const MAX_HEADERS = 32;
export const MAX_ENV = 64;
export const MAX_ARGS = 64;
/** Env names a server may never set: the app's own settings and the runner's gateway key. */
const REFUSED_ENV_PREFIXES = ["EXP_", "AGENT_", "ELECTRON_", "NODE_OPTIONS"];
const HEADER_NAME = /^[!#$%&'*+.^_`|~0-9A-Za-z-]{1,128}$/;
const ENV_NAME = /^[A-Za-z_][A-Za-z0-9_]{0,127}$/;
/** Headers the transport sets itself. */
const RESERVED_HEADERS = new Set(["host", "content-length", "content-type", "accept", "connection", "transfer-encoding", "mcp-session-id", "mcp-protocol-version", "last-event-id"]);

/**
 * Why a value looks like a placeholder from a setup guide rather than the real secret, or null.
 * `$VAR`, `${VAR}`, `${input:...}`, `<token>`, `YOUR_API_KEY` and `your-token-here` are never saved as written.
 */
export function placeholderReason(value: string): string | null {
  const text = value.trim();
  if (/^\$\{?[A-Za-z_][A-Za-z0-9_:.-]*\}?$/.test(text) || /\$\{input:[^}]*\}/.test(text)) return "variable";
  if (/^<[^<>]{1,80}>$/.test(text) || /(^|[\s"'=])<[a-z][a-z0-9 _-]{1,60}>/i.test(text)) return "placeholder";
  if (/\bYOUR[_-][A-Z0-9_-]{2,}\b/.test(text) || /^your[-_ ][a-z0-9 _-]*(here|token|key|password|secret)$/i.test(text)) return "placeholder";
  return null;
}

function rowError(kind: "Header" | "Variable", name: string, reason: string): Error {
  return new Error(reason === "variable"
    ? `Paste the real value of ${name}, not a variable name. The app does not read your shell's variables.`
    : `${kind} ${name} still holds a placeholder. Paste the real value.`);
}

function checkedHeaders(value: unknown): Record<string, string> | undefined {
  if (value === undefined) return undefined;
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Headers must be name and value pairs.");
  const entries = Object.entries(value as Record<string, unknown>);
  if (entries.length > MAX_HEADERS) throw new Error(`Add at most ${MAX_HEADERS} headers.`);
  const seen = new Set<string>();
  const headers: Record<string, string> = {};
  for (const [name, raw] of entries) {
    if (!HEADER_NAME.test(name)) throw new Error(`"${name.slice(0, 40)}" is not a valid header name.`);
    const lower = name.toLowerCase();
    if (RESERVED_HEADERS.has(lower)) throw new Error(`The app sets ${name} itself. Remove that header.`);
    if (seen.has(lower)) throw new Error(`The header ${name} is listed twice.`);
    seen.add(lower);
    if (typeof raw !== "string" || /[\r\n\0]/.test(raw) || raw.length > 8_192) throw new Error(`The value of ${name} must be one line.`);
    const reason = raw && placeholderReason(raw);
    if (reason) throw rowError("Header", name, reason);
    headers[name] = raw;
  }
  return headers;
}

function checkedEnv(value: unknown): Record<string, string> | undefined {
  if (value === undefined) return undefined;
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Environment variables must be name and value pairs.");
  const entries = Object.entries(value as Record<string, unknown>);
  if (entries.length > MAX_ENV) throw new Error(`Add at most ${MAX_ENV} environment variables.`);
  const env: Record<string, string> = {};
  for (const [name, raw] of entries) {
    if (!ENV_NAME.test(name)) throw new Error(`"${name.slice(0, 40)}" is not a valid variable name. Use letters, digits and underscores.`);
    const upper = name.toUpperCase();
    if (REFUSED_ENV_PREFIXES.some(prefix => upper.startsWith(prefix))) {
      if (!(upper === "ELECTRON_RUN_AS_NODE" && raw === "1")) throw new Error(`${name} is reserved for exp-code. Use another name.`);
    }
    if (typeof raw !== "string" || raw.includes("\0") || raw.length > 32_768) throw new Error(`The value of ${name} is too long or not text.`);
    const reason = raw && placeholderReason(raw);
    if (reason) throw rowError("Variable", name, reason);
    env[name] = raw;
  }
  return env;
}

function checkedNumber(value: unknown, label: string, min: number, max: number): number | undefined {
  if (value === undefined) return undefined;
  if (typeof value !== "number" || !Number.isInteger(value) || value < min || value > max) throw new Error(`${label} must be a whole number from ${min.toLocaleString("en-US")} to ${max.toLocaleString("en-US")}.`);
  return value;
}

/** Checks a whole spec. Throws an error a person can act on; returns a copy with only known fields. */
export function checkedServerSpec(value: unknown): CustomServerSpec {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Describe the server to add.");
  const input = value as Record<string, unknown>;
  const name = checkedConnectorName(input.name);
  const transport = input.transport;
  if (transport !== "http" && transport !== "sse" && transport !== "stdio") throw new Error("Choose how to reach the server: a command or a URL.");
  const timeoutMs = checkedNumber(input.timeoutMs, "The call time limit", CALL_TIMEOUT.min, CALL_TIMEOUT.max);
  const resultLimit = checkedNumber(input.resultLimit, "The result size limit", 0, RESULT_LIMIT.max);
  const common = { name, transport: transport as ConnectorTransport, ...(timeoutMs !== undefined ? { timeoutMs } : {}), ...(resultLimit !== undefined ? { resultLimit } : {}) };
  if (transport === "stdio") {
    if (input.url !== undefined || input.headers !== undefined) throw new Error("A command server takes no URL or headers.");
    const command = typeof input.command === "string" ? input.command.trim() : "";
    if (!command || command.length > 1_024 || /[\r\n\0]/.test(command)) throw new Error("Enter the command that starts the server, such as npx.");
    const args = input.args === undefined ? [] : input.args;
    if (!Array.isArray(args) || args.length > MAX_ARGS) throw new Error(`Give at most ${MAX_ARGS} arguments, one per line.`);
    for (const arg of args) if (typeof arg !== "string" || arg.includes("\0") || arg.length > 4_096) throw new Error("Each argument must be text of up to 4,096 characters.");
    const env = checkedEnv(input.env);
    // `${NAME}` naming one of this server's own variables is the app's reference (a key kept masked); anything else is a placeholder.
    for (const arg of args as string[]) {
      const own = arg.replace(/\$\{([A-Za-z_][A-Za-z0-9_]*)\}/g, (match, ref: string) => env && Object.hasOwn(env, ref) ? "" : match);
      const reason = own.trim() ? placeholderReason(own) : null;
      if (reason) throw new Error(`The argument ${arg.slice(0, 40)} is a placeholder. Paste the real value.`);
    }
    return { ...common, command, args: args as string[], ...(env && Object.keys(env).length ? { env } : {}) };
  }
  if (input.command !== undefined || input.args !== undefined || input.env !== undefined) throw new Error("A URL server takes no command or environment variables.");
  if (typeof input.url !== "string" || !input.url.trim()) throw new Error("Enter the server's URL.");
  const url = checkedConnectorUrl(input.url);
  const headers = checkedHeaders(input.headers);
  return { ...common, url, ...(headers && Object.keys(headers).length ? { headers } : {}) };
}

/** A short "where" for a server: its host, or the command it runs. */
export function serverWhere(spec: Pick<CustomServerSpec, "transport" | "url" | "command" | "args">): string {
  if (spec.transport === "stdio") { const line = [spec.command, ...(spec.args ?? [])].join(" "); return line.length > 80 ? line.slice(0, 77) + "..." : line; }
  try { return new URL(spec.url ?? "").host; } catch { return spec.url ?? ""; }
}
