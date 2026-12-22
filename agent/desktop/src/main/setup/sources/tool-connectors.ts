import { connectorDirectory } from "../../../connector-directory.js";
import { parsePaste } from "../../../connector-paste.js";
import type { CustomServerSpec } from "../../../connector-spec.js";
import { importedServerName, pasteEntry, withoutValues } from "../../crew/ai-apps.js";
import type { BundleConnector } from "../types.js";
import { isRecord, str, type Gather } from "./tool-read.js";

/**
 * MCP servers from a tool's config, as bundle connectors: a server our directory has becomes that
 * connector (signed into here), any other a custom server with every env and header value blank.
 * `needs` names the blanked values and every variable the entry refers to; values never come along.
 * Header helpers, OAuth settings and env files are not read or carried.
 */
export type ServerDialect = "mcpServers" | "codex" | "opencode" | "gemini";

const MAX_NEEDS = 32;
/** Cursor's own variables, not values a person fills in. */
const BUILTIN_VARIABLES = new Set(["userHome", "workspaceFolder", "workspaceFolderBasename", "pathSeparator"]);

/** Variable names an entry refers to: `${VAR}`, `${VAR:-x}`, `${env:VAR}`, `{env:VAR}`, `$VAR`. */
export function variableNames(text: string): string[] {
  const names = new Set<string>();
  for (const pattern of [/\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-[^}]*)?\}/g, /\{env:([A-Za-z_][A-Za-z0-9_]*)\}/g, /\$([A-Z_][A-Z0-9_]*)\b/g]) {
    for (const match of text.matchAll(pattern)) if (!BUILTIN_VARIABLES.has(match[1]!)) names.add(match[1]!);
  }
  return [...names];
}

const normalUrl = (url: URL) => `${url.protocol}//${url.host.toLowerCase()}${url.pathname.replace(/\/+$/, "")}`;
const directory = connectorDirectory.map((entry) => ({ id: entry.id, url: new URL(entry.url) }));

/** The directory connector a server address is: the same address, or the only directory entry on that host. */
export function directoryMatch(address: string): string | undefined {
  let url: URL;
  try { url = new URL(address); } catch { return undefined; }
  const exact = directory.find((entry) => normalUrl(entry.url) === normalUrl(url));
  if (exact) return exact.id;
  const sameHost = directory.filter((entry) => entry.url.host.toLowerCase() === url.host.toLowerCase());
  return sameHost.length === 1 ? sameHost[0]!.id : undefined;
}

const strings = (value: unknown): Record<string, unknown> | undefined => isRecord(value) ? value : undefined;

/** One entry in the shape a pasted `mcpServers` block has, or null for a server switched off or of no known shape. */
function shaped(dialect: ServerDialect, raw: Record<string, unknown>): Record<string, unknown> | null {
  switch (dialect) {
    case "codex":
      if (raw.enabled === false) return null;
      return pasteEntry("codex", raw);
    case "opencode": {
      if (raw.disabled === true || raw.enabled === false) return null;
      if (Array.isArray(raw.command)) {
        const [command, ...args] = raw.command;
        return pasteEntry("claudeCode", { command, args, ...(strings(raw.environment) ? { env: raw.environment } : {}) });
      }
      return typeof raw.url === "string" ? pasteEntry("claudeCode", { type: "http", url: raw.url, ...(strings(raw.headers) ? { headers: raw.headers } : {}) }) : null;
    }
    case "gemini":
      // In Gemini `url` is an SSE endpoint and `httpUrl` a streamable HTTP one.
      if (typeof raw.httpUrl === "string") return pasteEntry("claudeCode", { type: "http", url: raw.httpUrl, ...(strings(raw.headers) ? { headers: raw.headers } : {}) });
      if (typeof raw.url === "string") return pasteEntry("claudeCode", { type: "sse", url: raw.url, ...(strings(raw.headers) ? { headers: raw.headers } : {}) });
      return pasteEntry("claudeCode", raw);
    case "mcpServers":
      if (raw.disabled === true) return null;
      return pasteEntry("claudeCode", raw);
  }
}

/** Value names an entry points at without holding them (Codex's token and pass-through variables). */
function referencedNames(dialect: ServerDialect, raw: Record<string, unknown>): string[] {
  const names = variableNames(JSON.stringify([raw.command, raw.args, raw.url, raw.httpUrl, raw.env, raw.environment, raw.headers, raw.http_headers]));
  if (dialect === "codex") {
    const bearer = str(raw.bearer_token_env_var);
    if (bearer) names.push(bearer);
    if (Array.isArray(raw.env_vars)) for (const item of raw.env_vars) { const name = isRecord(item) ? str(item.name) : str(item); if (name) names.push(name); }
    if (isRecord(raw.env_http_headers)) for (const value of Object.values(raw.env_http_headers)) { const name = str(value); if (name) names.push(name); }
  }
  return names;
}

const SECRET_FLAG = /^--?[\w-]*(key|token|secret|password|passwd|auth|credential)[\w-]*$/i;
/** Args a flag names as a secret (`--token abc`, `--api-key=abc`) blanked; the flags are returned as names to fill in. */
export function withoutFlagValues(args: readonly string[]): { args: string[]; flags: string[] } {
  const flags: string[] = [];
  const out = args.map((arg, at) => {
    const inline = /^(--?[\w-]+)=(.+)$/.exec(arg);
    if (inline && SECRET_FLAG.test(inline[1]!)) { flags.push(inline[1]!); return `${inline[1]}=`; }
    const previous = args[at - 1];
    if (at > 0 && previous && SECRET_FLAG.test(previous) && arg && !arg.startsWith("-")) { flags.push(previous); return ""; }
    return arg;
  });
  return { args: out, flags };
}

const identityOf = (spec: CustomServerSpec) => spec.transport === "stdio" ? `command ${JSON.stringify([spec.command, ...(spec.args ?? [])])}` : `url ${spec.url}`;

/** Adds every server of one `{name: entry}` map; `skip` drops servers the tool has switched off. */
export function addServers(gather: Gather, entries: Record<string, unknown> | null | undefined, dialect: ServerDialect, origin: string, skip?: (name: string) => boolean): void {
  const identities = new Set<string>();
  for (const [rawName, raw] of Object.entries(entries ?? {})) {
    if (!isRecord(raw) || skip?.(rawName)) continue;
    const entry = shaped(dialect, raw);
    if (!entry) continue;
    const valueCount = [entry.env, entry.headers].reduce<number>((count, values) => count + (isRecord(values) ? Object.values(values).filter((value) => value !== "").length : 0), 0);
    const url = typeof entry.url === "string" ? entry.url : undefined;
    const catalogId = url ? directoryMatch(url) : undefined;
    if (catalogId) {
      // A directory connector signs in here; its keys and headers from the other tool are not needed.
      gather.addConnector({ catalogId, name: catalogId, origin, needs: [] }, valueCount);
      continue;
    }
    const name = importedServerName(rawName);
    const parsed = parsePaste(JSON.stringify({ mcpServers: { [name]: entry } }));
    if ("error" in parsed || !parsed.servers[0]) continue;
    const blanked = withoutValues(parsed.servers[0].spec, parsed.servers[0].missing);
    const flagged = withoutFlagValues(blanked.spec.args ?? []);
    const spec = blanked.spec.args ? { ...blanked.spec, args: flagged.args } : blanked.spec;
    const missing = [...blanked.missing, ...flagged.flags];
    const removed = blanked.removed + flagged.flags.length;
    const identity = identityOf(spec);
    if (identities.has(identity)) continue;
    identities.add(identity);
    const needs = [...new Set([...missing, ...referencedNames(dialect, raw)])].slice(0, MAX_NEEDS);
    const connector: BundleConnector = { spec, name: spec.name, origin, needs };
    gather.addConnector(connector, removed);
  }
}
