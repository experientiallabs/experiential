import { placeholderReason, serverWhere, type ConnectorTransport, type CustomServerSpec } from "./connector-spec.js";

/**
 * Reads what people paste from a server's setup guide: a URL, a `claude mcp add` or `add-json`
 * line, an npx / uvx / docker / node command, an `mcpServers` block, a VS Code `servers` block,
 * a map of servers, one server entry, or several of these lines. Pure, for the settings form.
 */
export interface PastedServer {
  spec: CustomServerSpec;
  /** Header or env names whose pasted value was a placeholder or a `$VARIABLE`: left blank to fill in. */
  missing: string[];
}
export type PasteResult = { servers: PastedServer[] } | { error: string };

const NOT_RECOGNIZED = "That doesn't look like a server link, a setup command or an mcpServers block. Paste the server's URL or the command from its guide.";

/** Splits a command line like a POSIX shell: quotes, backslash escapes, and line continuations. */
export function shellWords(line: string): string[] {
  const words: string[] = [];
  let word = "", quote: "'" | '"' | null = null, started = false;
  for (let i = 0; i < line.length; i++) {
    const char = line[i]!;
    if (quote) {
      if (char === quote) quote = null;
      // In double quotes a backslash-newline is a line continuation (removed), as in the shell.
      else if (char === "\\" && quote === '"' && line[i + 1] === "\n") i++;
      else if (char === "\\" && quote === '"' && i + 1 < line.length && /["\\$`]/.test(line[i + 1]!)) word += line[++i];
      else word += char;
    } else if (char === "'" || char === '"') { quote = char; started = true; }
    else if (char === "\\" && i + 1 < line.length) { const next = line[++i]!; if (next !== "\n") { word += next; started = true; } }
    else if (/\s/.test(char)) { if (started) { words.push(word); word = ""; started = false; } }
    else { word += char; started = true; }
  }
  if (quote) throw new Error("A quote in the command is not closed.");
  if (started) words.push(word);
  return words;
}

/**
 * Splits pasted text into its command lines at line breaks outside quotes, so a quoted argument that
 * spans lines (a `node -e` script) stays one argument. A backslash line continuation is left for
 * `shellWords`.
 */
export function commandLines(text: string): string[] {
  const lines: string[] = [];
  let start = 0, quote: "'" | '"' | null = null;
  for (let i = 0; i < text.length; i++) {
    const char = text[i]!;
    if (quote) {
      if (char === quote) quote = null;
      else if (char === "\\" && quote === '"') i++;
    } else if (char === "'" || char === '"') quote = char;
    else if (char === "\\") i++;
    else if (char === "#" && (i === start || /\s/.test(text[i - 1]!))) { const end = text.indexOf("\n", i); i = end < 0 ? text.length : end - 1; }
    else if (char === "\n") { lines.push(text.slice(start, i)); start = i + 1; }
  }
  lines.push(text.slice(start));
  return lines;
}

/** A server name from a package, image or host: `@scope/imap-mcp@1` becomes "imap-mcp". */
function nameFrom(text: string): string {
  const base = text.replace(/^@[^/]+\//, "").replace(/@[^@/]*$/, "").replace(/:[^/]*$/, "").split("/").filter(Boolean).at(-1) ?? text;
  const clean = base.replace(/\.(m?js|py)$/, "").replace(/^(mcp-server-|server-)/, "").slice(0, 60);
  return clean || "MCP server";
}
function hostName(url: string): string {
  try { return new URL(url).hostname.replace(/^(www|mcp|api)\./, "").split(".")[0] || "MCP server"; } catch { return "MCP server"; }
}

function blankPlaceholders(values: Record<string, string> | undefined, missing: string[]): Record<string, string> | undefined {
  if (!values) return undefined;
  const out: Record<string, string> = {};
  for (const [name, value] of Object.entries(values)) {
    if (placeholderReason(value)) { out[name] = ""; missing.push(name); } else out[name] = value;
  }
  return out;
}

function pair(text: string, separator: "=" | ":"): [string, string] {
  const at = text.indexOf(separator);
  if (at <= 0) throw new Error(separator === "=" ? `"${text.slice(0, 40)}" should look like NAME=value.` : `"${text.slice(0, 40)}" should look like Name: value.`);
  return [text.slice(0, at).trim(), text.slice(at + 1).trim()];
}

function finish(spec: CustomServerSpec, missing: string[] = []): PastedServer {
  const headers = blankPlaceholders(spec.headers, missing);
  const env = blankPlaceholders(spec.env, missing);
  // Arguments stay exactly as pasted: a placeholder one is named to fill in, and saving refuses it until it is.
  for (const arg of spec.args ?? []) if (placeholderReason(arg) && !missing.includes(arg)) missing.push(arg);
  return { spec: { ...spec, ...(headers ? { headers } : {}), ...(env ? { env } : {}) }, missing };
}

/** One JSON server entry: `{command, args, env}` or `{type, url, headers}`. */
function fromEntry(name: string, value: unknown): PastedServer {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error(`The entry for ${name} is not an object.`);
  const entry = value as Record<string, unknown>;
  const strings = (field: unknown, label: string): Record<string, string> | undefined => {
    if (field === undefined) return undefined;
    if (!field || typeof field !== "object" || Array.isArray(field) || Object.values(field).some(item => typeof item !== "string")) throw new Error(`The ${label} of ${name} must map names to text.`);
    return field as Record<string, string>;
  };
  const type = typeof entry.type === "string" ? entry.type.toLowerCase() : typeof entry.transport === "string" ? entry.transport.toLowerCase() : undefined;
  const url = typeof entry.url === "string" ? entry.url : typeof entry.serverUrl === "string" ? entry.serverUrl : typeof entry.httpUrl === "string" ? entry.httpUrl : undefined;
  if (typeof entry.command === "string") {
    const args = entry.args === undefined ? [] : entry.args;
    if (!Array.isArray(args) || args.some(arg => typeof arg !== "string")) throw new Error(`The args of ${name} must be a list of text.`);
    return finish({ name, transport: "stdio", command: entry.command, args: args as string[], env: strings(entry.env, "env") });
  }
  if (url !== undefined) {
    const transport: ConnectorTransport = type === "sse" ? "sse" : "http";
    return finish({ name, transport, url, headers: strings(entry.headers, "headers") });
  }
  if (type === "http" || type === "sse" || type === "streamable-http" || type === "streamablehttp") throw new Error(`${name} has no URL. Add its "url".`);
  throw new Error(`The entry for ${name} has no command or URL.`);
}

function fromJson(value: unknown): PastedServer[] {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error(NOT_RECOGNIZED);
  const object = value as Record<string, unknown>;
  const block = object.mcpServers ?? object.servers ?? (object.mcp as Record<string, unknown> | undefined)?.servers ?? object.context_servers;
  if (block !== undefined) {
    if (!block || typeof block !== "object" || Array.isArray(block)) throw new Error("The server list must map names to entries.");
    return Object.entries(block as Record<string, unknown>).map(([name, entry]) => fromEntry(name, entry));
  }
  if ("command" in object || "url" in object || "serverUrl" in object || "type" in object) {
    const name = typeof object.name === "string" ? object.name : typeof object.command === "string" ? nameFrom(String((object.args as unknown[] | undefined)?.find(arg => typeof arg === "string" && !String(arg).startsWith("-")) ?? object.command)) : hostName(String(object.url ?? object.serverUrl ?? ""));
    return [fromEntry(name, object)];
  }
  // A bare map of servers: every value is an entry.
  const entries = Object.entries(object);
  if (entries.length && entries.every(([, entry]) => entry && typeof entry === "object" && ("command" in (entry as object) || "url" in (entry as object) || "type" in (entry as object)))) {
    return entries.map(([name, entry]) => fromEntry(name, entry));
  }
  throw new Error(NOT_RECOGNIZED);
}

/** `claude mcp add [options] <name> <url | command> [-- args...]` and `claude mcp add-json <name> <json>`. */
function fromClaudeAdd(words: string[]): PastedServer {
  const rest = words.slice(3);
  if (words[2] === "add-json") {
    const [name, json] = rest.filter(word => !word.startsWith("-"));
    if (!name || !json) throw new Error("add-json needs a name and the JSON entry.");
    let parsed: unknown;
    try { parsed = JSON.parse(json); } catch { throw new Error("The JSON after add-json is not valid JSON."); }
    return fromEntry(name, parsed);
  }
  let transport: ConnectorTransport | undefined;
  const env: Record<string, string> = {}, headers: Record<string, string> = {};
  const positional: string[] = [];
  for (let i = 0; i < rest.length; i++) {
    const word = rest[i]!;
    if (word === "--") { positional.push(...rest.slice(i + 1)); break; }
    const value = () => { const next = rest[++i]; if (next === undefined) throw new Error(`${word} needs a value.`); return next; };
    if (word === "-t" || word === "--transport") { const kind = value().toLowerCase(); transport = kind === "sse" ? "sse" : kind === "stdio" ? "stdio" : "http"; }
    else if (word.startsWith("--transport=")) { const kind = word.slice(12).toLowerCase(); transport = kind === "sse" ? "sse" : kind === "stdio" ? "stdio" : "http"; }
    else if (word === "-e" || word === "--env") { const [k, v] = pair(value(), "="); env[k] = v; }
    else if (word === "-H" || word === "--header") { const [k, v] = pair(value(), ":"); headers[k] = v; }
    else if (word === "-s" || word === "--scope" || word === "--client-id" || word === "--callback-port") value();
    else if (word === "--client-secret") continue;
    else if (word.startsWith("-") && positional.length < 2) throw new Error(`The option ${word} is not supported here. Remove it and paste again.`);
    else positional.push(word);
  }
  const [name, target, ...args] = positional;
  if (!name || !target) throw new Error("The command needs a server name and its URL or command.");
  if (/^https?:\/\//i.test(target) && transport !== "stdio") return finish({ name, transport: transport ?? "http", url: target, headers });
  if (transport === "http" || transport === "sse") throw new Error(`Add the URL of ${name} after its name.`);
  return finish({ name, transport: "stdio", command: target, args, env });
}

/** `npx -y pkg`, `uvx pkg`, `docker run -i --rm -e X image`, `node server.js`, `python -m pkg`. */
function fromCommand(words: string[]): PastedServer {
  const env: Record<string, string> = {};
  let index = 0;
  // Leading NAME=value assignments become environment variables.
  while (index < words.length && /^[A-Za-z_][A-Za-z0-9_]*=/.test(words[index]!)) { const [k, v] = pair(words[index]!, "="); env[k] = v; index++; }
  const [command, ...args] = words.slice(index);
  if (!command) throw new Error(NOT_RECOGNIZED);
  const program = command.split(/[\\/]/).at(-1)!.replace(/\.(exe|cmd)$/i, "");
  let label: string | undefined;
  if (program === "npx" || program === "bunx" || program === "pnpx" || program === "uvx" || program === "pipx") label = args.find(arg => !arg.startsWith("-"));
  else if (program === "docker" || program === "podman") {
    if (args[0] !== "run") throw new Error("Paste the docker run command that starts the server.");
    for (let i = 1; i < args.length; i++) {
      const arg = args[i]!;
      if ((arg === "-e" || arg === "--env") && args[i + 1]?.includes("=")) { const [k, v] = pair(args[++i]!, "="); env[k] = v; // docker reads -e NAME from the environment the app gives it.
        args.splice(i - 1, 2, "-e", k); continue; }
      if (["-e", "--env", "--name", "-v", "--volume", "--network", "-p", "--platform", "--env-file", "-w"].includes(arg)) { i++; continue; }
      if (!arg.startsWith("-")) { label = arg; break; }
    }
  } else if (["node", "python", "python3", "deno", "bun", "uv"].includes(program)) label = args.filter(arg => !arg.startsWith("-") && !["run", "-m"].includes(arg)).at(-1);
  // Any other program must be a path or name itself as an MCP server, so prose is never taken for a command.
  else if (/^[\w./~\\:-]+$/.test(command) && (/[\\/]/.test(command) || /mcp/i.test(command))) label = command;
  else throw new Error(NOT_RECOGNIZED);
  return finish({ name: nameFrom(label ?? program), transport: "stdio", command, args, env: Object.keys(env).length ? env : undefined });
}

function fromLine(line: string): PastedServer {
  if (/^https?:\/\/\S+$/i.test(line)) return finish({ name: hostName(line), transport: /\/sse\/?(\?|$)/.test(line) ? "sse" : "http", url: line });
  const words = shellWords(line);
  if (words[0] === "claude" && words[1] === "mcp") {
    if (words[2] !== "add" && words[2] !== "add-json") throw new Error("Only claude mcp add and add-json lines can be pasted.");
    return fromClaudeAdd(words);
  }
  return fromCommand(words);
}

export function parsePaste(input: string): PasteResult {
  const text = input.replace(/\r\n?/g, "\n").trim();
  if (!text) return { error: "Paste the server's link or setup command." };
  try {
    let servers: PastedServer[];
    if (text.startsWith("{") || text.startsWith("\"")) {
      let parsed: unknown;
      // VS Code and others show the block without its outer braces: `"name": {...}`.
      try { parsed = JSON.parse(text.startsWith("\"") ? `{${text}}` : text); }
      catch { return { error: "This looks like JSON but it isn't valid. Check for a missing comma or brace." }; }
      servers = fromJson(parsed);
    } else {
      const lines = commandLines(text).map(line => line.trim()).filter(line => line && !line.startsWith("#"));
      servers = lines.map(fromLine);
    }
    if (!servers.length) return { error: NOT_RECOGNIZED };
    // Two servers that would get the same name: the later ones get -2, -3.
    const taken = new Set<string>();
    for (const server of servers) {
      let name = server.spec.name, n = 2;
      while (taken.has(name.toLowerCase())) name = `${server.spec.name}-${n++}`;
      taken.add(name.toLowerCase());
      server.spec.name = name;
    }
    return { servers };
  } catch (error) { return { error: (error as Error).message }; }
}

/** "Ready to add imap-mcp (npx -y imap-mcp)" or "Ready to add 3 servers: a, b, c". */
export function pasteSummary(servers: PastedServer[]): string {
  if (servers.length === 1) return `Ready to add ${servers[0]!.spec.name} (${serverWhere(servers[0]!.spec)})`;
  return `Ready to add ${servers.length} servers: ${servers.map(server => server.spec.name).join(", ")}`;
}
