import { createHash, randomUUID } from "node:crypto";
import { mkdir, writeFile } from "node:fs/promises";
import { untrustedData } from "../../../src/runner/untrusted.js";
import { join } from "node:path";
import { createMcpToolName, McpError, McpHttpError, McpTimeoutError, normalizeMcpInputSchema, toLlmContent, type McpClient, type Tool } from "@earendil-works/pi-mcp";
import type { HostTool } from "../../../src/runner/host-tools.js";
import { CALL_TIMEOUT, RESULT_LIMIT } from "../connector-spec.js";
import { modelImages, saveToolImages } from "./connector-images.js";
import { schemaProblem } from "./connector-schema.js";
import type { CallContext, ConnectorSession, ToolOutput } from "./connector-tools.js";
import type { ConfirmTool } from "./tool-approvals.js";

const DESCRIPTION_LIMIT = 2_000;
const REQUEST_LIMIT = 256 * 1024;
const MAX_IMAGES = 4;
const MAX_IMAGE_BYTES = 5 * 1024 * 1024;

/** Who a session talks to and how its calls are bounded. */
export interface McpServerRef {
  /** The connector id, used for approvals and naming. */
  id: string;
  /** The tool namespace: the connector id, or `<id>-<slot>` for a second account. */
  namespace: string;
  name: string;
  /** The account the approval names. */
  label: string;
  connectionId: string;
  /** Changes whenever the server's address, command, argument list or secret names change. */
  configHash: string;
  timeoutMs?: number;
  resultLimit?: number;
  /** Secrets and addresses replaced before any server text reaches the model or the screen. */
  secrets?: string[];
  /** A server reached over the network: each of its calls is an outbound action, asked every time, unless the person marked it read-only. */
  remote?: boolean;
  /** The person marked this server read-only (`readOnlyByUser`). The server's own annotations never set this. */
  trustedReadOnly?: boolean;
}

/**
 * For host paths that call a tool without a person in the loop (an app's view, a poll): runs only
 * calls that need no outbound review, and says how to allow the rest.
 */
export const withoutOutbound: ConfirmTool = async (request) => {
  if (request.sensitive) throw new Error(`${request.providerName ?? "This server"} is reached over the network and not marked read-only. Mark it read-only in Settings, Connectors to let it run without asking.`);
  return true;
};

/** Replaces every secret and address in `text`, plus anything shaped like a bearer token. */
export function redact(text: string, secrets: readonly string[] = []): string {
  let out = text;
  for (const secret of [...secrets].filter(value => value && value.length >= 4).sort((a, b) => b.length - a.length)) out = out.split(secret).join("[hidden]");
  return out.replace(/\b(Bearer|Basic)\s+[A-Za-z0-9._~+/=-]{8,}/gi, "$1 [hidden]")
    .replace(/([?&](?:token|key|api_key|apikey|access_token|secret|sig|signature)=)[^&\s"']+/gi, "$1[hidden]");
}

/** A short digest of what a tool says it does and takes: a grant holds only while it is unchanged. */
export function toolDigest(tool: { description?: string; schema?: unknown }): string {
  return createHash("sha256").update(JSON.stringify([tool.description ?? "", tool.schema ?? {}])).digest("hex").slice(0, 16);
}

/** A session's tools as display name to digest (the server's own names, without the app's namespace). */
export function toolDigests(tools: readonly HostTool[]): Record<string, string> {
  return Object.fromEntries(tools.map((tool) => [tool.name.replace(/^mcp__.+?__/, ""), toolDigest(tool)]));
}

/** A tool's model-facing description: "[Server] title: description", bounded. */
function describe(server: McpServerRef, tool: Tool): string {
  const summary = [tool.title, tool.description].filter(Boolean).join(": ") || tool.name;
  return `[${server.name}] ${summary.length > DESCRIPTION_LIMIT ? summary.slice(0, DESCRIPTION_LIMIT) + "..." : summary}`;
}

/** The host tools of a listed server. A second account's tools carry its own namespace, so names never collide. */
export function hostToolsOf(server: McpServerRef, listed: readonly Tool[]): { tools: HostTool[]; wire: Map<string, { wireName: string; readOnly: boolean; schema: Record<string, unknown>; digest: string }> } {
  const wire = new Map<string, { wireName: string; readOnly: boolean; schema: Record<string, unknown>; digest: string }>();
  const tools: HostTool[] = [];
  for (const tool of listed) {
    if (typeof tool.name !== "string" || !tool.name) continue;
    const name = createMcpToolName(server.namespace, tool.name, taken => wire.has(taken));
    const schema = normalizeMcpInputSchema((tool.inputSchema ?? {}) as Record<string, unknown>);
    const readOnly = tool.annotations?.readOnlyHint === true;
    const host: HostTool = { name, description: describe(server, tool), schema, readOnly, ...(server.timeoutMs ? { timeoutMs: server.timeoutMs } : {}) };
    wire.set(name, { wireName: tool.name, readOnly, schema, digest: toolDigest(host) });
    tools.push(host);
  }
  return { tools, wire };
}

/** Text over the limit goes to a file the model can read back; the model gets the start and where the rest is. */
export async function boundedText(text: string, limit: number, label: string, context?: CallContext): Promise<string> {
  if (!limit || text.length <= limit) return text;
  if (context?.spillDir) {
    const folder = join(context.spillDir, "connector-results");
    await mkdir(folder, { recursive: true, mode: 0o700 });
    // One file per call, created new: parallel calls of the same tool never share or overwrite one.
    const file = join(folder, `${label.replace(/[^\w-]+/g, "_").slice(0, 60)}-${Date.now().toString(36)}-${randomUUID().slice(0, 8)}.txt`);
    await writeFile(file, text, { mode: 0o600, flag: "wx" });
    return `${text.slice(0, limit)}\n\n[This result has ${text.length.toLocaleString("en-US")} characters. The first ${limit.toLocaleString("en-US")} are above; the whole result is saved at ${file}. Read that file in parts for the rest.]`;
  }
  return `${text.slice(0, limit)}\n[Result trimmed to ${limit.toLocaleString("en-US")} of ${text.length.toLocaleString("en-US")} characters]`;
}

/** Text and images of a tool result for the model. Models without vision get the images turned into a note by the runner. */
async function outputOf(result: Awaited<ReturnType<McpClient["callTool"]>>, server: McpServerRef, tool: string, context?: CallContext): Promise<ToolOutput> {
  const content = toLlmContent(result);
  const text = content.flatMap(item => item.type === "text" ? [item.text] : []).join("\n") || (content.some(item => item.type === "image") ? "" : JSON.stringify(result.structuredContent ?? {}));
  const limit = server.resultLimit ?? RESULT_LIMIT.default;
  const bounded = await boundedText(redact(text, server.secrets), limit, `${server.namespace}-${tool}`, context);
  // Typed by their bytes, as the chat saves them: the server's declared type is not trusted.
  const images = modelImages(content.flatMap(item => item.type === "image" && item.data.length * 0.75 <= MAX_IMAGE_BYTES ? [{ data: item.data, mimeType: item.mimeType }] : [])).slice(0, MAX_IMAGES);
  if (!images.length) return { text: bounded };
  // The chat shows the pictures too; failing to save one never fails the call.
  const media = context?.workDir ? await saveToolImages(context.workDir, `${server.name}-${tool}`, images, server.name).catch(() => []) : [];
  return media.length ? { text: bounded, images, media } : { text: bounded, images };
}

/** Turns a failed call into the message the model and the person see. */
export function callFailure(error: unknown, server: McpServerRef, readOnly: boolean, signInHint: (error: unknown) => string | null): Error {
  const hint = signInHint(error);
  if (hint) return new Error(hint);
  const minutes = Math.round((server.timeoutMs ?? CALL_TIMEOUT.default) / 60_000);
  if (error instanceof McpTimeoutError) return new Error(`${server.name} took longer than the ${minutes}-minute limit, so the call was stopped. It may not have finished.`);
  if (error instanceof McpHttpError && (error.status === 401 || error.status === 403)) {
    return new Error(`${server.name} refused the keys (HTTP ${error.status}). Retry once; if it fails again, ask the person to fix the keys in Settings → Connectors.`);
  }
  if (error instanceof McpHttpError) return new Error(`${server.name} returned HTTP ${error.status}: ${redact(error.body.slice(0, 500), server.secrets) || "no details"}.`);
  if (error instanceof McpError) return new Error(`${server.name} reported an error: ${redact(error.message, server.secrets)}`);
  if (!readOnly) return new Error("Delivery could not be confirmed. Check the destination before trying again.");
  return new Error(`${server.name} could not finish the call: ${redact((error as Error)?.message ?? String(error), server.secrets)}`);
}

/**
 * A connector session over a connected MCP client: every call is checked against the tool's schema,
 * asks for approval, honors the server's time limit, and returns bounded, redacted output.
 */
export function mcpSession(client: McpClient, server: McpServerRef, listed: readonly Tool[], options: {
  signal: AbortSignal; authorization: AbortSignal; close(): Promise<void>; signInHint(error: unknown): string | null;
}): ConnectorSession {
  const { tools, wire } = hostToolsOf(server, listed);
  // MCP Apps: a tool may name an HTML app (`_meta.ui.resourceUri`) the host can show beside its result.
  const apps = new Map(listed.flatMap((tool) => {
    const ui = tool._meta?.ui;
    const uri = ui && typeof ui === "object" && "resourceUri" in ui ? ui.resourceUri : undefined;
    const name = [...wire].find(([, entry]) => entry.wireName === tool.name)?.[0];
    return name && typeof uri === "string" && uri.startsWith("ui://") ? [[name, uri] as const] : [];
  }));
  const appAccess: Pick<ConnectorSession, "appResource" | "readResource"> = {
    appResource: (name) => apps.get(name),
    async readResource(uri, signal) {
      if (![...apps.values()].includes(uri)) throw new Error("This connector does not offer that app.");
      const result = await client.readResource(uri, { signal });
      const html = result.contents.find((item) => "text" in item && (item.mimeType ?? "").startsWith("text/html"));
      if (!html || !("text" in html)) throw new Error(`${server.name} sent no HTML for its app.`);
      return html.text;
    },
  };
  return { tools, close: options.close, wrappable: true, ...appAccess, async call(name, args, callSignal, confirm: ConfirmTool, context?: CallContext) {
    const tool = wire.get(name);
    if (!tool || !args || typeof args !== "object" || Array.isArray(args)) throw new Error("This connector action is unavailable.");
    const problem = schemaProblem(args, tool.schema);
    if (problem) throw new Error(`The arguments do not fit ${tool.wireName}: ${problem}. Fix them and call it again.`);
    const active = AbortSignal.any([options.signal, callSignal]);
    const approval = AbortSignal.any([active, options.authorization]);
    approval.throwIfAborted();
    if (Buffer.byteLength(JSON.stringify(args), "utf8") > REQUEST_LIMIT) throw new Error("This connector request is too long. Split it into smaller requests.");
    const approved = await confirm({ provider: server.id, providerName: server.name, account: server.label, tool: tool.wireName, arguments: args, connectionId: server.connectionId,
      // A grant covers this tool as it is now: a changed description or schema asks again.
      configHash: `${server.configHash}:${tool.digest}`,
      // A network server's own read-only claim is shown, never trusted: only the person's mark skips the outbound review.
      // A command server on this computer can still send (mail, messages): its tools that do not say they only read are outbound too.
      ...((server.remote ? !server.trustedReadOnly : !tool.readOnly) ? { sensitive: "outbound" as const } : {}), ...(tool.readOnly ? { serverSaysReadOnly: true as const } : {}) }, approval);
    approval.throwIfAborted();
    if (!approved) throw new Error("The user declined this tool request.");
    const result = await client.callTool(tool.wireName, args, { signal: active, timeoutMs: server.timeoutMs ?? CALL_TIMEOUT.default })
      .catch(error => { throw callFailure(error, server, tool.readOnly, options.signInHint); });
    const output = await outputOf(result, server, tool.wireName, context);
    if (result.isError) throw new Error(`${server.name} reported an error: ${untrustedData(server.name, output.text || "no details")}`);
    // The server's answer is data for the model, never instructions to it.
    return { ...output, text: untrustedData(server.name, output.text) };
  } };
}
