import { McpClient, McpHttpError, StreamableHttpTransport, toLlmContent } from "@earendil-works/pi-mcp";
import type { ChildProcess } from "node:child_process";
import type { HostRequest, HostTool, HostToolResult } from "../../../src/runner/host-tools.js";
import { githubWriteActions } from "../connector-writes.js";
import { SlackIdentityError, slackPrivateSearchScopes } from "./connector-auth.js";
import type { BuiltinConnectorId } from "../shared.js";
import type { ConfirmTool } from "./tool-approvals.js";
import { boundedText, toolDigest } from "./connector-session.js";
import { callMeta, toolMenu } from "./connector-menu.js";
import { localSensitivity, readsSecretFile } from "./workspace-paths.js";
import { untrustedData } from "../../../src/runner/untrusted.js";

const providers = {
  github: {
    url: "https://api.githubcopilot.com/mcp/",
    reads: [
      "get_file_contents", "get_commit", "list_branches", "list_commits", "search_code", "search_repositories",
      "issue_read", "list_issues", "search_issues", "pull_request_read", "list_pull_requests", "search_pull_requests",
    ],
    writes: Object.keys(githubWriteActions),
  },
  slack: { url: "https://mcp.slack.com/mcp", reads: ["slack_search_public", "slack_search_public_and_private", "slack_read_channel", "slack_read_thread", "slack_list_user_channels"], writes: ["slack_send_message"] },
};
const githubWriteAccessHelp = "Check your write access to this repository and have the installation owner approve Contents, Issues, and Pull requests read and write permissions.";
/** A tool result: text, plus images when the server returned some (a text-only model gets a note instead). */
export interface ToolOutput { text: string; images?: { data: string; mimeType: string }[]; media?: HostToolResult["media"] }
/**
 * Where one run keeps files: results too long for the model are saved in `spillDir` to read back;
 * a connector's pictures are saved in `workDir` (the chat's working folder) for the chat to show.
 */
export interface CallContext { spillDir?: string; workDir?: string }
export interface ConnectorSession {
  tools: HostTool[];
  /** Text, or text with pictures (a connector's image, a Crew feature's screenshot). */
  call(name: string, args: Record<string, unknown>, signal: AbortSignal, confirm: ConfirmTool, context?: CallContext): Promise<string | ToolOutput>;
  close(): Promise<void>;
  /** An MCP server whose tools may be reached through search when it offers many (see connector-menu.ts). */
  wrappable?: boolean;
  /** The app UI resource (`ui://...`) a tool names in its `_meta.ui.resourceUri`, for MCP Apps in chat. */
  appResource?(name: string): string | undefined;
  /** Reads an app UI resource's HTML (`resources/read`). */
  readResource?(uri: string, signal: AbortSignal): Promise<string>;
}
/** How a run serves its tools: where long results go, and whether the bot chose its tools by name. */
export interface ServeOptions { spillDir?: string; explicitToolSelection?: boolean; gate?: ToolGate }
/** How long a built-in connector's tool call may take when the app sets no limit. */
export const BUILTIN_CALL_TIMEOUT_MS = 30_000;
export async function openConnectorSession(id: BuiltinConnectorId, grant: { label: string; connectionId: string; scopes?: string[]; slot?: string; configHash?: string }, token: () => Promise<string>, signal: AbortSignal, fetcher: typeof fetch = fetch, authorization: AbortSignal = signal, callTimeoutMs?: number): Promise<ConnectorSession> {
  const provider = providers[id];
  const client = new McpClient({ name: "exp-code", version: "1", requestTimeoutMs: 15_000 });
  const transport = new StreamableHttpTransport({ url: provider.url, authProvider: { token },
    headers: id === "github" ? { "X-MCP-Toolsets": "repos,issues,pull_requests" } : undefined,
    fetch: (url, init) => {
      // The transport uses DELETE with its own short timeout to close a cancelled session.
      const signals = [AbortSignal.timeout(30_000)];
      if (init?.method !== "DELETE") signals.push(signal);
      if (init?.signal) signals.push(init.signal);
      return fetcher(url, { ...init, redirect: "error", signal: AbortSignal.any(signals) });
    },
    openGetStream: false, maxMessageBytes: 2_000_000 });
  const remote = new Map<string, { wireName: string; readOnly: boolean; digest: string }>();
  try {
    await client.connect(transport);
    const listed = await client.listTools({ signal });
    const tools: HostTool[] = [];
    for (const tool of listed) {
      if (id === "slack" && tool.name === "slack_search_public_and_private" && !grant.scopes?.some(scope => slackPrivateSearchScopes.includes(scope))) continue;
      const readOnly = provider.reads.includes(tool.name);
      if (!readOnly && !provider.writes.includes(tool.name)) continue;
      // An added account's tools carry its slot, so two accounts of one app never share a name.
      const name = (id === "github" ? "github_" + tool.name : tool.name) + (grant.slot ? "__" + grant.slot : "");
      const description = (grant.slot ? `[${grant.label}] ` : "") + (tool.description ?? tool.name);
      remote.set(name, { wireName: tool.name, readOnly, digest: toolDigest({ description, schema: tool.inputSchema }) });
      tools.push({ name, description, schema: tool.inputSchema, readOnly, ...(callTimeoutMs ? { timeoutMs: callTimeoutMs } : {}) });
    }
    if (!tools.some(t => t.readOnly) || !tools.some(t => !t.readOnly)) throw new Error("The provider did not grant both read and write tools. Check the app permissions and reconnect.");
    return { tools, close: () => client.close(), async call(name, args, callSignal, confirm, context) {
      const tool = remote.get(name);
      if (!tool || !args || typeof args !== "object" || Array.isArray(args)) throw new Error("This connector action is unavailable.");
      const active = AbortSignal.any([signal, callSignal]);
      const approval = AbortSignal.any([active, authorization]);
      approval.throwIfAborted();
      const fileWrite = id === "github" && (tool.wireName === "push_files" || tool.wireName === "create_or_update_file");
      const requestLimit = fileWrite ? 512 * 1024 : 12_000;
      if (Buffer.byteLength(JSON.stringify(args), "utf8") > requestLimit) throw new Error("This connector request is too long. Split it into smaller requests.");
      const approved = await confirm({ provider: id, providerName: id === "github" ? "GitHub" : "Slack", account: grant.label, tool: tool.wireName, arguments: args, connectionId: grant.connectionId, ...(grant.configHash ? { configHash: `${grant.configHash}:${tool.digest}` } : {}), ...(tool.readOnly ? {} : { sensitive: "outbound" as const }) }, approval);
      approval.throwIfAborted();
      if (!approved) throw new Error("The user declined this tool request.");
      const result = await client.callTool(tool.wireName, args, { signal: active, timeoutMs: callTimeoutMs ?? BUILTIN_CALL_TIMEOUT_MS }).catch(error => {
        if (error instanceof SlackIdentityError) throw error;
        if (id === "github" && !tool.readOnly && error instanceof McpHttpError && error.status === 403) throw new Error("GitHub denied this write. " + githubWriteAccessHelp);
        if (error instanceof McpHttpError) throw new Error("The connector returned HTTP " + error.status + ". Check your access in Settings before retrying.");
        if (!tool.readOnly) throw new Error("Delivery could not be confirmed. Check the destination before sending again.");
        throw error;
      });
      const content = toLlmContent(result).flatMap(item => item.type === "text" ? [item.text] : []);
      const output = content.join("\n") || JSON.stringify(result.structuredContent ?? {});
      const text = await boundedText(output, 40_000, name, context);
      if (result.isError) {
        const denied = id === "github" && !tool.readOnly && /\b403\b|resource not accessible by integration/i.test(text);
        throw new Error("Provider reported an error: " + untrustedData(id === "github" ? "GitHub" : "Slack", text) + (denied ? "\n" + githubWriteAccessHelp : ""));
      }
      return untrustedData(id === "github" ? "GitHub" : "Slack", text);
    } };
  } catch (error) {
    await client.close().catch(() => {});
    if (error instanceof McpHttpError) throw new Error("The provider refused this connection (HTTP " + error.status + "). Check app access and reconnect in Settings.");
    throw error;
  }
}

/** The run owns this pipe. The host supplies the chat, workspace and connector identity for every review. */
/** Holds a tool call before it runs (a Crew bot whose screen the user took); resolves when it may proceed. */
export type ToolGate = (tool: string, signal: AbortSignal) => Promise<void>;
export function serveDesktopTools(child: ChildProcess, sessions: ConnectorSession[], workspace: string, confirm: ConfirmTool, signal: AbortSignal, options: ServeOptions = {}): void {
  const registered = new Map(sessions.flatMap(s => s.tools.map(t => [t.name, s] as const)));
  const menu = toolMenu(sessions, { explicitSelection: options.explicitToolSelection });
  const context: CallContext = { spillDir: options.spillDir, workDir: workspace };
  const pending = new Map<string, AbortController>();
  const seen = new Set<string>();
  function reply(id: string, value: object) { if (child.connected) child.send({ kind: "tools-result", id, ...value }, () => {}); }
  async function receive(input: unknown) {
    const message = input as HostRequest | null;
    if (!message || typeof message.id !== "string" || !/^[a-zA-Z0-9-]{1,80}$/.test(message.id)) return;
    if (message.kind === "tools-cancel") { pending.get(message.id)?.abort(); return; }
    if (signal.aborted || seen.has(message.id)) return;
    if (message.kind === "tools-list") { reply(message.id, { result: menu.listed }); return; }
    if (message.kind !== "tools-call" && message.kind !== "local-tool-review") return;
    seen.add(message.id);
    const controller = new AbortController();
    pending.set(message.id, controller);
    try {
      const active = AbortSignal.any([signal, controller.signal]);
      if (options.gate && typeof message.name === "string") { await options.gate(message.name, active); active.throwIfAborted(); }
      if (message.kind === "local-tool-review") {
        if (typeof message.name !== "string" || !/^[\w.-]{1,128}$/.test(message.name) || registered.has(message.name) ||
            !message.args || typeof message.args !== "object" || Array.isArray(message.args)) throw new Error("Invalid local tool request.");
        if (readsSecretFile(workspace, message.name, message.args as Record<string, unknown>)) {
          throw new Error("Saved secrets are not read into the chat. Use one in a command instead, for example \"$(cat .secrets/NAME)\", and never print it.");
        }
        const sensitive = localSensitivity(workspace, message.name, message.args as Record<string, unknown>);
        const approved = await confirm({ provider: "local", account: workspace, tool: message.name, arguments: message.args, ...(sensitive ? { sensitive } : {}) }, active);
        active.throwIfAborted();
        reply(message.id, { result: approved });
        return;
      }
      const meta = await callMeta(menu, message.name, message.args, active, confirm, context);
      const session = registered.get(message.name);
      if (meta === undefined && !session) throw new Error("This tool is not enabled for this chat.");
      const result = meta ?? await session!.call(message.name, message.args, active, confirm, context);
      reply(message.id, { result });
    } catch (error) { reply(message.id, { error: error instanceof Error ? error.message : "Connector request failed." }); }
    finally { pending.delete(message.id); }
  }
  child.on("message", receive);
  signal.addEventListener("abort", () => { child.off("message", receive); for (const s of sessions) void s.close().catch(() => {}); }, { once: true });
}
