import type { ConnectorSelection } from "../../shared.js";
import { withoutOutbound } from "../connector-session.js";
import type { ConnectorSession } from "../connector-tools.js";
import type { LocalAppServer } from "./local-apps-serve.js";

/**
 * Connector apps in chat: a connector tool that names an app UI resource (`ui://...`) shows that
 * app in the transcript, for connectors whose "Show its apps in chat" switch is on. The resource is
 * read once per tool and conversation, then served from memory on its own origin.
 */

export interface ChatAppSources {
  /** Opens the sessions of a conversation's chosen connectors (the same ones its runs use). */
  sessions(selected: ConnectorSelection[], signal: AbortSignal): Promise<ConnectorSession[]>;
  /** Whether the user switched on "Show its apps in chat" for this connector. */
  showsApps(connectorId: string): Promise<boolean>;
}

export interface ChatApp { url: string; host: string; tool: string }

const MAX_HTML = 2 * 1024 * 1024;
let sources: ChatAppSources | null = null;
/** The app wires its connectors in once (`main/index.ts`); tests pass their own. */
export function configureChatApps(value: ChatAppSources | null): void { sources = value; }

/** The prefix a connector session puts on every tool name, from one of its tool names. */
const namespaceOf = (tool: string) => tool.slice(0, tool.lastIndexOf("__") + 2);

export class ChatApps {
  private readonly found = new Map<string, Promise<ChatApp | null>>();
  private readonly owners = new Map<string, { conversationId: string; selection: ConnectorSelection; tool: string }>();
  constructor(private readonly server: LocalAppServer, private readonly connectors: (conversationId: string) => ConnectorSelection[]) {}

  /** The app of one connector tool in a conversation, or null when it has none (or its switch is off). */
  find(conversationId: string, tool: string): Promise<ChatApp | null> {
    if (!tool.startsWith("mcp__")) return Promise.resolve(null);
    const key = `${conversationId}\n${tool}`;
    let lookup = this.found.get(key);
    if (!lookup) {
      lookup = this.read(conversationId, tool);
      this.found.set(key, lookup);
      // A failed read is tried again next time the card shows.
      lookup.catch(() => this.found.delete(key));
    }
    return lookup;
  }

  private async read(conversationId: string, tool: string): Promise<ChatApp | null> {
    if (!sources) return null;
    const current = sources;
    const chosen = [];
    for (const selection of this.connectors(conversationId)) if (await current.showsApps(selection.id)) chosen.push(selection);
    if (!chosen.length) return null;
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(new Error("The connector took too long to send its app.")), 30_000);
    try {
      for (const selection of chosen) {
        const [session] = await current.sessions([selection], controller.signal);
        if (!session) continue;
        try {
          const uri = session.tools.some((entry) => entry.name === tool) ? session.appResource?.(tool) : undefined;
          if (!uri || !session.readResource) continue;
          const html = await session.readResource(uri, controller.signal);
          if (html.length > MAX_HTML) throw new Error("This connector's app is too large to show.");
          const host = this.server.resourceHost({ html, uri });
          this.owners.set(host, { conversationId, selection, tool });
          return { url: `crew-app://${host}/index.html`, host, tool };
        } finally { await session.close().catch(() => {}); }
      }
      return null;
    } finally { clearTimeout(timer); }
  }

  /**
   * A tool call an app makes on its own server. Only tools the server marks read-only run; anything
   * that could change data is for the bot to do, with the user's approval.
   */
  async call(host: string, name: unknown, args: unknown): Promise<string> {
    const owner = this.owners.get(host);
    if (!owner || !sources) throw new Error("This app is no longer connected. Open the chat again.");
    if (typeof name !== "string" || !name || name.length > 128) throw new Error("Name the tool to call.");
    if (args !== undefined && (!args || typeof args !== "object" || Array.isArray(args))) throw new Error("Tool arguments must be an object.");
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(new Error("The tool took too long.")), 60_000);
    try {
      const [session] = await sources.sessions([owner.selection], controller.signal);
      if (!session) throw new Error("This connector could not be reached. Check Settings, Connectors.");
      try {
        const full = namespaceOf(owner.tool) + name.replace(/[^A-Za-z0-9_]/g, "_");
        const tool = session.tools.find((entry) => entry.name === full);
        if (!tool) throw new Error(`${name} is not one of this connector's tools.`);
        if (!tool.readOnly) throw new Error(`${name} can change data, so only the bot may call it, with your approval.`);
        const result = await session.call(full, (args ?? {}) as Record<string, unknown>, controller.signal, withoutOutbound);
        return typeof result === "string" ? result : result.text;
      } finally { await session.close().catch(() => {}); }
    } finally { clearTimeout(timer); }
  }
}
