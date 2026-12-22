import type { CrewChat, CrewRoster } from "../../../shared.js";

/** Crew's URL scheme. Links open a chat or a settings page; they never send, stop or create anything. */
export const CREW_SCHEME = "exp-crew";
const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
const SECTION = /^[a-z][a-z0-9-]{0,40}$/;

export type CrewLink =
  | { kind: "bot"; id: string }
  | { kind: "channel"; id: string }
  /** One conversation, with the bot or channel that owns it when the link names one. */
  | { kind: "thread"; conversationId: string; owner?: string }
  | { kind: "settings"; section?: string }
  /** A Crew file or template to review before anything is added (E-070); `refused` when the address is not allowed. */
  | { kind: "install"; url: string } | { kind: "install"; template: string } | { kind: "install"; refused: true }
  /** A saved local app (E-071). */
  | { kind: "app"; id: string };

/** How long an install address may be, and which names a template id may have. */
const MAX_INSTALL_URL = 2000;
const TEMPLATE_ID = /^[a-z0-9][a-z0-9-]{0,63}$/i;
const APP_ID = /^[0-9a-f]{16}$/;

/**
 * An install address Crew may fetch: https on the default port, no user name or password, and a
 * public host name (no IP address, no localhost or local-network names). Null otherwise.
 */
export function checkedInstallUrl(value: string): string | null {
  if (value.length > MAX_INSTALL_URL) return null;
  let url: URL;
  try { url = new URL(value); } catch { return null; }
  if (url.protocol !== "https:" || url.username || url.password || (url.port && url.port !== "443")) return null;
  const host = url.hostname.toLowerCase();
  if (!host.includes(".") || host.startsWith("[") || /^[0-9.]+$/.test(host) || /^0x/i.test(host)) return null;
  if (/(^|\.)(localhost|local|internal|lan|home|arpa)$/.test(host)) return null;
  url.hash = "";
  return url.href;
}

export function isCrewLink(value: unknown): value is string {
  return typeof value === "string" && value.length <= 2048 && value.toLowerCase().startsWith(`${CREW_SCHEME}://`);
}

/**
 * Reads `exp-crew://bot/<id>`, `exp-crew://channel/<id>`, `exp-crew://thread/<conversation>?owner=<id>`,
 * `exp-crew://settings[/<section>]`, `exp-crew://install?url=<https address>` (or `?template=<id>`) and
 * `exp-crew://app/<id>`. Anything else is null.
 */
export function parseCrewLink(value: string): CrewLink | null {
  if (!isCrewLink(value)) return null;
  let url: URL;
  try { url = new URL(value); } catch { return null; }
  const parts = [url.hostname, ...url.pathname.split("/")].filter(Boolean).map((part) => decodeURIComponent(part));
  const [kind, id, extra] = parts;
  if (extra !== undefined) return null;
  switch (kind) {
    case "bot": case "channel": return id && UUID.test(id) ? { kind, id: id.toLowerCase() } : null;
    case "thread": {
      if (!id || !UUID.test(id)) return null;
      const owner = url.searchParams.get("owner") ?? url.searchParams.get("bot");
      if (owner !== null && !UUID.test(owner)) return null;
      return { kind: "thread", conversationId: id.toLowerCase(), ...(owner ? { owner: owner.toLowerCase() } : {}) };
    }
    case "settings": return id === undefined ? { kind: "settings" } : SECTION.test(id) ? { kind: "settings", section: id } : null;
    case "install": {
      if (id !== undefined) return null;
      const keys = [...url.searchParams.keys()];
      if (keys.length !== 1) return { kind: "install", refused: true };
      const address = url.searchParams.get("url"), template = url.searchParams.get("template");
      if (address !== null) { const checked = checkedInstallUrl(address); return checked ? { kind: "install", url: checked } : { kind: "install", refused: true }; }
      if (template !== null && TEMPLATE_ID.test(template)) return { kind: "install", template };
      return { kind: "install", refused: true };
    }
    case "app": return id && APP_ID.test(id.toLowerCase()) ? { kind: "app", id: id.toLowerCase() } : null;
    default: return null;
  }
}

/** The link that opens a bot's or channel's chat. */
export function linkFor(chat: CrewChat): string {
  return `${CREW_SCHEME}://${chat.kind}/${chat.id}`;
}
export function threadLinkFor(chat: CrewChat, conversationId: string): string {
  return `${CREW_SCHEME}://thread/${conversationId}?owner=${chat.id}`;
}

/** What a link opens, or why it opens nothing (a message key). */
export type LinkTarget =
  | { open: CrewChat }
  | { settings: string | undefined }
  /** Opens the import review in the window; nothing is added until the person confirms there. */
  | { install: { url: string } | { template: string } }
  | { app: string }
  | { problem: "link.botGone" | "link.channelGone" | "link.threadGone" | "link.installRefused"; fallback?: CrewChat };

/** The chat a conversation belongs to from the roster alone: a bot's or channel's main conversation, or a bot's thread. */
export function rosterChatFor(roster: CrewRoster, conversationId: string): CrewChat | null {
  const bot = roster.bots.find((entry) => entry.conversationId === conversationId);
  if (bot) return { kind: "bot", id: bot.id };
  const owner = roster.bots.find((entry) => entry.threads.includes(conversationId));
  if (owner) return { kind: "bot", id: owner.id, thread: conversationId };
  const channel = roster.channels.find((entry) => entry.conversationId === conversationId);
  return channel ? { kind: "channel", id: channel.id } : null;
}

/**
 * What a link opens. `chatFor` names a conversation's chat, threads included (the app's own lookup,
 * which also knows a channel's threads); without it the roster alone is read.
 */
export function resolveCrewLink(link: CrewLink, roster: CrewRoster, chatFor: (conversationId: string) => CrewChat | null = (id) => rosterChatFor(roster, id)): LinkTarget {
  switch (link.kind) {
    case "settings": return { settings: link.section };
    case "install": return "refused" in link ? { problem: "link.installRefused" } : { install: "url" in link ? { url: link.url } : { template: link.template } };
    case "app": return { app: link.id };
    case "bot": return roster.bots.some((bot) => bot.id === link.id) ? { open: { kind: "bot", id: link.id } } : { problem: "link.botGone" };
    case "channel": return roster.channels.some((channel) => channel.id === link.id) ? { open: { kind: "channel", id: link.id } } : { problem: "link.channelGone" };
    case "thread": {
      // A bot's or channel's thread opens that thread, never only its owner (E-066).
      const found = chatFor(link.conversationId);
      // A link that names its owner is checked strictly: a thread of someone else opens nothing.
      if (found && (!link.owner || link.owner === found.id)) return { open: found };
      const owner = link.owner ? roster.bots.find((entry) => entry.id === link.owner) ?? roster.channels.find((entry) => entry.id === link.owner) : undefined;
      return owner ? { problem: "link.threadGone", fallback: { kind: "leadId" in owner ? "channel" : "bot", id: owner.id } } : { problem: "link.threadGone" };
    }
  }
}
