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
  | { kind: "settings"; section?: string };

export function isCrewLink(value: unknown): value is string {
  return typeof value === "string" && value.length <= 2048 && value.toLowerCase().startsWith(`${CREW_SCHEME}://`);
}

/**
 * Reads `exp-crew://bot/<id>`, `exp-crew://channel/<id>`, `exp-crew://thread/<conversation>?owner=<id>`
 * and `exp-crew://settings[/<section>]`. Anything else is null.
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
  | { problem: "link.botGone" | "link.channelGone" | "link.threadGone"; fallback?: CrewChat };

export function resolveCrewLink(link: CrewLink, roster: CrewRoster): LinkTarget {
  switch (link.kind) {
    case "settings": return { settings: link.section };
    case "bot": return roster.bots.some((bot) => bot.id === link.id) ? { open: { kind: "bot", id: link.id } } : { problem: "link.botGone" };
    case "channel": return roster.channels.some((channel) => channel.id === link.id) ? { open: { kind: "channel", id: link.id } } : { problem: "link.channelGone" };
    case "thread": {
      const bot = roster.bots.find((entry) => entry.conversationId === link.conversationId);
      const channel = roster.channels.find((entry) => entry.conversationId === link.conversationId);
      const found: CrewChat | null = bot ? { kind: "bot", id: bot.id } : channel ? { kind: "channel", id: channel.id } : null;
      // A link that names its owner is checked strictly: a thread of someone else opens nothing.
      if (found && (!link.owner || link.owner === found.id)) return { open: found };
      const owner = link.owner ? roster.bots.find((entry) => entry.id === link.owner) ?? roster.channels.find((entry) => entry.id === link.owner) : undefined;
      return owner ? { problem: "link.threadGone", fallback: { kind: "leadId" in owner ? "channel" : "bot", id: owner.id } } : { problem: "link.threadGone" };
    }
  }
}
