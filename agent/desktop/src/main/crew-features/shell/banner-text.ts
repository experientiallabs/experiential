import { plainText } from "../../../renderer/crew/plain-text.js";

/**
 * A reply as a banner's body: its first paragraph in plain words (no code, no markdown marks), so a
 * reply ending in a code block or a list still reads as what the bot said first.
 */
export function bannerText(reply: string, limit = 240): string {
  const prose = reply.replace(/\r\n?/g, "\n").replace(/^\s*(```|~~~)[^\n]*\n[\s\S]*?(?:\n\s*\1[^\n]*|$)/gm, "");
  const first = plainText(prose).split(/\n\s*\n/).map((part) => part.replace(/\s*\n\s*/g, " ").trim()).find(Boolean) ?? "";
  return first.length > limit ? `${first.slice(0, limit - 1).trimEnd()}…` : first;
}

/** Tools that put a card in the chat and wait for the person: each says so as a needs-you notice. */
export const WAITING_CARD_TOOLS: Readonly<Record<string, string>> = {
  request_login: "why", request_secret: "why", request_sign_in: "why", browser_request_sign_in: "reason", message_person: "message",
};

/** What a waiting card asks, as one line for its notice. */
export function cardAsk(tool: string, args: Record<string, unknown>): string | null {
  const field = WAITING_CARD_TOOLS[tool];
  if (!field) return null;
  const value = args[field];
  return typeof value === "string" ? bannerText(value) : "";
}
