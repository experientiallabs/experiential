import type { RunEvent } from "../../../../shared.js";
import { t } from "../../locales/use-locale.js";

/** How long a running turn may go without its first token before the presence line offers another model. */
export const FIRST_REPLY_MS = 45_000;
const FIRST_SIGNS = new Set<RunEvent["type"]>(["text", "thinking", "tool_start"]);

/**
 * Whether a running turn has waited `limitMs` or longer since its start with no first token (no
 * text, thinking or tool call). False once it ends.
 */
export function waitingForFirstReply(events: readonly RunEvent[], now: number, limitMs = FIRST_REPLY_MS): boolean {
  const start = events.findLastIndex((event) => event.type === "run_start");
  if (start < 0) return false;
  for (const event of events.slice(start + 1)) if (FIRST_SIGNS.has(event.type) || event.type === "run_end") return false;
  return now - events[start]!.ts >= limitMs;
}

/** "Nova hasn't heard back from Model Two yet." */
export function rescueLine(bot: string, model: string): string {
  return t("chatui.rescue.line", { bot, model });
}
