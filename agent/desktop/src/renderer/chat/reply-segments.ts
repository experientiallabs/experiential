import type { RunEvent } from "../../shared.js";

/** What a run shows as its reply: the text, split at messages the person sent mid-turn. */
export type ReplySegment = { kind: "text"; text: string } | { kind: "steer"; text: string; ts: number };

/** The reply's text, split where the user steered the running turn. */
export function replySegments(events: readonly RunEvent[]): ReplySegment[] {
  const segments: ReplySegment[] = [];
  // Text from separate model calls reads as separate paragraphs.
  let boundary = false;
  for (const event of events) {
    if (event.type === "text") {
      const last = segments.at(-1);
      if (last?.kind === "text") last.text += boundary && last.text.trim() ? `\n\n${event.delta}` : event.delta; else segments.push({ kind: "text", text: event.delta });
      boundary = false;
    } else if (event.type === "user_message") segments.push({ kind: "steer", text: event.text, ts: event.ts });
    else if (event.type === "turn") boundary = true;
  }
  return segments.filter((segment) => segment.kind === "steer" || segment.text.trim());
}
