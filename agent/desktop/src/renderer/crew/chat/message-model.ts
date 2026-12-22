import type { RunEvent, Turn } from "../../../shared.js";
import { t } from "../locales/use-locale.js";

/** What a run shows as messages: the user's prompt, and the reply split at messages sent mid-turn. */
export type ReplySegment = { kind: "text"; text: string } | { kind: "steer"; text: string; ts: number };

export function promptOf(turn: Turn): { text: string; attachments: string[]; ts: number | null; model: string } {
  const start = turn.events.find((event): event is Extract<RunEvent, { type: "run_start" }> => event.type === "run_start");
  return { text: start?.prompt ?? "", attachments: start?.attachments ?? [], ts: start?.ts ?? null, model: start?.model ?? "" };
}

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

export function replyText(events: readonly RunEvent[]): string {
  return events.flatMap((event) => event.type === "text" ? [event.delta] : []).join("").trim();
}

/** A user message this long folds to a few lines with "Show full message". */
export function isLong(text: string): boolean {
  return text.length > 600 || text.split("\n").length > 8;
}

/** A reply to an earlier message is sent as a Markdown quote first; split it back out. */
export function quoteOf(text: string): { quote: string | null; body: string } {
  const match = /^((?:> ?[^\n]*\n)+)\n([\s\S]*)$/.exec(text);
  if (!match) return { quote: null, body: text };
  return { quote: match[1]!.split("\n").map((line) => line.replace(/^> ?/, "")).join("\n").trim(), body: match[2]! };
}
/** A passage the person cited in a message, with their optional comment on it. */
export interface Citation { quote: string; comment?: string }
/** The longest comment a citation keeps. */
export const CITATION_COMMENT_LIMIT = 4_000;
const CITED = /^Cited: \u201c(.*)\u201d(?: \(comment: (.*)\))?$/;
const oneLine = (text: string) => text.replace(/\s+/g, " ").trim();

/** A message with its citations first, one line each, in words the model reads as they are. */
export function withCitations(citations: readonly Citation[], body: string): string {
  if (!citations.length) return body;
  const lines = citations.map((entry) => `Cited: \u201c${oneLine(entry.quote)}\u201d${entry.comment?.trim() ? ` (comment: ${oneLine(entry.comment)})` : ""}`);
  return body ? `${lines.join("\n")}\n\n${body}` : lines.join("\n");
}
/** The citations a sent message starts with, and the rest of it. */
export function citationsOf(text: string): { citations: Citation[]; body: string } {
  const lines = text.split("\n");
  const citations: Citation[] = [];
  let at = 0;
  for (; at < lines.length; at++) {
    const match = CITED.exec(lines[at]!);
    if (!match) break;
    citations.push({ quote: match[1]!, ...(match[2] ? { comment: match[2] } : {}) });
  }
  if (!citations.length) return { citations, body: text };
  return { citations, body: lines.slice(at).join("\n").replace(/^\n/, "") };
}

export function withQuote(quote: string, body: string): string {
  const lines = quote.trim().split("\n").slice(0, 6).map((line) => `> ${line}`);
  return `${lines.join("\n")}\n\n${body}`;
}

/** The attachment note the runner adds after the prompt is not part of what the user wrote. */
export function attachmentName(path: string): string {
  return path.split(/[\\/]/).at(-1) ?? path;
}

const timeFormat = new Intl.DateTimeFormat(undefined, { hour: "numeric", minute: "2-digit" });
const fullFormat = new Intl.DateTimeFormat(undefined, { weekday: "long", year: "numeric", month: "long", day: "numeric", hour: "numeric", minute: "2-digit" });
/** A message's full date and time, for its time's hover. */
export function fullTime(ts: number): string { return fullFormat.format(ts); }
const dateFormat = new Intl.DateTimeFormat(undefined, { weekday: "short", month: "short", day: "numeric" });
const yearFormat = new Intl.DateTimeFormat(undefined, { month: "short", day: "numeric", year: "numeric" });

export function sameDay(a: number, b: number): boolean {
  return new Date(a).toDateString() === new Date(b).toDateString();
}
/** "Today 10:24 PM", "Yesterday 9:02 AM", "Mon, Dec 14 3:10 PM", or with the year when it is not this year. */
export function dayLabel(ts: number, now = Date.now()): string {
  const time = timeFormat.format(ts);
  if (sameDay(ts, now)) return t("chatui.day.today", { time });
  if (sameDay(ts, now - 86_400_000)) return t("chatui.day.yesterday", { time });
  const date = new Date(ts).getFullYear() === new Date(now).getFullYear() ? dateFormat.format(ts) : yearFormat.format(ts);
  return t("chatui.day.date", { date, time });
}
export function timeLabel(ts: number): string { return timeFormat.format(ts); }

/** The first event time of a run, for day separators. */
export function turnTime(turn: Turn): number | null {
  return turn.events[0]?.ts ?? null;
}
