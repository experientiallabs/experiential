/**
 * What a sidebar row says about a conversation between visits (the `rows` feature): its last line
 * (the bot's reply, or the person's message while nothing came back) with its time, and whether a
 * reply came in that the person has not opened. Types shared by the host module and the renderer.
 */

export const ROWS_FEATURE = "rows";
/** A row's last line keeps at most this many characters. */
export const ROW_LINE_CHARS = 140;

export interface RowLine {
  /** Who wrote the line: the bot (its reply) or the person ("You: ..."). */
  from: "bot" | "you";
  text: string;
  /** When the turn the line comes from started (epoch ms). */
  at: number;
  /** A reply came in that the person has not opened in this conversation. */
  unread: boolean;
}

export interface RowsApi {
  /** Every known conversation's last line, by conversation id. */
  lines(): Promise<Record<string, RowLine>>;
  /** The person opened these conversations (or marked them read): their replies are read. */
  read(conversationIds: string[]): Promise<void>;
}

/** One line of text for a row: whitespace collapsed, cut to `ROW_LINE_CHARS`. */
export function rowText(text: string): string {
  const line = text.replace(/\s+/g, " ").trim();
  return line.length > ROW_LINE_CHARS ? `${line.slice(0, ROW_LINE_CHARS - 1)}…` : line;
}
