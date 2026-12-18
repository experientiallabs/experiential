/**
 * A clip's price quote, read back from the video tool's answer line (`src/media/video.ts`): the tool
 * writes it in English for the model, the chat shows it in the window's language with the model's
 * display name. Null when the line is not a quote this reader knows.
 */
export type ClipQuote =
  | { kind: "priced"; credits: number; seconds: number; size: string; model: string; overBudget: number | null }
  | { kind: "unpriced"; seconds: number; size: string; model: string };

const PRICED = /^About ([\d,]+) credits? for a (\d+) s (\d+x\d+) clip on (\S+?)\.(?=\s|$)(?: That is more than the ([\d,]+) credits? left in today's video budget\.)?/;
const UNPRICED = /^The price of a (\d+) s (\d+x\d+) clip on (\S+?) is not published/;
const count = (text: string) => Number(text.replace(/,/g, ""));

export function parseClipQuote(line: string): ClipQuote | null {
  const priced = PRICED.exec(line);
  if (priced) return { kind: "priced", credits: count(priced[1]!), seconds: Number(priced[2]), size: priced[3]!, model: priced[4]!, overBudget: priced[5] ? count(priced[5]) : null };
  const unpriced = UNPRICED.exec(line);
  if (unpriced) return { kind: "unpriced", seconds: Number(unpriced[1]), size: unpriced[2]!, model: unpriced[3]! };
  return null;
}

/** "1280x720" as people read a size: "1280×720". */
export const sizeLabel = (size: string) => size.replace("x", "×");
