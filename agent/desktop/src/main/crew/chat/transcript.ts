import type { FindHit } from "../../../crew-chat-types.js";
import type { Turn } from "../../../shared.js";

/** The words of one run: what the user wrote (the message and anything sent mid-turn) and the reply. */
export interface RunWords { runId: string; user: string; bot: string; startedAt: number | null; attachments: string[] }

export function runWords(turn: Turn): RunWords {
  const start = turn.events.find((event) => event.type === "run_start");
  const steered = turn.events.flatMap((event) => event.type === "user_message" ? [event.text] : []);
  const user = [start?.type === "run_start" ? start.prompt : "", ...steered].filter((part) => part.trim()).join("\n\n");
  const bot = turn.events.flatMap((event) => event.type === "text" ? [event.delta] : []).join("").trim();
  return { runId: turn.id, user, bot, startedAt: start?.ts ?? null, attachments: start?.type === "run_start" ? start.attachments : [] };
}

const MAX_HITS = 100;
const CONTEXT = 48;

/** Every place `query` occurs, newest run last, case-insensitively; at most 100. */
export function findInTurns(turns: readonly Turn[], query: string, onScreen: ReadonlySet<string>): FindHit[] {
  const needle = query.trim().toLocaleLowerCase();
  if (!needle) return [];
  const hits: FindHit[] = [];
  for (const turn of turns) {
    const words = runWords(turn);
    for (const side of ["user", "bot"] as const) {
      const text = words[side];
      const haystack = text.toLocaleLowerCase();
      for (let index = haystack.indexOf(needle); index >= 0; index = haystack.indexOf(needle, index + needle.length)) {
        const from = Math.max(0, index - CONTEXT);
        const to = Math.min(text.length, index + needle.length + CONTEXT);
        const prefix = from > 0 ? "…" : "";
        const snippet = `${prefix}${text.slice(from, to).replace(/\s+/g, " ")}${to < text.length ? "…" : ""}`;
        // Whitespace folding can move the hit; find it again in the folded snippet.
        const start = snippet.toLocaleLowerCase().indexOf(needle, prefix.length ? 1 : 0);
        hits.push({ runId: turn.id, side, snippet, start: Math.max(0, start), end: Math.max(0, start) + needle.length, offBranch: !onScreen.has(turn.id) });
        if (hits.length >= MAX_HITS) return hits;
      }
    }
  }
  return hits;
}

const stamp = new Intl.DateTimeFormat("en-US", { dateStyle: "medium", timeStyle: "short" });

/** The runs as Markdown, a heading per speaker. `names` gives the bot's name for each run. */
export function transcriptMarkdown(title: string, turns: readonly Turn[], names: (runId: string) => string): string {
  const parts = [`# ${title}`, ""];
  for (const turn of turns) {
    const words = runWords(turn);
    if (words.user) {
      parts.push(`## You${words.startedAt ? ` (${stamp.format(words.startedAt)})` : ""}`, "", words.user, "");
      if (words.attachments.length) parts.push(...words.attachments.map((path) => `- Attached: ${path}`), "");
    }
    if (words.bot) parts.push(`## ${names(turn.id)}`, "", words.bot, "");
  }
  return `${parts.join("\n").trimEnd()}\n`;
}

/** Input tokens of the latest model call, the best reading of how full the context is. */
export function latestContext(turns: readonly Turn[]): { tokens: number; model: string | null } {
  for (const turn of [...turns].reverse()) {
    const call = turn.events.findLast((event) => event.type === "turn");
    if (call?.type === "turn") return { tokens: call.inputTokens + call.cachedInputTokens + call.outputTokens, model: call.model };
  }
  return { tokens: 0, model: null };
}
