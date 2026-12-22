import type { RunEndStatus } from "../../../../src/runner/protocol.js";
import type { Turn } from "../../shared.js";

/** What one turn of a conversation said: the prompt, the reply, and how it ended. */
export interface TurnSummary {
  runId: string;
  at: number | null;
  prompt: string;
  reply: string;
  /** Tool names in call order. */
  tools: string[];
  status: RunEndStatus | "running";
  /** The question the bot asked and ended its turn on, if any. */
  question?: { text: string; options: string[] };
  /** Credits charged for this turn (1 credit = 1 cent), when the gateway reported them. */
  credits: number | null;
  error?: string;
}

/** Reads a turn's events into its prompt, reply text and ending. */
export function summarizeTurn(turn: Turn): TurnSummary {
  const summary: TurnSummary = { runId: turn.id, at: null, prompt: "", reply: "", tools: [], status: "running", credits: null };
  let cost: number | null = null;
  for (const event of turn.events) {
    switch (event.type) {
      case "run_start": summary.prompt = event.prompt; summary.at = event.ts; break;
      case "user_message": summary.prompt += `\n\n${event.text}`; break;
      case "text": summary.reply += event.delta; break;
      case "tool_start": summary.tools.push(event.name); break;
      case "question": summary.question = { text: event.question, options: event.options }; break;
      case "turn": if (event.costUsd !== null) cost = (cost ?? 0) + event.costUsd; break;
      case "error": summary.error = event.message; break;
      case "run_end": summary.status = event.status; break;
      default: break;
    }
  }
  if (turn.loadError) summary.error = turn.loadError;
  summary.reply = summary.reply.trim();
  summary.credits = cost === null ? null : Math.round(cost * 100 * 100) / 100;
  return summary;
}

/** A fence that no backtick run inside `text` can close. */
export function fence(text: string, language = ""): string {
  const longest = Math.max(2, ...[...text.matchAll(/`+/g)].map((match) => match[0].length));
  const marks = "`".repeat(longest + 1);
  return `${marks}${language}\n${text}\n${marks}`;
}

/** The most of one tool's output an exported transcript keeps. */
export const TOOL_OUTPUT_CHARS = 4000;

const endings: Partial<Record<TurnSummary["status"], string>> = {
  aborted: "Stopped.", limit: "Stopped at its step limit.", error: "Ended with an error.", interrupted: "Interrupted.", running: "Still working when exported.",
};

/**
 * A conversation as one Markdown document: each prompt verbatim in a fence (so its own Markdown
 * cannot break the page), each reply as written, and the tools each turn used with their outputs, fenced.
 */
export function renderTranscript(title: string, turns: readonly Turn[], speakerOf: (runId: string) => string, exportedAt = new Date()): string {
  const lines = [`# ${title}`, "", `Exported from Exp Desktop Crew on ${exportedAt.toISOString().slice(0, 10)}.`];
  for (const turn of turns) {
    const summary = summarizeTurn(turn);
    lines.push("", "## You", "");
    lines.push(summary.prompt ? fence(summary.prompt, "text") : "_(no message)_");
    lines.push("", `## ${speakerOf(turn.id)}`, "");
    if (summary.tools.length) lines.push(`_Used ${[...new Set(summary.tools)].join(", ")}_`, "");
    // GP-43: each tool's output, in a fence it cannot close (a tool's text never becomes page Markdown).
    for (const event of turn.events) {
      if (event.type !== "tool_end" || !event.output) continue;
      const output = event.output.length > TOOL_OUTPUT_CHARS ? `${event.output.slice(0, TOOL_OUTPUT_CHARS)}\n(trimmed: ${event.output.length - TOOL_OUTPUT_CHARS} more characters)` : event.output;
      lines.push(`**${event.name}**${event.isError ? " (failed)" : ""}`, "", fence(output, "text"), "");
    }
    if (summary.reply) lines.push(summary.reply);
    if (summary.question) lines.push("", `**Question:** ${summary.question.text}`, ...summary.question.options.map((option) => `- ${option}`));
    if (summary.error) lines.push("", `> ${summary.error.replace(/\n/g, "\n> ")}`);
    const ending = endings[summary.status];
    if (ending) lines.push("", `_${ending}_`);
  }
  return `${lines.join("\n")}\n`;
}
