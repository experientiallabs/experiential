/**
 * `/<name> key=value ...` in a message: which saved workflow the user ran and with what inputs,
 * turned into a direct instruction for the bot. Also "resume run wr-..." (the run card's Go on).
 * Pure; the feature's `instructions` reads the run's prompt with it.
 */
import { RUN_TOOL, type WorkflowSummary } from "./types.js";

export interface SlashRun { name: string; args: Record<string, string>; unknown: string[]; rest: string }

const COMMAND = /^(?:@\S+\s+)*\/([a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?)(?=\s|$)([\s\S]*)$/;
const ARG = /([a-z][a-z0-9_]{0,39})\s*[=:]\s*("(?:[^"\\]|\\.)*"|'[^']*'|[^\s;,]+)[;,]?/g;
const RESUME = /\bresume run (wr-[a-z0-9]{6,32})\b/;

function unquote(value: string): string {
  if (value.startsWith('"')) { try { return JSON.parse(value) as string; } catch { return value.slice(1, -1); } }
  if (value.startsWith("'")) return value.slice(1, -1);
  return value;
}

/** The saved workflow a message runs, or null when it does not start with a saved `/name`. */
export function parseSlash(prompt: string, workflows: readonly Pick<WorkflowSummary, "name" | "inputs">[]): SlashRun | null {
  const match = COMMAND.exec(prompt.trim());
  if (!match) return null;
  const workflow = workflows.find((item) => item.name === match[1]);
  if (!workflow) return null;
  const known = new Set(workflow.inputs.map((input) => input.name));
  const args: Record<string, string> = {};
  const unknown: string[] = [];
  const rest = match[2]!.replace(ARG, (_whole, key: string, value: string) => {
    if (known.has(key)) args[key] = unquote(value).slice(0, 2_000);
    else unknown.push(key);
    return " ";
  }).replace(/\s+/g, " ").trim();
  return { name: workflow.name, args, unknown, rest };
}

/** What the bot is told when the user ran a saved workflow, so it calls the tool rather than improvising. */
export function slashInstruction(run: SlashRun): string {
  return [
    `The user ran /${run.name}. Call ${RUN_TOOL} now with name "${run.name}" and args ${JSON.stringify(run.args)}, then do the steps it hands you. Do not do the work from memory.`,
    run.rest ? `Fill any other inputs it asks for from what they wrote: ${run.rest.slice(0, 500)}` : "",
    run.unknown.length ? `${run.unknown.join(", ")} ${run.unknown.length === 1 ? "is not an input" : "are not inputs"} of ${run.name}; leave ${run.unknown.length === 1 ? "it" : "them"} out.` : "",
  ].filter(Boolean).join(" ");
}

/** The run a message asks to go on with ("resume run wr-..."), or null. */
export function resumeToken(prompt: string): string | null {
  return RESUME.exec(prompt)?.[1] ?? null;
}
