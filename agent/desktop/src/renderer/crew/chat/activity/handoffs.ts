import type { RunEvent } from "../../../../shared.js";
import { t } from "../../locales/use-locale.js";

/** Tokens one teammate used, read from the subagent tool's report ("1,200 in / 340 out tokens"). */
export interface HandoffUsage { input: number; output: number; /** Tools the teammate called, in order. */ tools: string[] }

const number = (value: string) => Number(value.replace(/,/g, ""));

/** Per subagent call, the usage of each of its tasks in order (absent until the task reports it). */
export function handoffUsage(events: readonly RunEvent[]): Map<string, (HandoffUsage | undefined)[]> {
  const outputs = new Map<string, string>();
  for (const event of events) {
    if (event.type === "tool_start" && event.name === "subagent") outputs.set(event.id, "");
    else if ((event.type === "tool_update" || event.type === "tool_end") && outputs.has(event.id)) outputs.set(event.id, event.output);
  }
  const result = new Map<string, (HandoffUsage | undefined)[]>();
  for (const [id, output] of outputs) {
    const sections = output.split(/^## Subagent \d+: /m).slice(1);
    result.set(id, sections.map((section) => {
      const match = /^Usage: .*?([\d,]+) in \/ ([\d,]+) out tokens[^;\n]*(?:; tools: (.*))?$/m.exec(section);
      return match ? { input: number(match[1]!), output: number(match[2]!), tools: match[3] ? match[3].split(", ").filter(Boolean) : [] } : undefined;
    }));
  }
  return result;
}

/** "{done}/{total} teammates" when more than one teammate took part. */
export function teammatesBadge(statuses: readonly string[]): string | null {
  if (statuses.length < 2) return null;
  return t("chatui.activity.teammatesBadge", { done: statuses.filter((status) => status === "done").length, total: statuses.length });
}

/** A question a teammate asked its lead (the subagent tool's "Question for you" line), and the lead's answer when it gave one. */
export interface TeammateQuestion {
  question: string;
  options: string[];
  /** The answer the lead passed when it ran the teammate again (`answer` on a later task for the same agent). */
  answer?: string;
}

const QUESTION_LINE = "Question for you: ";
const OPTIONS_LINE = "Options: ";

/** A teammate's question in one result section: the marker lines sit between its heading and its usage line. */
function sectionQuestion(section: string): TeammateQuestion | undefined {
  const lines = section.split("\n");
  const usage = lines.findIndex((line) => line.startsWith("Usage: "));
  const head = lines.slice(1, usage >= 0 ? usage : lines.length);
  const question = head.find((line) => line.startsWith(QUESTION_LINE))?.slice(QUESTION_LINE.length).trim();
  if (!question) return undefined;
  let options: string[] = [];
  const listed = head.find((line) => line.startsWith(OPTIONS_LINE))?.slice(OPTIONS_LINE.length);
  try {
    const parsed: unknown = listed ? JSON.parse(listed) : [];
    if (Array.isArray(parsed)) options = parsed.filter((entry): entry is string => typeof entry === "string");
  } catch { /* A torn options line leaves the question without choices. */ }
  return { question, options };
}

const taskKey = (task: unknown) => {
  const entry = (task ?? {}) as { agent?: unknown; name?: unknown };
  const label = [entry.agent, entry.name].find((value): value is string => typeof value === "string" && value.trim() !== "");
  return label?.trim().toLowerCase() ?? "";
};

/**
 * Per subagent call, the question each of its tasks asked its lead, in task order. A later call that
 * runs the same agent with `answer` answers that agent's earliest open question.
 */
export function handoffQuestions(events: readonly RunEvent[]): Map<string, (TeammateQuestion | undefined)[]> {
  const calls = new Map<string, { tasks: unknown[]; output: string }>();
  for (const event of events) {
    if (event.type === "tool_start" && event.name === "subagent") calls.set(event.id, { tasks: Array.isArray(event.args.tasks) ? event.args.tasks : [], output: "" });
    else if ((event.type === "tool_update" || event.type === "tool_end") && calls.has(event.id)) calls.get(event.id)!.output = event.output;
  }
  const result = new Map<string, (TeammateQuestion | undefined)[]>();
  const open: { key: string; entry: TeammateQuestion }[] = [];
  for (const [id, call] of calls) {
    // Answers in this call go to questions asked before it.
    for (const task of call.tasks) {
      const answer = (task as { answer?: unknown })?.answer;
      if (typeof answer !== "string" || !answer.trim()) continue;
      const index = open.findIndex((item) => item.key === taskKey(task));
      if (index >= 0) open.splice(index, 1)[0]!.entry.answer = answer.trim();
    }
    const sections = call.output.split(/^## Subagent \d+: /m).slice(1);
    const questions = call.tasks.map((task, index) => {
      const entry = sections[index] ? sectionQuestion(sections[index]!) : undefined;
      if (entry) open.push({ key: taskKey(task), entry });
      return entry;
    });
    result.set(id, questions);
  }
  return result;
}
