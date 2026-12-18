/**
 * `ask_lead`: a teammate (a subagent running a host agent, such as a desktop app's teammate) asks
 * the agent that delegated to it for a decision. Like `ask_user` without a UI, it ends the
 * subagent's run: the question goes back in the subagent tool's result, marked by
 * `QUESTION_PREFIX` and `OPTIONS_PREFIX` lines, and the lead answers by delegating again to the
 * same agent with `answer` set.
 */

import { defineTool, type ExtensionFactory } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";

export const ASK_LEAD_TOOL = "ask_lead";
/** The result line that carries a teammate's question to its lead. */
export const QUESTION_PREFIX = "Question for you: ";
/** The result line that carries the question's options, as a JSON array of strings. */
export const OPTIONS_PREFIX = "Options: ";

export interface LeadQuestion {
  question: string;
  options: string[];
}

/** The system prompt section a subagent that may ask its lead gets. */
export const ASK_LEAD_PROMPT = [
  "## Asking your lead",
  "",
  "When a decision only the agent that gave you this task can make blocks your work (which of two directions, which audience), call ask_lead with one short question and, when you can, two to four options.",
  "It ends your work: the lead answers and gives you the task again with the answer. Decide everything you reasonably can yourself first; never ask about facts you can find."
].join("\n");

const schema = Type.Object({
  question: Type.String({ description: "One short question for the agent that gave you the task" }),
  options: Type.Optional(Type.Array(Type.String(), { description: "Two to four short answers it can pick" }))
});

const oneLine = (text: string) => text.replace(/\s+/g, " ").trim();

export function createAskLeadTool() {
  return defineTool({
    name: ASK_LEAD_TOOL,
    label: "Question for the lead",
    description: "Ask the agent that gave you this task for a decision you cannot make yourself. It ends your work; you get the task again with its answer.",
    parameters: schema,
    executionMode: "sequential",
    async execute(_toolCallId, { question, options }) {
      const details: LeadQuestion = { question: oneLine(question), options: (options ?? []).map(oneLine).filter((option) => option !== "").slice(0, 6) };
      if (details.question === "") throw new Error("Give a question for your lead.");
      return { content: [{ type: "text", text: "Question sent to your lead. Stop here; you will get the task again with the answer." }], details, terminate: true };
    }
  });
}

/** Registers `ask_lead` in a subagent's session. */
export const askLeadExtension: ExtensionFactory = (pi) => {
  pi.registerTool(createAskLeadTool());
};

/** The result lines that carry a question to the lead. */
export function questionLines(question: LeadQuestion): string[] {
  return [`${QUESTION_PREFIX}${oneLine(question.question)}`, ...(question.options.length ? [`${OPTIONS_PREFIX}${JSON.stringify(question.options)}`] : [])];
}

/** The task a teammate gets when its lead answers its question. */
export function answeredTask(task: string, answer: string, question: string | undefined): string {
  const head = question ? [`Earlier you asked your lead: ${question}`, `Your lead answered: ${answer.trim()}`] : [`Your lead's answer to your earlier question: ${answer.trim()}`];
  return [...head, "", task].join("\n");
}
