/**
 * `ask_user`: ask the user one question, or a few related ones at once (`questions`).
 *
 * With an interactive surface (the terminal UI, or an RPC client that answers
 * `extension_ui_request`), the question is shown as a choice with a free-text option and the
 * answer goes straight back to the model. Without one (print mode, JSON mode, the headless
 * runner), the tool ends the turn instead: the question stays in the tool's `details` and the
 * user's next message is the answer.
 */

import { defineTool, type ExtensionUIContext } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";

/** The choice that switches the dialog to free text. */
export const TYPE_OWN_ANSWER = "Type my own answer";

/** One question of a multi-question ask. */
export interface AskUserQuestion {
  question: string;
  options: string[];
  /** The user may pick several options. */
  multiple?: boolean;
}

export interface AskUserDetails {
  /** The question (the first one when several were asked). */
  question: string;
  options: string[];
  /** Every question, when the tool was called with `questions`. */
  questions?: AskUserQuestion[];
  /** The user's answer, absent when the question ended the turn unanswered. */
  answer?: string;
}

/** The most questions one call may ask. */
export const MAX_QUESTIONS = 6;

const askSchema = Type.Object({
  question: Type.Optional(Type.String({ description: "One clear question for the user" })),
  options: Type.Optional(Type.Array(Type.String(), { description: "Two to five short answers the user can pick (they can also type their own)" })),
  questions: Type.Optional(
    Type.Array(
      Type.Object({
        question: Type.String({ description: "One clear question" }),
        options: Type.Optional(Type.Array(Type.String(), { description: "Short answers the user can pick" })),
        multiple: Type.Optional(Type.Boolean({ description: "True when the user may pick several options" }))
      }),
      { maxItems: MAX_QUESTIONS, description: `Several related questions asked together (up to ${MAX_QUESTIONS}), instead of question and options` }
    )
  )
});

type AskParams = { question?: string; options?: string[]; questions?: { question: string; options?: string[]; multiple?: boolean }[] };

const cleanOptions = (options: readonly string[] | undefined) => (options ?? []).map((option) => option.trim()).filter((option) => option !== "");

/** The questions of one call, or a problem when it asked none. */
export function askedQuestions(params: AskParams): AskUserQuestion[] | string {
  const many = (params.questions ?? [])
    .filter((entry) => entry.question.trim() !== "")
    .map((entry): AskUserQuestion => ({ question: entry.question.trim(), options: cleanOptions(entry.options), ...(entry.multiple ? { multiple: true } : {}) }));
  if (many.length > MAX_QUESTIONS) return `Ask at most ${MAX_QUESTIONS} questions at once.`;
  if (many.length > 0) return many;
  if (params.question !== undefined && params.question.trim() !== "") return [{ question: params.question, options: cleanOptions(params.options) }];
  return "Give a question (or questions) to ask.";
}

/** One answer message for several questions: each question, then its answer. A single question's answer stays as is. */
export function composeAnswers(questions: readonly AskUserQuestion[], answers: readonly string[]): string {
  if (questions.length === 1) return answers[0] ?? "";
  return questions.map((entry, index) => `${index + 1}. ${entry.question}\n${answers[index]?.trim() || "(no answer)"}`).join("\n\n");
}

/** Ask through the UI; resolves undefined when the user dismisses the dialog. */
export async function askThroughUi(ui: Pick<ExtensionUIContext, "select" | "input">, question: string, options: string[], signal?: AbortSignal): Promise<string | undefined> {
  if (options.length > 0) {
    const choice = await ui.select(question, [...options, TYPE_OWN_ANSWER], { signal });
    if (choice === undefined || choice !== TYPE_OWN_ANSWER) return choice;
  }
  return ui.input(question, "Your answer", { signal });
}

/** Ask several questions through the UI in turn; undefined when the user dismisses any of them. */
async function askAllThroughUi(ui: Pick<ExtensionUIContext, "select" | "input">, questions: readonly AskUserQuestion[], signal?: AbortSignal): Promise<string | undefined> {
  const answers: string[] = [];
  for (const entry of questions) {
    const answer = entry.multiple
      ? await ui.input(`${entry.question} (choose all that apply: ${entry.options.join(", ")})`, "Your answers, separated by commas", { signal })
      : await askThroughUi(ui, entry.question, entry.options, signal);
    if (answer === undefined || answer.trim() === "") return undefined;
    answers.push(answer.trim());
  }
  return composeAnswers(questions, answers);
}

export function createAskUserTool() {
  return defineTool({
    name: "ask_user",
    label: "Question",
    description:
      "Ask the user a question and wait for the answer. Use it only when the request is genuinely ambiguous or a choice changes the result substantially (for example which file, which audience, which format). Never ask for facts you could find yourself: search the web and read the files first, then ask only about what is left. Do not ask for permission to do what was already asked. Offer options when you can.",
    promptSnippet: "Ask the user a question when the request is genuinely ambiguous",
    promptGuidelines: [
      "Ask with ask_user only when a choice substantially changes the result; otherwise make a sensible choice and say which.",
      "When you need several related answers, ask them in one ask_user call with questions (set multiple when several options may apply), not one call after another.",
      "Before asking about a company, product or topic, research it with web_search and the working directory; ask only about what you could not find."
    ],
    parameters: askSchema,
    executionMode: "sequential",
    async execute(_toolCallId, params, signal, _onUpdate, ctx) {
      const asked = askedQuestions(params as AskParams);
      if (typeof asked === "string") throw new Error(asked);
      const [first] = asked as [AskUserQuestion, ...AskUserQuestion[]];
      const base: AskUserDetails = { question: first.question, options: first.options, ...((params as AskParams).questions?.length ? { questions: asked } : {}) };
      if (ctx?.hasUI) {
        const answer = base.questions ? await askAllThroughUi(ctx.ui, asked, signal) : await askThroughUi(ctx.ui, first.question, first.options, signal);
        if (answer !== undefined && answer.trim() !== "") {
          const details: AskUserDetails = { ...base, answer };
          return { content: [{ type: "text", text: `The user answered: ${answer}` }], details };
        }
        return {
          content: [{ type: "text", text: "The user dismissed the question without answering. Make a sensible choice and say which." }],
          details: base
        };
      }
      return {
        content: [{ type: "text", text: `${asked.length > 1 ? "Questions" : "Question"} shown to the user. Wait for their answer in the next message.` }],
        details: base,
        terminate: true
      };
    }
  });
}
