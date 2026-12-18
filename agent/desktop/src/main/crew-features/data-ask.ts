import { gatewayChat, helperModel, parseJsonAnswer } from "./gateway-chat.js";
import type { CrewGateway } from "./types.js";

/**
 * `decide` and `extract`: one call each to the fast helper model through our gateway, asking for a
 * JSON object, then checked against what was asked. `decide` only answers probabilities (it cannot
 * act); `extract` answers typed values, null where the text does not say.
 */

export const DECIDE_MAX_QUESTIONS = 8;
export const EXTRACT_MAX_FIELDS = 30;
export const ASK_MAX_TEXT = 60_000;

export type QuestionKind = "choice" | "yesno" | "score";
export interface Question { id: string; kind: QuestionKind; question: string; options: string[] }
export type FieldType = "string" | "number" | "date" | "boolean" | "enum";
export interface Field { name: string; type: FieldType; description?: string; options: string[] }

const ID = /^[a-z][a-z0-9_]{0,39}$/i;
const str = (value: unknown, max: number) => typeof value === "string" && value.trim() ? value.trim().slice(0, max) : undefined;

export function readQuestions(value: unknown): Question[] {
  if (!Array.isArray(value) || !value.length) throw new Error("Ask at least one question.");
  if (value.length > DECIDE_MAX_QUESTIONS) throw new Error(`Ask at most ${DECIDE_MAX_QUESTIONS} questions at once.`);
  const ids = new Set<string>();
  return value.map((raw, index) => {
    const entry = (raw ?? {}) as Record<string, unknown>;
    const id = str(entry.id, 40) ?? `q${index + 1}`;
    if (!ID.test(id) || ids.has(id)) throw new Error(`Question ids are unique words; "${id}" is not.`);
    ids.add(id);
    const kind = entry.kind ?? "yesno";
    if (kind !== "choice" && kind !== "yesno" && kind !== "score") throw new Error(`Question ${id}: kind is choice, yesno or score.`);
    const question = str(entry.question, 500);
    if (!question) throw new Error(`Question ${id} has no text.`);
    const options = Array.isArray(entry.options) ? [...new Set(entry.options.flatMap((option) => str(option, 80) ?? []))].slice(0, 12) : [];
    if (kind === "choice" && options.length < 2) throw new Error(`Question ${id}: a choice needs at least two options.`);
    return { id, kind, question, options: kind === "choice" ? options : [] };
  });
}

const SCORE_LEVELS = ["1", "2", "3", "4", "5"];
/** The outcomes each question's probabilities cover. */
export const outcomes = (question: Question) => question.kind === "choice" ? question.options : question.kind === "yesno" ? ["yes", "no"] : SCORE_LEVELS;

/** The model's numbers for one question as probabilities over its outcomes (missing ones 0, then normalized). */
export function normalize(question: Question, answer: unknown): Record<string, number> | null {
  const keys = outcomes(question);
  let raw = answer;
  if (question.kind === "yesno" && typeof answer === "number") raw = { yes: answer, no: 1 - answer };
  if (!raw || typeof raw !== "object") return null;
  const values = keys.map((key) => {
    const value = (raw as Record<string, unknown>)[key];
    return typeof value === "number" && Number.isFinite(value) && value > 0 ? value : 0;
  });
  const total = values.reduce((sum, value) => sum + value, 0);
  if (total <= 0) return null;
  return Object.fromEntries(keys.map((key, index) => [key, Math.round((values[index]! / total) * 1000) / 1000]));
}

export function readFields(value: unknown): Field[] {
  if (!Array.isArray(value) || !value.length) throw new Error("Name at least one field.");
  if (value.length > EXTRACT_MAX_FIELDS) throw new Error(`Extract at most ${EXTRACT_MAX_FIELDS} fields at once.`);
  const names = new Set<string>();
  return value.map((raw) => {
    const entry = (raw ?? {}) as Record<string, unknown>;
    const name = str(entry.name, 40);
    if (!name || !ID.test(name) || names.has(name)) throw new Error(`Field names are unique words; "${String(entry.name)}" is not.`);
    names.add(name);
    const type = entry.type ?? "string";
    if (!["string", "number", "date", "boolean", "enum"].includes(type as string)) throw new Error(`Field ${name}: type is string, number, date, boolean or enum.`);
    const options = Array.isArray(entry.options) ? entry.options.flatMap((option) => str(option, 80) ?? []).slice(0, 40) : [];
    if (type === "enum" && !options.length) throw new Error(`Field ${name}: an enum needs options.`);
    const description = str(entry.description, 300);
    return { name, type: type as FieldType, options, ...(description ? { description } : {}) };
  });
}

/** A value checked against its field's type, or null. Numbers and booleans written as text are read. */
export function coerce(field: Field, value: unknown): string | number | boolean | null {
  if (value === null || value === undefined || value === "") return null;
  switch (field.type) {
    case "string": return typeof value === "string" ? value.slice(0, 2000) : typeof value === "number" || typeof value === "boolean" ? String(value) : null;
    case "number": {
      const number = typeof value === "number" ? value : typeof value === "string" ? Number(value.replace(/[,\s]/g, "").replace(/^[$€£¥]/, "")) : NaN;
      return Number.isFinite(number) ? number : null;
    }
    case "boolean":
      if (typeof value === "boolean") return value;
      if (typeof value === "string" && /^(true|yes)$/i.test(value.trim())) return true;
      if (typeof value === "string" && /^(false|no)$/i.test(value.trim())) return false;
      return null;
    case "date": {
      if (typeof value !== "string") return null;
      const match = /^(\d{4})-(\d{2})-(\d{2})/.exec(value.trim());
      if (!match) return null;
      const date = new Date(Date.UTC(Number(match[1]), Number(match[2]) - 1, Number(match[3])));
      return date.getUTCMonth() === Number(match[2]) - 1 && date.getUTCDate() === Number(match[3]) ? `${match[1]}-${match[2]}-${match[3]}` : null;
    }
    case "enum": {
      if (typeof value !== "string") return null;
      return field.options.find((option) => option.toLowerCase() === value.trim().toLowerCase()) ?? null;
    }
  }
}

async function ask(gateway: CrewGateway | null, fallbackModel: string | undefined, system: string, user: string, signal?: AbortSignal, fetcher?: typeof fetch): Promise<Record<string, unknown>> {
  if (!gateway) throw new Error("Sign in to use the helper model.");
  const model = await helperModel(gateway, undefined, fallbackModel, { signal, fetch: fetcher });
  const answer = await gatewayChat(gateway, { model, json: true, maxTokens: 2000, signal, fetch: fetcher, messages: [{ role: "system", content: system }, { role: "user", content: user }] });
  const parsed = parseJsonAnswer(answer);
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) throw new Error("The helper model did not answer in JSON. Try again.");
  return parsed as Record<string, unknown>;
}

/** Probabilities for each question, given the state. */
export async function decide(gateway: CrewGateway | null, input: { state: string; questions: Question[]; model?: string; signal?: AbortSignal; fetch?: typeof fetch }): Promise<Record<string, Record<string, number> | null>> {
  const spec = input.questions.map((question) => ({ id: question.id, question: question.question, answer_with: outcomes(question) }));
  const parsed = await ask(gateway, input.model, [
    "You judge questions about a situation. You only estimate probabilities; you never take actions or give instructions.",
    "Answer with one JSON object: for each question id, an object mapping each allowed answer to its probability (numbers 0 to 1 that sum to 1).",
    "For score questions the answers 1 to 5 mean very low to very high.",
  ].join(" "), `Situation:\n${input.state.slice(0, ASK_MAX_TEXT)}\n\nQuestions:\n${JSON.stringify(spec)}`, input.signal, input.fetch);
  return Object.fromEntries(input.questions.map((question) => [question.id, normalize(question, parsed[question.id])]));
}

/** Typed values for each field, null where the text does not say. */
export async function extract(gateway: CrewGateway | null, input: { text: string; fields: Field[]; model?: string; signal?: AbortSignal; fetch?: typeof fetch }): Promise<Record<string, string | number | boolean | null>> {
  const spec = input.fields.map((field) => ({ name: field.name, type: field.type, ...(field.options.length ? { options: field.options } : {}), ...(field.description ? { description: field.description } : {}) }));
  const parsed = await ask(gateway, input.model, [
    "You read values out of a text. Answer with one JSON object holding exactly the requested field names.",
    "Use null when the text does not say. Numbers as JSON numbers, booleans as true/false, dates as YYYY-MM-DD, enums as one of the options.",
    "Copy what the text says; never guess, compute totals or invent values.",
  ].join(" "), `Fields:\n${JSON.stringify(spec)}\n\nText:\n${input.text.slice(0, ASK_MAX_TEXT)}`, input.signal, input.fetch);
  return Object.fromEntries(input.fields.map((field) => [field.name, coerce(field, parsed[field.name])]));
}
