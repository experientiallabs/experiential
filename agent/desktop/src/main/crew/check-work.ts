import { CHECK_WORK_FIXES, CHECK_WORK_ROUNDS, type CrewBot, type CrewChat, type Turn } from "../../shared.js";
import type { RunEndStatus } from "../../../../src/runner/protocol.js";

/** The answer a turn ended with: its text after the last tool call. */
export function finalAnswer(turn: Turn | undefined): string {
  if (!turn) return "";
  let text = "";
  for (const event of turn.events) {
    if (event.type === "tool_start" || event.type === "tool_end") text = "";
    else if (event.type === "text") text += event.delta;
  }
  return text.trim();
}
/** The message a turn answered. */
export function turnPrompt(turn: Turn | undefined): string {
  const start = turn?.events.find((event) => event.type === "run_start");
  return start?.type === "run_start" ? start.prompt : "";
}

export const CHECK_INSTRUCTIONS = "You check another AI's work. Read the request and the answer. If the answer fully and correctly does what the request asks, reply with exactly PASS on the first line. Otherwise reply FIX on the first line, then a short list of what is wrong or missing. Do not redo the work yourself.";
const MAX_QUOTE = 12_000;

/** What the checker said: passed, or the problems it listed. */
export function verdict(text: string): { pass: boolean; issues: string } {
  const lines = text.trim().split("\n");
  const first = lines[0]?.trim().toUpperCase() ?? "";
  if (first.startsWith("PASS")) return { pass: true, issues: "" };
  return { pass: false, issues: (first.startsWith("FIX") ? lines.slice(1) : lines).join("\n").trim() || "The check did not pass." };
}

export interface CheckWorkHost {
  bot(botId: string): CrewBot | undefined;
  chatFor(conversationId: string): CrewChat | null;
  history(conversationId: string): Promise<Turn[]>;
  /** Runs one check for a bot on `model` with these instructions; the checker's answer. */
  check(bot: CrewBot, model: string, instructions: string, prompt: string): Promise<string>;
  /** Sends a fix request into the conversation, as the user would. */
  fix(chat: CrewChat, prompt: string): Promise<void>;
  /** The answer still fails after every check: tell the user. */
  failed(chat: CrewChat, conversationId: string, bot: CrewBot, issues: string): void;
}

interface Answer { request: string; checks: number; fixes: number; fixPrompt: string | null }

/**
 * Check before done: when a bot that has it on finishes an answer, another AI checks it against the
 * request; a failed check sends the problems back for a fix, up to three checks and two fixes per answer.
 */
export class CrewCheckWork {
  private readonly answers = new Map<string, Answer>();
  constructor(private readonly host: CheckWorkHost) {}

  /** A run ended. Resolves when its check (and any fix request) is done. */
  async ended(conversationId: string, runId: string, status: RunEndStatus): Promise<void> {
    const chat = this.host.chatFor(conversationId);
    const bot = chat?.kind === "bot" ? this.host.bot(chat.id) : undefined;
    if (!chat || !bot || !bot.settings.checkWork.enabled || status !== "complete") { this.answers.delete(conversationId); return; }
    const turns = await this.host.history(conversationId);
    const turn = turns.find((entry) => entry.id === runId) ?? turns.at(-1);
    const prompt = turnPrompt(turn);
    let answer = this.answers.get(conversationId);
    // A run that is not our fix request is a new answer to check.
    if (!answer || answer.fixPrompt === null || prompt !== answer.fixPrompt) answer = { request: prompt, checks: 0, fixes: 0, fixPrompt: null };
    this.answers.set(conversationId, answer);
    const text = finalAnswer(turn);
    if (!text) { this.answers.delete(conversationId); return; }
    const { checker, model } = bot.settings.checkWork;
    const checkerBot = checker === "model" ? undefined : this.host.bot(checker);
    const instructions = checkerBot ? `${checkerBot.personality.trim()}\n\n${CHECK_INSTRUCTIONS}`.trim() : CHECK_INSTRUCTIONS;
    const checkModel = checkerBot?.model ?? model ?? bot.settings.fallbackModels[0] ?? bot.model;
    answer.checks += 1;
    const result = verdict(await this.host.check(bot, checkModel, instructions,
      `Request:\n${answer.request.slice(0, MAX_QUOTE)}\n\nAnswer:\n${text.slice(0, MAX_QUOTE)}`));
    if (result.pass) { this.answers.delete(conversationId); return; }
    if (answer.fixes < CHECK_WORK_FIXES && answer.checks < CHECK_WORK_ROUNDS) {
      answer.fixes += 1;
      answer.fixPrompt = `A check of your last answer found problems:\n${result.issues}\n\nFix them, then give the corrected answer.`;
      await this.host.fix(chat, answer.fixPrompt);
      return;
    }
    this.answers.delete(conversationId);
    this.host.failed(chat, conversationId, bot, result.issues);
  }
}
