import { crewAgentName, type CrewBot, type CrewChannel } from "../../shared.js";
import { GOAL_BLOCK, GOAL_TAG, ROOM_CONTEXT_LINES } from "../../crew-rooms.js";
import { botInstructions, channelInstructions } from "../crew-prompts.js";

/** What a member's turn in a channel is answering. */
export interface TurnNotes {
  /** Recent channel lines ("Name: text"), oldest first. */
  context: readonly string[];
  /** Woken by another bot's @mention: who and at which hop. */
  mentionedBy?: { name: string; hop: number; text: string };
  /** This member's turn number in the exchange, and how many it has. */
  turn?: number;
  of?: number;
}

const line = (bot: CrewBot) => `- @${bot.name} (${crewAgentName(bot)})${bot.role.trim() ? `: ${bot.role.trim()}` : ""}`;
const clip = (value: string, limit: number) => value.length > limit ? `${value.slice(0, limit - 1)}…` : value;

/** The channel's recent lines a member reads: at most 30, 500 characters each, 6,000 in all. */
export function contextBlock(context: readonly string[]): string[] {
  let budget = 6000;
  const kept: string[] = [];
  for (const entry of context.slice(-ROOM_CONTEXT_LINES).reverse()) {
    const clipped = clip(entry.replace(/\s+/g, " ").trim(), 500);
    if (clipped.length > budget) break;
    budget -= clipped.length;
    kept.unshift(clipped);
  }
  return kept.length ? ["", "Recent messages in this channel, oldest first (who said what):", ...kept] : [];
}

/** Notes about this turn: who woke the member, and whether it is its last turn. */
function turnNotes(notes: TurnNotes): string[] {
  const out: string[] = [];
  if (notes.mentionedBy) out.push("", `Mentioned by ${notes.mentionedBy.name} (hop ${notes.mentionedBy.hop}): ${clip(notes.mentionedBy.text, 1200)}`);
  if (notes.of && notes.of > 1 && notes.turn) {
    out.push("", notes.turn === notes.of
      ? `This is your final turn in this exchange (turn ${notes.turn} of ${notes.of}). Wrap up now: give your conclusion and what is left for the user.`
      : `This is your turn ${notes.turn} of ${notes.of} in this exchange.`);
  }
  return out;
}

/**
 * A member's standing instructions for one turn in a group chat: who it is, who else is here, how to
 * bring someone in, and the channel's recent lines. With `delegate`, the lead's instructions with the
 * subagent hand-off come first.
 */
export function memberInstructions(channel: CrewChannel, speaker: CrewBot, members: readonly CrewBot[], notes: TurnNotes, delegate: boolean): string {
  const others = members.filter((bot) => bot.id !== speaker.id);
  const head = delegate
    ? channelInstructions(channel, speaker, others)
    : [
      botInstructions(speaker),
      `You are in "${channel.name}", a group chat with the user and other bots. Speak only for yourself, in your own voice.`,
      ...(channel.instructions.trim() ? ["", `Instructions for everyone in "${channel.name}":`, channel.instructions.trim()] : []),
    ].join("\n");
  return [
    head,
    "",
    "Who else is in this channel:",
    ...(others.length ? others.map(line) : ["- nobody else"]),
    "",
    "To bring a bot in, write @ and its name in your reply (for example @" + (others[0]?.name ?? "Name") + "); it answers after you. Mention someone only when you need them, never just to be polite.",
    "If you have nothing to add, reply with exactly (pass).",
    ...contextBlock(notes.context),
    ...turnNotes(notes),
  ].join("\n");
}

/** The coordinator's instructions for one turn of a goal run. */
export function coordinatorInstructions(channel: CrewChannel, coordinator: CrewBot, members: readonly CrewBot[], goal: string, turn: number, max: number, context: readonly string[], note?: string): string {
  const others = members.filter((bot) => bot.id !== coordinator.id);
  return [
    botInstructions(coordinator),
    `You coordinate a bounded team goal run in "${channel.name}". The goal, from the user: ${clip(goal, 4000)}`,
    ...(channel.instructions.trim() ? ["", `Instructions for everyone in "${channel.name}":`, channel.instructions.trim()] : []),
    "",
    "Specialists you can assign steps to:",
    ...(others.length ? others.map(line) : ["- nobody: do the work yourself and finish."]),
    "",
    `This is turn ${turn} of at most ${max}; ${max - turn} turns remain after it. Each step you assign uses one turn.`,
    "Assign one concrete step at a time, or finish. Do not continue merely to generate discussion: finish as soon as the goal is met, or say what blocks it.",
    `End every reply with exactly one control block on its own lines:`,
    `<${GOAL_TAG}>{"status":"continue","next":"<specialist name>","instruction":"<the step, complete and self-contained>"}</${GOAL_TAG}>`,
    `or <${GOAL_TAG}>{"status":"completed","detail":"<the result in one line>"}</${GOAL_TAG}>`,
    `or <${GOAL_TAG}>{"status":"needs-input","detail":"<what you need from the user>"}</${GOAL_TAG}>`,
    `or <${GOAL_TAG}>{"status":"blocked","detail":"<why>"}</${GOAL_TAG}>`,
    "The block is read by the app and hidden from the user; write your visible update above it.",
    ...(note ? ["", note] : []),
    ...contextBlock(context),
  ].join("\n");
}

/** A specialist's instructions for one step of a goal run. */
export function workerInstructions(channel: CrewChannel, worker: CrewBot, coordinator: CrewBot, goal: string, context: readonly string[]): string {
  return [
    botInstructions(worker),
    `You are a specialist contributing to a bounded team goal run led by ${coordinator.name} in "${channel.name}". The team's goal: ${clip(goal, 2000)}`,
    ...(channel.instructions.trim() ? ["", `Instructions for everyone in "${channel.name}":`, channel.instructions.trim()] : []),
    `Do the step ${coordinator.name} gave you fully and answer with the result in a short reply for ${coordinator.name}. Do not mention other bots; ${coordinator.name} decides the next step.`,
    ...contextBlock(context),
  ].join("\n");
}

/** A goal turn's decision, read from the coordinator's reply. */
export type GoalDecision =
  | { status: "continue"; next: string; instruction: string }
  | { status: "completed" | "needs-input" | "blocked"; detail: string };

/** The last valid control block of a coordinator's reply, or null. */
export function goalDecision(text: string): GoalDecision | null {
  const blocks = [...text.matchAll(new RegExp(`<${GOAL_TAG}>([\\s\\S]*?)</${GOAL_TAG}>`, "g"))];
  for (const block of blocks.reverse()) {
    try {
      const value = JSON.parse(block[1]!.trim()) as Record<string, unknown>;
      if (value.status === "continue" && typeof value.next === "string" && value.next.trim() && typeof value.instruction === "string" && value.instruction.trim()) {
        return { status: "continue", next: value.next.trim().replace(/^@/, ""), instruction: value.instruction.trim() };
      }
      if ((value.status === "completed" || value.status === "needs-input" || value.status === "blocked") && typeof value.detail === "string") {
        return { status: value.status, detail: value.detail.trim() };
      }
    } catch { /* Not JSON: try an earlier block. */ }
  }
  return null;
}

/** The visible part of a reply: without the goal control block. */
export function visibleText(text: string): string {
  return text.replace(GOAL_BLOCK, "").trim();
}

/** A reply that says nothing: empty or "(pass)". */
export function passed(text: string): boolean {
  const visible = visibleText(text);
  return visible === "" || /^\(?pass\)?\.?$/i.test(visible);
}
