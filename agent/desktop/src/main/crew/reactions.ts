import { REACTION_MARKS, type ReactionMark } from "../../crew-rooms.js";
import type { CrewFeatureContext, CrewRunPlan, CrewTool } from "../crew-features/types.js";
/** Marks on a conversation's turns: turn id, then bot id, then the mark. */
export type ConversationReactions = Record<string, Record<string, ReactionMark>>;
type ReactionsFile = Record<string, ConversationReactions>;

const FILE = "reactions.json";
const MAX_CONVERSATIONS = 500;
export const REACTIONS_EVENT = "reactions";

async function read(ctx: CrewFeatureContext): Promise<ReactionsFile> {
  const saved = await ctx.readJson<unknown>(FILE, {});
  return saved && typeof saved === "object" && !Array.isArray(saved) ? saved as ReactionsFile : {};
}

/** The marks on one conversation's turns, for the transcript. */
export async function reactionsOf(ctx: CrewFeatureContext, conversationId: unknown): Promise<ConversationReactions> {
  if (typeof conversationId !== "string") return {};
  const marks = (await read(ctx))[conversationId] ?? {};
  // Only known marks reach the window, whatever the file holds.
  return Object.fromEntries(Object.entries(marks).map(([turn, byBot]) => [turn, Object.fromEntries(Object.entries(byBot).filter(([, mark]) => REACTION_MARKS.includes(mark)))]));
}

/** Sets or clears one bot's mark on one turn; the window redraws the conversation. */
export async function setReaction(ctx: CrewFeatureContext, conversationId: string, turnId: string, botId: string, mark: ReactionMark, on: boolean): Promise<void> {
  const all = await read(ctx);
  const marks = all[conversationId] ?? {};
  const turn = { ...marks[turnId] };
  if (on) turn[botId] = mark;
  else if (turn[botId] === mark) delete turn[botId];
  if (Object.keys(turn).length) marks[turnId] = turn; else delete marks[turnId];
  delete all[conversationId];
  // The newest conversation last, so the oldest marks go first when the file is full.
  if (Object.keys(marks).length) all[conversationId] = marks;
  const kept = Object.fromEntries(Object.entries(all).slice(-MAX_CONVERSATIONS));
  await ctx.writeJson(FILE, kept);
  ctx.emit(REACTIONS_EVENT, { conversationId });
}

/**
 * react: a bot quietly marks the message it was given in a channel (agreed, done, seen, ...). It
 * answers no card and starts no turn; the mark shows under the message.
 */
export function reactTool(plan: CrewRunPlan, ctx: CrewFeatureContext): CrewTool {
  return {
    name: "react",
    description: `Quietly mark the message you were given in this channel, instead of a reply when a reply would add nothing: ${REACTION_MARKS.join(", ")}. `
      + "on false takes your mark away. It never answers an approval or a question, and it wakes nobody.",
    parameters: { type: "object", required: ["mark"], additionalProperties: false, properties: {
      mark: { type: "string", enum: [...REACTION_MARKS] },
      on: { type: "boolean", description: "False removes your mark; true when absent." },
    } },
    approval: "never",
    run: async (args) => {
      const mark = args.mark as ReactionMark;
      if (!REACTION_MARKS.includes(mark)) throw new Error(`Choose one of: ${REACTION_MARKS.join(", ")}.`);
      if (args.on !== undefined && typeof args.on !== "boolean") throw new Error("on must be true or false.");
      const turn = (await ctx.history(plan.conversationId)).at(-1);
      if (!turn) throw new Error("There is no message here to mark.");
      await setReaction(ctx, plan.conversationId, turn.id, plan.speaker.id, mark, args.on !== false);
      return args.on === false ? "Took your mark away." : `Marked the message: ${mark}. Nothing else is needed unless you have more to say.`;
    },
  };
}
