import type { RunEndStatus } from "../../../../src/runner/protocol.js";
import type { CrewChat, CrewRoster, Turn } from "../../shared.js";
import { defineCrewFeature, type CrewFeatureContext } from "./types.js";
import { BoardStore } from "./board-store.js";
import { BOARD_INSTRUCTIONS, boardTools, shortId } from "./board-tools.js";
import {
  BOARD_LIMITS, BoardError, addCard, addComment, cardDetail, cardResult, cardTitle, findCard, isStatus, moveCard,
  type BoardActor, type BoardCard, type BoardFile, type BoardStatus,
} from "./board-model.js";

/** What the window may ask of the board. */
export interface BoardApi {
  list(): Promise<BoardCard[]>;
  create(draft: { title: string; detail?: string; ownerId?: string | null; channelId?: string | null; status?: BoardStatus }): Promise<BoardCard>;
  update(id: string, patch: { title?: string; detail?: string; ownerId?: string | null; channelId?: string | null; result?: string }): Promise<BoardCard>;
  move(id: string, status: BoardStatus, index?: number): Promise<BoardCard>;
  comment(id: string, text: string): Promise<BoardCard>;
  remove(id: string): Promise<boolean>;
  /** Asks the card's owner to work on it: the card moves to Doing and the bot gets the card as a message. */
  work(id: string): Promise<BoardCard>;
  /** Sends the failed chat a short message to try again. */
  retry(id: string): Promise<BoardCard>;
}

/** A problem card is retried at most this many times; after that the user decides. */
export const RETRY_LIMIT = BOARD_LIMITS.retries;
const USER: BoardActor = { kind: "user" };
const APP: BoardActor = { kind: "app" };
export const RETRY_MESSAGE = "Your last run stopped with an error. Try again from where you left off.";

const stores = new WeakMap<CrewFeatureContext, BoardStore>();
const storeOf = (ctx: CrewFeatureContext) => { let store = stores.get(ctx); if (!store) stores.set(ctx, store = new BoardStore(ctx)); return store; };

function checkOwner(roster: CrewRoster, id: unknown): string | null {
  if (id === undefined || id === null || id === "") return null;
  if (typeof id !== "string" || !roster.bots.some((bot) => bot.id === id)) throw new BoardError("board_bad_input", "That bot no longer exists.");
  return id;
}
function checkChannel(roster: CrewRoster, id: unknown): string | null {
  if (id === undefined || id === null || id === "") return null;
  if (typeof id !== "string" || !roster.channels.some((channel) => channel.id === id)) throw new BoardError("board_bad_input", "That channel no longer exists.");
  return id;
}

/** The message a bot gets when the user asks it to work on a card. */
export function workPrompt(card: BoardCard): string {
  const notes = card.comments.slice(-5).map((comment) => `- ${comment.text}`).join("\n");
  return [`Please work on this card from the team board [${shortId(card.id)}]: ${card.title}`, card.detail, notes && `Latest comments:\n${notes}`,
    "Move the card as you go with board_move_card, and record what you did with board_update_card."].filter(Boolean).join("\n\n");
}

/** What a finished run left behind: its last error, and whether it ended on a question to the user. */
function outcome(turns: Turn[], runId: string): { error: string | null; asked: boolean } {
  const events = turns.find((turn) => turn.id === runId)?.events ?? [];
  const error = events.findLast((event) => event.type === "error");
  const question = events.findLast((event) => event.type === "question");
  const lastText = events.flatMap((event) => event.type === "text" ? [event.delta] : []).join("").trim();
  return { error: error?.type === "error" ? error.message : null, asked: !!question || /\?\s*$/.test(lastText) };
}

const failed = (status: RunEndStatus) => status === "error" || status === "limit";
const describeFailure = (status: RunEndStatus, error: string | null) => error ?? (status === "limit" ? "It reached its step limit before finishing." : "The run stopped with an error.");

/** Where a chat lives, in the words a problem card uses. */
function where(roster: CrewRoster, chat: CrewChat): { who: string; ownerId: string | null; channelId: string | null; place: string } {
  if (chat.kind === "channel") {
    const channel = roster.channels.find((entry) => entry.id === chat.id);
    const lead = roster.bots.find((bot) => bot.id === channel?.leadId);
    return { who: lead?.name ?? "A bot", ownerId: lead?.id ?? null, channelId: channel?.id ?? null, place: `in the channel "${channel?.name ?? "unknown"}"` };
  }
  const bot = roster.bots.find((entry) => entry.id === chat.id);
  return { who: bot?.name ?? "A bot", ownerId: bot?.id ?? null, channelId: null, place: "in its own chat" };
}

/** "Wren: The model rejected this request", without a status code prefix, cut at a word near 80 characters. */
const withoutStatus = (message: string) => message.trim().replace(/^\d{3}(\s*\([a-z_]+\))?:\s*/i, "");
export function problemTitle(who: string, message: string): string {
  const line = withoutStatus(message.split("\n")[0]!) || "The run stopped with an error.";
  const title = `${who}: ${line}`;
  if (title.length <= 80) return title;
  const cut = title.slice(0, 80);
  return `${cut.slice(0, Math.max(cut.lastIndexOf(" "), 40))}...`;
}

/** A failed run that was not board work: one card per chat in Waiting on you, raised again on repeats. */
function recordProblem(board: BoardFile, roster: CrewRoster, chat: CrewChat, message: string, now: number): void {
  const open = board.cards.find((card) => card.problem && card.status !== "done" && card.problem.chat.kind === chat.kind && card.problem.chat.id === chat.id);
  const place = where(roster, chat);
  const detail = `${place.who} hit a problem ${place.place}: ${withoutStatus(message)}`.slice(0, 4000);
  if (open) {
    open.problem = { ...open.problem!, count: open.problem!.count + 1, lastAt: now };
    open.detail = detail;
    if (open.status !== "waiting") moveCard(board, open, "waiting", APP, 0, now);
    open.updatedAt = now;
    return;
  }
  const card = addCard(board, { title: problemTitle(place.who, message), detail, status: "waiting", ownerId: place.ownerId, channelId: place.channelId,
    problem: { chat: { kind: chat.kind, id: chat.id }, count: 1, retries: 0, lastAt: now } }, APP, now);
  moveCard(board, card, "waiting", APP, 0, now);
}

/** Moves a card whose run just ended: to Review, Waiting on you when it asked or failed, back to To do when stopped. */
function settleRun(board: BoardFile, card: BoardCard, status: RunEndStatus, result: { error: string | null; asked: boolean }, now: number): void {
  const kind = card.run!.kind;
  card.run = null;
  let next: BoardStatus;
  if (failed(status)) {
    next = "waiting";
    addComment(card, `The run stopped: ${describeFailure(status, result.error)}`.slice(0, 2000), APP, now);
    if (card.problem) card.problem = { ...card.problem, count: card.problem.count + 1, lastAt: now };
  } else if (status === "complete") next = result.asked ? "waiting" : kind === "retry" ? "done" : "review";
  else next = kind === "retry" ? "waiting" : "todo";
  if (next !== card.status) moveCard(board, card, next, APP, 0, now);
  card.updatedAt = now;
}

export const board = defineCrewFeature<BoardApi>({
  id: "board",
  title: "Board",
  handlers: {
    list: (ctx) => storeOf(ctx).read(),
    create: (ctx, draft) => {
      const value = (draft ?? {}) as Record<string, unknown>;
      const status = value.status === undefined ? "todo" : isStatus(value.status) ? value.status : null;
      if (!status) throw new BoardError("board_bad_input", "Unknown column.");
      const roster = ctx.roster();
      return storeOf(ctx).change((data) => addCard(data, {
        title: cardTitle(value.title), detail: cardDetail(value.detail), status, ownerId: checkOwner(roster, value.ownerId), channelId: checkChannel(roster, value.channelId),
      }, USER));
    },
    update: (ctx, id, patch) => {
      const value = (patch ?? {}) as Record<string, unknown>;
      const roster = ctx.roster();
      return storeOf(ctx).change((data) => {
        const card = findCard(data, id);
        if (value.title !== undefined) card.title = cardTitle(value.title);
        if (value.detail !== undefined) card.detail = cardDetail(value.detail);
        if (value.result !== undefined) card.result = cardResult(value.result);
        if (value.ownerId !== undefined) card.ownerId = checkOwner(roster, value.ownerId);
        if (value.channelId !== undefined) card.channelId = checkChannel(roster, value.channelId);
        card.updatedAt = Date.now();
        return card;
      });
    },
    move: (ctx, id, status, index) => {
      if (!isStatus(status)) throw new BoardError("board_bad_input", "Unknown column.");
      if (index !== undefined && (typeof index !== "number" || !Number.isFinite(index))) throw new BoardError("board_bad_input", "Bad position.");
      return storeOf(ctx).change((data) => moveCard(data, findCard(data, id), status, USER, index as number | undefined));
    },
    comment: (ctx, id, text) => storeOf(ctx).change((data) => { const card = findCard(data, id); addComment(card, text, USER); return card; }),
    remove: (ctx, id) => storeOf(ctx).change((data) => {
      findCard(data, id);
      data.cards = data.cards.filter((card) => card.id !== id);
      return true;
    }),
    work: async (ctx, id) => {
      const roster = ctx.roster();
      const card = await storeOf(ctx).change((data) => {
        const target = findCard(data, id);
        const owner = roster.bots.find((bot) => bot.id === target.ownerId);
        if (!owner) throw new BoardError("board_bad_input", "Choose an owner for this card first.");
        if (target.run) throw new BoardError("board_bad_move", `${owner.name} is already working on this card.`);
        moveCard(data, target, "doing", USER, 0);
        target.run = { conversationId: owner.conversationId, kind: "work", startedAt: Date.now() };
        return target;
      });
      start(ctx, card, { kind: "bot", id: card.ownerId! }, workPrompt(card));
      return card;
    },
    retry: async (ctx, id) => {
      const roster = ctx.roster();
      let chat: CrewChat | null = null;
      const card = await storeOf(ctx).change((data) => {
        const target = findCard(data, id);
        if (!target.problem) throw new BoardError("board_bad_input", "Only a problem card can be retried.");
        if (target.run) throw new BoardError("board_bad_move", "It is already trying again.");
        if (target.problem.retries >= RETRY_LIMIT) throw new BoardError("board_bad_move", `It was retried ${RETRY_LIMIT} times. Open the chat to see what went wrong.`);
        const record = target.problem.chat.kind === "bot" ? roster.bots.find((bot) => bot.id === target.problem!.chat.id) : roster.channels.find((entry) => entry.id === target.problem!.chat.id);
        if (!record) throw new BoardError("board_not_found", "That chat no longer exists.");
        chat = target.problem.chat;
        target.problem = { ...target.problem, retries: target.problem.retries + 1 };
        moveCard(data, target, "doing", USER, 0);
        target.run = { conversationId: record.conversationId, kind: "retry", startedAt: Date.now() };
        return target;
      });
      start(ctx, card, chat!, RETRY_MESSAGE);
      return card;
    },
  },
  instructions: () => BOARD_INSTRUCTIONS,
  tools: (plan, ctx) => boardTools(plan, storeOf(ctx), () => ctx.roster()),
  onReady: async (ctx) => {
    // Runs do not survive a restart: work that was going on when the app closed goes back to To do.
    const cards = await storeOf(ctx).read();
    if (!cards.some((card) => card.run)) return;
    await storeOf(ctx).change((data) => {
      for (const card of data.cards) if (card.run) settleRun(data, card, "interrupted", { error: null, asked: false }, Date.now());
    });
  },
  onRunEnd: async (run, ctx) => {
    const store = storeOf(ctx);
    const cards = await store.read();
    const linked = cards.some((card) => card.run?.conversationId === run.conversationId);
    if (!linked && !failed(run.status)) return;
    const turns = await ctx.app.history?.(run.conversationId).catch(() => []) ?? [];
    const result = outcome(turns, run.runId);
    const now = Date.now();
    await store.change((data) => {
      const card = data.cards.find((entry) => entry.run?.conversationId === run.conversationId);
      // Board work reports on its own card; any other failed run gets a problem card.
      if (card) settleRun(data, card, run.status, result, now);
      else recordProblem(data, ctx.roster(), run.chat, describeFailure(run.status, result.error), now);
    });
  },
  onRemoved: async (kind, record, ctx) => {
    const store = storeOf(ctx);
    if (!(await store.read()).some((card) => (kind === "bot" ? card.ownerId : card.channelId) === record.id)) return;
    await store.change((data) => {
      for (const card of data.cards) {
        if (kind === "bot" && card.ownerId === record.id) card.ownerId = null;
        if (kind === "channel" && card.channelId === record.id) card.channelId = null;
      }
    });
  },
});

/** Starts the run without holding the window's request: it may wait for a free run slot. */
function start(ctx: CrewFeatureContext, card: BoardCard, chat: CrewChat, prompt: string): void {
  void ctx.send(chat, prompt).catch(async (error: Error) => {
    const reason = error.message.replace(/^Error: /, "");
    await storeOf(ctx).change((data) => {
      const target = data.cards.find((entry) => entry.id === card.id);
      if (!target?.run) return;
      target.run = null;
      addComment(target, `Could not start: ${reason}`.slice(0, 2000), APP);
      moveCard(data, target, "waiting", APP, 0);
    }).catch(() => {});
    ctx.emit("problem", { message: `Board: ${reason}` });
  });
}
