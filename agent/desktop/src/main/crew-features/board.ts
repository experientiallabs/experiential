import type { CrewChat, CrewRoster, Turn } from "../../shared.js";
import { isHandOffPrompt } from "../crew/rooms.js";
import { threadTitleOf } from "./rooms.js";
import { lstat } from "node:fs/promises";
import { cleanRelative, confined } from "./files-paths.js";
import { teamFilesDir } from "./knowledge-io.js";
import { defineCrewFeature, type CrewFeatureContext, type CrewTool } from "./types.js";
import { BoardStore, SettingsStore, type BoardSettings } from "./board-store.js";
import { shellCapsReader } from "./board-caps.js";
import { incidentNotifier } from "./board-incidents.js";
import { BOARD_INSTRUCTIONS, boardTools } from "./board-tools.js";
import { Dispatcher, settle } from "./board-dispatch.js";
import { PROBLEM_LIMITS, ProblemDesk, isOpen, runFacts, type Problem } from "./board-problems.js";
import { catchUp, changeLines, teamCatchUpRequest } from "./board-catchup.js";
import { turnText } from "./memory-sessions.js";
import {
  BoardError, addCard, addComment, assign, cardDetail, cardLabels, cardResult, cardTitle, deliver, dueTime, findCard, isStatus, moveCard, setNeeds,
  type BoardActor, type BoardCard, type BoardStatus,
} from "./board-model.js";

/** What the window may ask of the board. */
export interface BoardApi {
  list(): Promise<BoardCard[]>;
  create(draft: { title: string; detail?: string; ownerId?: string | null; channelId?: string | null; status?: BoardStatus; dueAt?: number | null; review?: boolean; labels?: string[]; needs?: string[] }): Promise<BoardCard>;
  update(id: string, patch: { title?: string; detail?: string; ownerId?: string | null; channelId?: string | null; result?: string; dueAt?: number | null; review?: boolean; laterUntil?: number | null; labels?: string[]; needs?: string[];
    /** A file of the team folder as the result (its path there); null clears it. */ resultFile?: string | null }): Promise<BoardCard>;
  move(id: string, status: BoardStatus, index?: number): Promise<BoardCard>;
  comment(id: string, text: string): Promise<BoardCard>;
  remove(id: string): Promise<boolean>;
  /** Asks the card's owner to work on it now: the card moves to Doing and the bot gets the card as a message. */
  work(id: string): Promise<BoardCard>;
  settings(): Promise<BoardSettings>;
  setSettings(patch: { autoDispatch?: boolean; reportTo?: string | null }): Promise<BoardSettings>;
  problems(): Promise<Problem[]>;
  retryProblem(id: string): Promise<Problem>;
  reportProblem(id: string, botId: string): Promise<Problem>;
  dismissProblem(id: string): Promise<Problem>;
  /** A short summary of what changed since the person last caught up; marks the board seen. */
  catchUp(): Promise<{ summary: string; changes: number; since: number }>;
  /** A request to catch a channel's lead up on the last day or week, for the person to edit and send. */
  catchUpRequest(channelId: string, span: "day" | "week"): Promise<string>;
}

const USER: BoardActor = { kind: "user" };

/** Everything one feature context runs: the stores, the problem desk and the dispatcher. */
interface Desk { board: BoardStore; settings: SettingsStore; problems: ProblemDesk; dispatcher: Dispatcher; stalled: Set<string>; now: () => number }
const desks = new WeakMap<CrewFeatureContext, Desk>();
export function deskOf(ctx: CrewFeatureContext, now: () => number = Date.now): Desk {
  let desk = desks.get(ctx);
  if (!desk) {
    const board = new BoardStore(ctx), settings = new SettingsStore(ctx);
    const problems = new ProblemDesk(ctx, settings, now, incidentNotifier(ctx), threadTitleOf);
    const stalled = new Set<string>();
    const dispatcher = new Dispatcher(ctx, board, settings, { tick: () => tick(ctx, problems, board, stalled, now),
      refused: async (bot, reason) => { await problems.record({ chat: { kind: "bot", id: bot.id }, conversationId: bot.conversationId, botId: bot.id, kind: "start", runId: null, turns: [], error: reason }); } },
      now, shellCapsReader(ctx, now));
    desks.set(ctx, desk = { board, settings, problems, dispatcher, stalled, now });
  }
  return desk;
}

/** Each pass: queued reports go out to free bots, and a run quiet for 20 minutes becomes a stalled problem. */
async function tick(ctx: CrewFeatureContext, problems: ProblemDesk, board: BoardStore, stalled: Set<string>, now: () => number): Promise<void> {
  await problems.drain();
  const active = ctx.app.runSlots?.().active ?? [];
  if (!active.length) return;
  const linked = new Set((await board.read()).cards.flatMap((card) => card.run ? [card.run.conversationId] : []));
  for (const run of active) {
    if (stalled.has(run.runId) || linked.has(run.conversationId) || problems.isReportRun(run.conversationId)) continue;
    const turns = await ctx.app.history?.(run.conversationId).catch(() => []) ?? [];
    const events = turns.find((turn) => turn.id === run.runId)?.events ?? [];
    const last = events.at(-1)?.ts;
    if (last === undefined || now() - last < PROBLEM_LIMITS.stallMs) continue;
    const chat = ctx.chatFor(run.conversationId);
    if (!chat) continue;
    stalled.add(run.runId);
    await problems.record({ chat, conversationId: run.conversationId, botId: speakerOf(ctx.roster(), chat), kind: "stalled", runId: run.runId, turns,
      error: `No activity for ${PROBLEM_LIMITS.stallMs / 60_000} minutes; it is still running.` });
  }
}

/** Whether a run was work another bot handed over (coordinate_bots): that bot hears of its failure, Problems does not. */
function handedOff(turns: Turn[], runId: string): boolean {
  const start = turns.find((turn) => turn.id === runId)?.events.find((event) => event.type === "run_start");
  return start?.type === "run_start" && isHandOffPrompt(start.prompt);
}

function speakerOf(roster: CrewRoster, chat: CrewChat): string | null {
  return chat.kind === "bot" ? chat.id : roster.channels.find((entry) => entry.id === chat.id)?.leadId ?? null;
}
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
/** A file that exists in the team folder, by its path there. */
async function teamFile(ctx: CrewFeatureContext, value: unknown): Promise<string> {
  const path = cleanRelative(value);
  if (!path) throw new BoardError("board_bad_input", "Choose a file of the team folder.");
  const info = await lstat(await confined(teamFilesDir(ctx), path)).catch(() => null);
  if (!info?.isFile()) throw new BoardError("board_not_found", "That file is not in the team folder.");
  return path;
}
const optionalTime = (value: unknown) => value === null ? null : dueTime(value);
const idList = (value: unknown): string[] => {
  if (!Array.isArray(value) || value.some((id) => typeof id !== "string")) throw new BoardError("board_bad_input", "Choose the cards it waits for.");
  return value as string[];
};

/** A tool for the bot a problem was reported to: resume the failed chat where it stopped. */
function retryTool(ctx: CrewFeatureContext, speakerId: string): CrewTool {
  return {
    name: "problem_retry",
    description: "Retry a teammate's chat whose last run failed, exactly where it stopped. Only for a problem reported to you (its id is in the report); refused when that chat is working, was retried twice, or ran again since.",
    parameters: { type: "object", additionalProperties: false, required: ["id"], properties: {
      id: { type: "string", description: "The problem's id from the report." },
      note: { type: "string", description: "A short note for the teammate: what to do differently." },
    } },
    approval: "never",
    run: async (args) => {
      if (typeof args.id !== "string" || args.id.length < 6) throw new Error("Give the problem's id from the report.");
      const problem = await deskOf(ctx).problems.retry(args.id, typeof args.note === "string" ? args.note.slice(0, 1000) : "", { botId: speakerId });
      return `Retrying the chat (try ${problem.retries} of ${PROBLEM_LIMITS.retries}).`;
    },
  };
}

export const board = defineCrewFeature<BoardApi>({
  id: "board",
  title: "Board",
  handlers: {
    list: async (ctx) => (await deskOf(ctx).board.read()).cards,
    create: (ctx, draft) => {
      const value = (draft ?? {}) as Record<string, unknown>;
      const status = value.status === undefined ? "todo" : isStatus(value.status) ? value.status : null;
      if (!status) throw new BoardError("board_bad_input", "Unknown column.");
      const roster = ctx.roster();
      const card = deskOf(ctx).board.change((data) => {
        const added = addCard(data, {
          title: cardTitle(value.title), detail: cardDetail(value.detail), status, ownerId: checkOwner(roster, value.ownerId), channelId: checkChannel(roster, value.channelId),
          dueAt: optionalTime(value.dueAt), review: value.review !== false, labels: cardLabels(value.labels),
        }, USER);
        if (value.needs !== undefined) setNeeds(data, added, idList(value.needs));
        return added;
      });
      void card.then(() => deskOf(ctx).dispatcher.kick(), () => {});
      return card;
    },
    update: async (ctx, id, patch) => {
      const value = (patch ?? {}) as Record<string, unknown>;
      const roster = ctx.roster();
      const resultFile = value.resultFile === undefined ? undefined : value.resultFile === null ? null : await teamFile(ctx, value.resultFile);
      const card = deskOf(ctx).board.change((data) => {
        const target = findCard(data, id);
        if (value.title !== undefined) target.title = cardTitle(value.title);
        if (value.detail !== undefined) target.detail = cardDetail(value.detail);
        if (value.result !== undefined) deliver(target, cardResult(value.result), USER);
        if (value.ownerId !== undefined) assign(target, checkOwner(roster, value.ownerId));
        if (value.channelId !== undefined) target.channelId = checkChannel(roster, value.channelId);
        if (value.dueAt !== undefined) target.dueAt = optionalTime(value.dueAt);
        if (value.review !== undefined) target.review = value.review !== false;
        if (value.labels !== undefined) target.labels = cardLabels(value.labels);
        if (value.needs !== undefined) setNeeds(data, target, idList(value.needs));
        if (resultFile !== undefined) target.resultFile = resultFile;
        if (value.laterUntil !== undefined) {
          if (target.status !== "later") throw new BoardError("board_bad_input", "Only a card in Later comes back at a time.");
          target.laterUntil = optionalTime(value.laterUntil);
        }
        target.updatedAt = Date.now();
        return target;
      });
      void card.then(() => deskOf(ctx).dispatcher.kick(), () => {});
      return card;
    },
    move: (ctx, id, status, index) => {
      if (!isStatus(status)) throw new BoardError("board_bad_input", "Unknown column.");
      if (index !== undefined && (typeof index !== "number" || !Number.isFinite(index))) throw new BoardError("board_bad_input", "Bad position.");
      const card = deskOf(ctx).board.change((data) => {
        const target = findCard(data, id);
        moveCard(data, target, status, USER, index as number | undefined);
        // The person putting a card back in To do hands it to its owner again.
        if (status === "todo" && target.ownerId) { target.autoStart = true; target.attempts = 0; target.retryAt = null; }
        return target;
      });
      void card.then(() => deskOf(ctx).dispatcher.kick(), () => {});
      return card;
    },
    comment: (ctx, id, text) => deskOf(ctx).board.change((data) => { const card = findCard(data, id); addComment(card, text, USER); return card; }),
    remove: (ctx, id) => deskOf(ctx).board.change((data) => {
      findCard(data, id);
      data.cards = data.cards.filter((card) => card.id !== id);
      // Cards that waited for it no longer do.
      for (const card of data.cards) if (card.needs.includes(id as string)) card.needs = card.needs.filter((need) => need !== id);
      return true;
    }),
    work: async (ctx, id) => {
      const desk = deskOf(ctx);
      const card = findCard(await desk.board.read(), id);
      const owner = ctx.roster().bots.find((bot) => bot.id === card.ownerId);
      if (!owner) throw new BoardError("board_bad_input", "Choose an owner for this card first.");
      return desk.dispatcher.launch(card.id, owner, false);
    },
    settings: (ctx) => deskOf(ctx).settings.read(),
    setSettings: async (ctx, patch) => {
      const value = (patch ?? {}) as Record<string, unknown>;
      const reportTo = value.reportTo === undefined ? undefined : checkOwner(ctx.roster(), value.reportTo);
      const next = await deskOf(ctx).settings.change((settings) => {
        if (value.autoDispatch !== undefined) settings.autoDispatch = value.autoDispatch === true;
        if (reportTo !== undefined) settings.reportTo = reportTo;
        return settings;
      });
      void deskOf(ctx).dispatcher.kick();
      return next;
    },
    problems: async (ctx) => (await deskOf(ctx).problems.store.read()).problems,
    retryProblem: (ctx, id) => { if (typeof id !== "string") throw new Error("Unknown problem."); return deskOf(ctx).problems.retry(id); },
    reportProblem: (ctx, id, botId) => {
      if (typeof id !== "string" || typeof botId !== "string") throw new Error("Unknown problem.");
      return deskOf(ctx).problems.report(id, checkOwner(ctx.roster(), botId)!);
    },
    dismissProblem: (ctx, id) => { if (typeof id !== "string") throw new Error("Unknown problem."); return deskOf(ctx).problems.dismiss(id); },
    catchUp: async (ctx) => {
      const desk = deskOf(ctx);
      const [settings, board, problems] = await Promise.all([desk.settings.read(), desk.board.read(), desk.problems.store.read()]);
      const lines = changeLines(ctx.roster(), board.cards, problems.problems, settings.lastSeenAt);
      const summary = await catchUp(ctx, lines);
      const now = Date.now();
      await desk.settings.change((value) => { value.lastSeenAt = now; });
      return { summary, changes: lines.length, since: settings.lastSeenAt };
    },
    catchUpRequest: async (ctx, channelId, span) => {
      const channel = ctx.roster().channels.find((entry) => entry.id === channelId);
      if (!channel) throw new Error("This channel no longer exists.");
      if (span !== "day" && span !== "week") throw new Error("Choose the last day or the last week.");
      const since = Date.now() - (span === "day" ? 1 : 7) * 24 * 60 * 60_000;
      const desk = deskOf(ctx);
      const [board, problems] = await Promise.all([desk.board.read(), desk.problems.store.read()]);
      const turns = (await ctx.history(channel.conversationId).catch(() => [])).map(turnText);
      return teamCatchUpRequest(channel, changeLines(ctx.roster(), board.cards, problems.problems, since), turns, since, span);
    },
  },
  instructions: () => BOARD_INSTRUCTIONS,
  tools: (plan, ctx) => [...boardTools(plan, deskOf(ctx).board, () => ctx.roster()), retryTool(ctx, plan.speaker.id)],
  onReady: async (ctx) => {
    const desk = deskOf(ctx);
    // Runs do not survive a restart: work that was going on when the app closed goes back to To do.
    if ((await desk.board.read()).cards.some((card) => card.run)) {
      await desk.board.change((data) => {
        for (const card of data.cards) if (card.run) settle(card, data, "interrupted", { error: null, asked: false }, desk.now());
      });
    }
    if ((await desk.problems.store.read()).problems.some((problem) => problem.status === "retrying" || problem.status === "reported")) {
      await desk.problems.store.change((file) => { for (const problem of file.problems) if (problem.status === "retrying" || problem.status === "reported") problem.status = "open"; });
    }
    desk.dispatcher.start();
  },
  onRunStart: async (run, ctx) => {
    const desk = deskOf(ctx);
    await desk.problems.reportStarted(run.conversationId, run.runId);
    const cards = (await desk.board.read()).cards;
    const linked = cards.find((card) => card.run?.conversationId === run.conversationId && !card.run.runId);
    const answered = !linked && !cards.some((card) => card.run?.conversationId === run.conversationId)
      ? cards.find((card) => card.status === "waiting" && card.awaiting === run.conversationId) : undefined;
    if (!linked && !answered) return;
    await desk.board.change((data) => {
      const card = data.cards.find((entry) => entry.id === (linked ?? answered)!.id);
      if (!card) return;
      if (linked && card.run) { card.run.runId = run.runId; return; }
      // The person answered the card's question in its chat: the card is worked on again.
      moveCard(data, card, "doing", USER, 0);
      card.run = { conversationId: run.conversationId, startedAt: Date.now(), auto: false, runId: run.runId };
      addComment(card, "You answered in the chat.", { kind: "app" });
    });
  },
  onRunEnd: async (run, ctx) => {
    const desk = deskOf(ctx);
    const failed = run.status === "error" || run.status === "limit";
    const cards = (await desk.board.read()).cards;
    const linked = cards.find((card) => card.run?.conversationId === run.conversationId);
    const reportTurn = await desk.problems.ended(run.chat, run.conversationId, run.status === "complete", run.runId);
    const turns = linked || failed ? await ctx.app.history?.(run.conversationId).catch(() => []) ?? [] : [];
    if (linked) {
      const facts = runFacts(turns, run.runId);
      await desk.board.change((data) => {
        const card = data.cards.find((entry) => entry.id === linked.id);
        if (card?.run) settle(card, data, run.status, facts, desk.now());
      });
    } else if (failed && !reportTurn && !handedOff(turns, run.runId)) {
      // Board work reports on its own card and report turns never report themselves: anything else is a problem.
      await desk.problems.record({ chat: run.chat, conversationId: run.conversationId, botId: speakerOf(ctx.roster(), run.chat), kind: "failed", runId: run.runId, turns,
        error: run.status === "limit" ? "It reached its step limit before finishing." : "The run stopped with an error." });
    }
    await desk.dispatcher.kick();
  },
  onRemoved: async (kind, record, ctx) => {
    const desk = deskOf(ctx);
    if ((await desk.board.read()).cards.some((card) => (kind === "bot" ? card.ownerId : card.channelId) === record.id)) {
      await desk.board.change((data) => {
        for (const card of data.cards) {
          if (kind === "bot" && card.ownerId === record.id) assign(card, null);
          if (kind === "channel" && card.channelId === record.id) card.channelId = null;
        }
      });
    }
    const problems = (await desk.problems.store.read()).problems;
    if (problems.some((problem) => isOpen(problem) && problem.chat.kind === kind && problem.chat.id === record.id)) {
      await desk.problems.store.change((file) => { for (const problem of file.problems) if (problem.chat.kind === kind && problem.chat.id === record.id) problem.status = "dismissed"; });
    }
    if (kind === "bot" && (await desk.settings.read()).reportTo === record.id) await desk.settings.change((value) => { value.reportTo = null; });
  },
});
