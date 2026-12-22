import type { RunEndStatus } from "../../../../src/runner/protocol.js";
import type { CrewBot, CrewChat, RunEvent } from "../../shared.js";
import type { CrewFeatureContext } from "./types.js";
import type { BoardStore, SettingsStore } from "./board-store.js";
import { BOARD_LIMITS, addComment, column, holdOf, moveCard, type BoardActor, type BoardCard, type BoardFile, type BoardStatus } from "./board-model.js";
import { shortId } from "./board-tools.js";
import { pauseFor, type CapsReader } from "./board-caps.js";
import { unattendedStop } from "../crew/automations/unattended.js";
import { cardThreadExists, startCardThread } from "./rooms.js";

export const DISPATCH = {
  /** No automatic start (or lease check) in the first two minutes after launch, except for cards assigned since. */
  graceMs: 2 * 60_000,
  /** A start that has not begun running this long after it was sent is treated as refused. */
  leaseMs: 20_000,
  /** The first wait after a failed or refused start; it doubles with each further attempt. */
  backoffMs: 60_000,
  tickMs: 15_000,
} as const;
const APP: BoardActor = { kind: "app" };

/** Why an unattended board run should stop now, or null: the automations package's one implementation. */
export function unattendedLimit(events: readonly RunEvent[], startedAt: number, now: number): string | null {
  return unattendedStop(events, startedAt, now)?.detail ?? null;
}

/** The message a bot gets for a card: the card itself, its due date and latest comments. */
export function workPrompt(card: BoardCard, cards: readonly BoardCard[] = []): string {
  const notes = card.comments.slice(-5).map((comment) => `- ${comment.text}`).join("\n");
  // What the cards it waited for delivered, so the work picks up where they left off.
  const before = card.needs.map((id) => cards.find((entry) => entry.id === id)).filter((entry): entry is BoardCard => !!entry)
    .map((entry) => `- [${shortId(entry.id)}] ${entry.title}${entry.result ? `: ${entry.result}` : ""}`).join("\n");
  return [`Please work on this card from the team board [${shortId(card.id)}]: ${card.title}`, card.detail,
    card.dueAt && `Due ${new Date(card.dueAt).toISOString().slice(0, 10)}.`, before && `Done before it:\n${before}`, notes && `Latest comments:\n${notes}`,
    "Move the card as you go with board_move_card, and record what you did with board_update_card (its result)."].filter(Boolean).join("\n\n");
}

/** Whether a card may start on its own now (apart from the owner being free and the app's caps). */
export function startable(card: BoardCard, bots: readonly CrewBot[], launchedAt: number, now: number, cards: readonly BoardCard[] = []): CrewBot | null {
  if (card.status !== "todo" || card.run || !card.autoStart || card.attempts >= BOARD_LIMITS.attempts) return null;
  // A card that waits for others starts once they are all done.
  if (holdOf(card, cards)) return null;
  if (card.retryAt !== null && card.retryAt > now) return null;
  if (now - launchedAt < DISPATCH.graceMs && card.assignedAt < launchedAt) return null;
  return bots.find((bot) => bot.id === card.ownerId) ?? null;
}

/** Moves a card whose run ended, by how it ended. */
export function settle(card: BoardCard, board: BoardFile, status: RunEndStatus, facts: { error: string | null; asked: boolean }, now: number): void {
  const run = card.run!;
  card.run = null;
  const failed = status === "error" || status === "limit" || !!run.limit;
  let next: BoardStatus;
  if (failed) {
    const reason = run.limit ?? facts.error ?? (status === "limit" ? "It reached its step limit before finishing." : "The run stopped with an error.");
    addComment(card, `The run stopped: ${reason}`.slice(0, BOARD_LIMITS.comment), APP, now);
    if (run.auto) {
      card.attempts += 1;
      if (card.attempts < BOARD_LIMITS.attempts && !run.limit) {
        card.retryAt = now + DISPATCH.backoffMs * 2 ** (card.attempts - 1);
        next = "todo";
      } else {
        if (card.attempts >= BOARD_LIMITS.attempts) addComment(card, `Stopped after ${card.attempts} tries.`, APP, now);
        next = "waiting";
      }
    } else next = "waiting";
  } else if (status === "complete") {
    card.attempts = 0; card.retryAt = null;
    next = facts.asked ? "waiting" : card.review ? "review" : "done";
  } else next = "todo";
  if (next !== card.status) moveCard(board, card, next, APP, 0, now);
  // Leaving Waiting clears `awaiting`, so it is set after the move: the person's reply there resumes the card.
  if (next === "waiting" && facts.asked && !failed) card.awaiting = run.conversationId;
  card.updatedAt = now;
}

/**
 * Starts assigned cards without a click: one card per bot at a time, never more than the app's run
 * limit leaves room for, with retries and backoff, and watching each run nobody started by hand.
 */
export class Dispatcher {
  private timer: ReturnType<typeof setInterval> | null = null;
  private pending: Promise<void> | null = null;
  private again = false;
  readonly launchedAt: number;
  constructor(private readonly ctx: CrewFeatureContext, private readonly board: BoardStore, private readonly settings: SettingsStore,
    private readonly hooks: { tick(): Promise<void>; refused?(bot: CrewBot, reason: string): Promise<void> }, private readonly now: () => number = Date.now, private readonly caps: CapsReader | null = null) {
    this.launchedAt = now();
  }

  start(): void {
    this.timer ??= setInterval(() => this.kick(), DISPATCH.tickMs);
    this.timer.unref?.();
  }
  stop(): void { if (this.timer) clearInterval(this.timer); this.timer = null; }

  /** Runs one pass soon; passes never overlap. */
  kick(): Promise<void> {
    if (this.pending) { this.again = true; return this.pending; }
    this.pending = (async () => {
      do { this.again = false; await this.pass().catch((error: Error) => this.ctx.emit("problem", { message: `Board: ${error.message}` })); } while (this.again);
    })().finally(() => { this.pending = null; });
    return this.pending;
  }

  private busy(cards: BoardCard[], bot: CrewBot): boolean {
    // A channel card runs in its own thread, so a bot's card work is counted by owner as well as by its chat.
    return (this.ctx.app.isWorking?.(bot.conversationId) ?? false) || cards.some((card) => card.run && (card.run.conversationId === bot.conversationId || card.ownerId === bot.id));
  }

  /**
   * Where a card's work runs: a channel card whose owner is in that channel gets a thread of its
   * own there (made on its first start, kept for later starts); any other card runs in its owner's chat.
   */
  private async placeFor(card: BoardCard, bot: CrewBot): Promise<{ chat: CrewChat; conversationId: string; mention: boolean }> {
    const own = { chat: { kind: "bot" as const, id: bot.id }, conversationId: bot.conversationId, mention: false };
    const channel = card.channelId ? this.ctx.roster().channels.find((entry) => entry.id === card.channelId) : undefined;
    if (!channel || (channel.leadId !== bot.id && !channel.memberIds.includes(bot.id))) return own;
    const thread = card.threadId && await cardThreadExists(channel.id, card.threadId) ? card.threadId : await startCardThread(channel.id, card.title).catch(() => null);
    return thread ? { chat: { kind: "channel", id: channel.id, thread }, conversationId: thread, mention: true } : own;
  }

  private async pass(): Promise<void> {
    const now = this.now();
    await this.hooks.tick();
    const cards = (await this.board.read()).cards;
    // Set-aside cards whose time came back to To do, with their note.
    if (cards.some((card) => card.status === "later" && card.laterUntil !== null && card.laterUntil <= now)) {
      await this.board.change((data) => {
        for (const card of data.cards) {
          if (card.status !== "later" || card.laterUntil === null || card.laterUntil > now) continue;
          const note = card.laterNote;
          moveCard(data, card, "todo", APP, 0, now);
          card.autoStart = !!card.ownerId;
          if (note) addComment(card, `Back from Later: ${note}`, APP, now);
        }
      });
    }
    await this.watch(now);
    const { autoDispatch } = await this.settings.read();
    if (!autoDispatch) return;
    const roster = this.ctx.roster();
    const fresh = (await this.board.read()).cards;
    const slots = this.ctx.app.runSlots?.();
    const room = slots ? slots.limit - slots.active.length - slots.queued.length : 1;
    // Leave one run slot for the person's own messages when the app runs more than one.
    let allowed = slots ? Math.min(room, Math.max(1, slots.limit - 1) - fresh.filter((card) => card.run?.auto).length) : 1;
    const claimed = new Set<string>();
    let checked = false;
    for (const card of column(fresh, "todo")) {
      if (allowed <= 0) break;
      const bot = startable(card, roster.bots, this.launchedAt, now, fresh);
      if (!bot || claimed.has(bot.id) || this.busy(fresh, bot)) continue;
      // Spending is checked once a pass, and only when a card would start, so an idle board never asks the gateway.
      if (!checked) { checked = true; if (await this.paused(now)) return; }
      claimed.add(bot.id);
      allowed -= 1;
      await this.launch(card.id, bot, true);
    }
  }

  /**
   * Whether the spend limit or an empty balance holds every automatic start now. The pause is kept
   * in the settings (the board shows why) and lifts on the first pass after the limit resets or
   * credits return.
   */
  private async paused(now: number): Promise<boolean> {
    if (!this.caps) return false;
    const { dispatchPause } = await this.settings.read();
    const next = pauseFor(await this.caps(), now, dispatchPause);
    if (JSON.stringify(next) !== JSON.stringify(dispatchPause)) await this.settings.change((settings) => { settings.dispatchPause = next; });
    return next !== null;
  }

  /** Moves the card to Doing and sends it to its owner. A refused start backs off and tries again. */
  async launch(cardId: string, bot: CrewBot, auto: boolean): Promise<BoardCard> {
    const now = this.now();
    let all: BoardCard[] = [];
    const before = (await this.board.read()).cards.find((entry) => entry.id === cardId);
    if (!before) throw new Error("No card has that id.");
    const place = await this.placeFor(before, bot);
    const card = await this.board.change((data) => {
      all = data.cards;
      const target = data.cards.find((entry) => entry.id === cardId);
      if (!target) throw new Error("No card has that id.");
      if (target.run) throw new Error(`${bot.name} is already working on this card.`);
      moveCard(data, target, "doing", auto ? APP : { kind: "user" }, 0, now);
      target.run = { conversationId: place.conversationId, startedAt: now, auto };
      if (place.chat.kind === "channel") target.threadId = place.conversationId;
      if (!auto) { target.attempts = 0; target.retryAt = null; }
      return target;
    });
    // In a channel thread the owner is named, so it is the one who answers there.
    void this.ctx.send(place.chat, `${place.mention ? `@${bot.name} ` : ""}${workPrompt(card, all)}`).catch((error: Error) => this.refused(card.id, error.message.replace(/^Error: /, ""), bot));
    return card;
  }

  /** A start that never began: the card waits or backs off, and the owner's chat gets a "could not start" problem. */
  private async refused(cardId: string, reason: string, bot?: CrewBot): Promise<void> {
    const now = this.now();
    let owner: string | null = bot?.id ?? null;
    let refused = false;
    await this.board.change((data) => {
      const card = data.cards.find((entry) => entry.id === cardId);
      if (!card?.run || card.run.runId) return;
      refused = true;
      owner ??= card.ownerId;
      const auto = card.run.auto;
      card.run = null;
      addComment(card, `Could not start: ${reason}`.slice(0, BOARD_LIMITS.comment), APP, now);
      card.attempts += 1;
      if (auto && card.attempts < BOARD_LIMITS.attempts) {
        card.retryAt = now + DISPATCH.backoffMs * 2 ** (card.attempts - 1);
        moveCard(data, card, "todo", APP, undefined, now);
      } else moveCard(data, card, "waiting", APP, 0, now);
    }).catch(() => {});
    this.ctx.emit("problem", { message: `Board: ${reason}` });
    const ownerBot = refused && owner ? this.ctx.roster().bots.find((entry) => entry.id === owner) : undefined;
    if (ownerBot) await this.hooks.refused?.(ownerBot, reason).catch(() => {});
  }

  /** Lease and limits: a start that never began is refused; an unattended run past its limits is stopped. */
  private async watch(now: number): Promise<void> {
    if (now - this.launchedAt < DISPATCH.graceMs) return;
    const cards = (await this.board.read()).cards.filter((card) => card.run);
    for (const card of cards) {
      const run = card.run!;
      if (!run.runId) {
        if (now - run.startedAt > DISPATCH.leaseMs && !(this.ctx.app.isWorking?.(run.conversationId) ?? false)) await this.refused(card.id, "It did not start.");
        continue;
      }
      if (!run.auto || run.limit) continue;
      const turns = await this.ctx.app.history?.(run.conversationId).catch(() => []) ?? [];
      const events = turns.find((turn) => turn.id === run.runId)?.events ?? [];
      const limit = unattendedLimit(events, run.startedAt, now);
      if (!limit) continue;
      await this.board.change((data) => { const target = data.cards.find((entry) => entry.id === card.id); if (target?.run) target.run.limit = limit; });
      await this.ctx.app.stop?.(run.conversationId).catch(() => {});
    }
  }
}
