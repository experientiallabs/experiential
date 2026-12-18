/** Pure board data and rules, shared by the host module and the renderer (no Node imports). */
const randomUUID = () => globalThis.crypto.randomUUID();

/** The board's columns, left to right. "later" is the set-aside column, shown last. */
export const BOARD_STATUSES = ["todo", "doing", "waiting", "review", "done", "later"] as const;
export type BoardStatus = (typeof BOARD_STATUSES)[number];
export const BOARD_STATUS_LABELS: Record<BoardStatus, string> = {
  todo: "To do", doing: "Doing", waiting: "Waiting on you", review: "Review", done: "Done", later: "Later",
};

/** Who did something: the person, a bot, or the app itself (a run ended, a problem was found). */
export type BoardActor = { kind: "user" } | { kind: "bot"; id: string } | { kind: "app" };
export interface BoardComment { id: string; by: BoardActor; text: string; at: number }
export interface BoardMove { by: BoardActor; from: BoardStatus | null; to: BoardStatus; at: number }
/** A run's failure the board keeps one card for, so repeats raise the count instead of adding cards. */
export interface BoardProblem { chat: { kind: "bot" | "channel"; id: string }; count: number; retries: number; lastAt: number }
/** The bot run working on a card now: its end moves the card. */
export interface BoardRun { conversationId: string; kind: "work" | "retry"; startedAt: number }

export interface BoardCard {
  id: string;
  title: string;
  detail: string;
  status: BoardStatus;
  ownerId: string | null;
  channelId: string | null;
  createdBy: BoardActor;
  comments: BoardComment[];
  history: BoardMove[];
  /** Position within its column; smaller first. */
  order: number;
  result: string;
  problem: BoardProblem | null;
  run: BoardRun | null;
  createdAt: number;
  updatedAt: number;
}
export interface BoardFile { version: 1; cards: BoardCard[] }

export const BOARD_LIMITS = { title: 120, detail: 4000, result: 2000, comment: 2000, comments: 100, history: 100, open: 200, done: 300, retries: 2 } as const;

/** A move the state machine refuses. The message starts with the code bots and tests read. */
export class BoardError extends Error {
  constructor(readonly code: "board_bad_input" | "board_not_found" | "board_bad_move" | "board_full", message: string) {
    super(`${code}: ${message}`);
  }
}

/**
 * Where a card may go from each column. Finished work reopens to To do or Review; set-aside work
 * comes back to To do or Doing, or is dropped as Done. Everything else moves freely.
 */
const MOVES: Record<BoardStatus, readonly BoardStatus[]> = {
  todo: ["doing", "waiting", "review", "done", "later"],
  doing: ["todo", "waiting", "review", "done", "later"],
  waiting: ["todo", "doing", "review", "done", "later"],
  review: ["todo", "doing", "waiting", "done", "later"],
  done: ["todo", "review"],
  later: ["todo", "doing", "done"],
};
export function canMove(from: BoardStatus, to: BoardStatus): boolean {
  return from === to || MOVES[from].includes(to);
}
export const isStatus = (value: unknown): value is BoardStatus => typeof value === "string" && (BOARD_STATUSES as readonly string[]).includes(value);

const text = (value: unknown, limit: number, field: string, required = false): string => {
  if (value === undefined || value === null) { if (required) throw new BoardError("board_bad_input", `${field} is required.`); return ""; }
  if (typeof value !== "string") throw new BoardError("board_bad_input", `${field} must be text.`);
  const trimmed = value.trim();
  if (required && !trimmed) throw new BoardError("board_bad_input", `${field} is required.`);
  if (trimmed.length > limit) throw new BoardError("board_bad_input", `${field} is longer than ${limit} characters.`);
  return trimmed;
};
export const cardTitle = (value: unknown) => text(value, BOARD_LIMITS.title, "A title", true);
export const cardDetail = (value: unknown) => text(value, BOARD_LIMITS.detail, "The detail");
export const cardResult = (value: unknown) => text(value, BOARD_LIMITS.result, "The result");
export const commentText = (value: unknown) => text(value, BOARD_LIMITS.comment, "A comment", true);

const isActor = (value: unknown): value is BoardActor => {
  const actor = value as BoardActor | null;
  return !!actor && typeof actor === "object" && (actor.kind === "user" || actor.kind === "app" || (actor.kind === "bot" && typeof actor.id === "string"));
};
const isObject = (value: unknown): value is Record<string, unknown> => !!value && typeof value === "object" && !Array.isArray(value);
const optionalId = (value: unknown) => typeof value === "string" && value ? value : null;
const finite = (value: unknown, fallback: number) => typeof value === "number" && Number.isFinite(value) ? value : fallback;

/** One stored card, or null when it is not one: a bad card is skipped, never the whole board. */
export function readCard(value: unknown): BoardCard | null {
  if (!isObject(value) || typeof value.id !== "string" || !value.id || !isStatus(value.status) || typeof value.title !== "string" || !value.title.trim()) return null;
  const now = Date.now();
  const comments = Array.isArray(value.comments) ? value.comments.filter((entry): entry is BoardComment =>
    isObject(entry) && typeof entry.id === "string" && typeof entry.text === "string" && isActor(entry.by) && typeof entry.at === "number") : [];
  const history = Array.isArray(value.history) ? value.history.filter((entry): entry is BoardMove =>
    isObject(entry) && isStatus(entry.to) && (entry.from === null || isStatus(entry.from)) && isActor(entry.by) && typeof entry.at === "number") : [];
  const problem = isObject(value.problem) && isObject(value.problem.chat) && (value.problem.chat.kind === "bot" || value.problem.chat.kind === "channel") && typeof value.problem.chat.id === "string"
    ? { chat: { kind: value.problem.chat.kind, id: value.problem.chat.id }, count: finite(value.problem.count, 1), retries: finite(value.problem.retries, 0), lastAt: finite(value.problem.lastAt, now) } satisfies BoardProblem : null;
  const run = isObject(value.run) && typeof value.run.conversationId === "string" && (value.run.kind === "work" || value.run.kind === "retry")
    ? { conversationId: value.run.conversationId, kind: value.run.kind, startedAt: finite(value.run.startedAt, now) } satisfies BoardRun : null;
  return {
    id: value.id, title: value.title.trim().slice(0, BOARD_LIMITS.title), detail: typeof value.detail === "string" ? value.detail.slice(0, BOARD_LIMITS.detail) : "",
    status: value.status, ownerId: optionalId(value.ownerId), channelId: optionalId(value.channelId),
    createdBy: isActor(value.createdBy) ? value.createdBy : { kind: "user" },
    comments: comments.slice(-BOARD_LIMITS.comments), history: history.slice(-BOARD_LIMITS.history),
    order: finite(value.order, 0), result: typeof value.result === "string" ? value.result.slice(0, BOARD_LIMITS.result) : "",
    problem, run, createdAt: finite(value.createdAt, now), updatedAt: finite(value.updatedAt, now),
  };
}

/** The stored board. An unreadable file is an empty board; unreadable cards are left out. */
export function readBoard(value: unknown): BoardFile {
  if (!isObject(value) || !Array.isArray(value.cards)) return { version: 1, cards: [] };
  const seen = new Set<string>();
  const cards = value.cards.map(readCard).filter((card): card is BoardCard => !!card && !seen.has(card.id) && !!seen.add(card.id));
  return { version: 1, cards };
}

/** Cards of one column, in order. */
export function column(cards: readonly BoardCard[], status: BoardStatus): BoardCard[] {
  return cards.filter((card) => card.status === status).sort((a, b) => a.order - b.order || a.createdAt - b.createdAt);
}

export interface NewCard { title: string; detail: string; status: BoardStatus; ownerId: string | null; channelId: string | null; problem?: BoardProblem | null }

/** Adds a card at the end of its column. Refuses past 200 open cards; drops the oldest finished ones past 300. */
export function addCard(board: BoardFile, draft: NewCard, by: BoardActor, now = Date.now()): BoardCard {
  if (board.cards.filter((card) => card.status !== "done").length >= BOARD_LIMITS.open) {
    throw new BoardError("board_full", `The board has ${BOARD_LIMITS.open} open cards. Finish or delete some first.`);
  }
  const last = column(board.cards, draft.status).at(-1);
  const card: BoardCard = {
    id: randomUUID(), title: draft.title, detail: draft.detail, status: draft.status, ownerId: draft.ownerId, channelId: draft.channelId,
    createdBy: by, comments: [], history: [{ by, from: null, to: draft.status, at: now }], order: (last?.order ?? -1) + 1,
    result: "", problem: draft.problem ?? null, run: null, createdAt: now, updatedAt: now,
  };
  board.cards.push(card);
  return card;
}

export function findCard(board: BoardFile, id: unknown): BoardCard {
  const card = typeof id === "string" ? board.cards.find((entry) => entry.id === id) : undefined;
  if (!card) throw new BoardError("board_not_found", "No card has that id.");
  return card;
}

/**
 * Moves a card to `status` at `index` within that column (the end when left out) and renumbers the
 * column. A change of column is recorded in the card's history.
 */
export function moveCard(board: BoardFile, card: BoardCard, status: BoardStatus, by: BoardActor, index?: number, now = Date.now()): BoardCard {
  if (!canMove(card.status, status)) {
    throw new BoardError("board_bad_move", `A card in ${BOARD_STATUS_LABELS[card.status]} cannot move to ${BOARD_STATUS_LABELS[status]}.`);
  }
  const from = card.status;
  const others = column(board.cards, status).filter((entry) => entry.id !== card.id);
  const at = index === undefined ? others.length : Math.max(0, Math.min(others.length, Math.trunc(index)));
  others.splice(at, 0, card);
  others.forEach((entry, position) => { entry.order = position; });
  if (from !== status) {
    card.status = status;
    card.history = [...card.history, { by, from, to: status, at: now }].slice(-BOARD_LIMITS.history);
    if (status === "done") pruneDone(board);
  }
  card.updatedAt = now;
  return card;
}

export function addComment(card: BoardCard, value: unknown, by: BoardActor, now = Date.now()): BoardComment {
  const comment: BoardComment = { id: randomUUID(), by, text: commentText(value), at: now };
  card.comments = [...card.comments, comment].slice(-BOARD_LIMITS.comments);
  card.updatedAt = now;
  return comment;
}

function pruneDone(board: BoardFile): void {
  const done = board.cards.filter((card) => card.status === "done").sort((a, b) => b.updatedAt - a.updatedAt);
  if (done.length <= BOARD_LIMITS.done) return;
  const drop = new Set(done.slice(BOARD_LIMITS.done).map((card) => card.id));
  board.cards = board.cards.filter((card) => !drop.has(card.id));
}
