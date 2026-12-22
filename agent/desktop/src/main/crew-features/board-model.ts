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
/** One delivered result; a newer delivery keeps the earlier ones as versions. */
export interface BoardDelivery { text: string; by: BoardActor; at: number }
/**
 * The bot run working on a card now: its end moves the card. `auto` runs were started by the
 * board itself (nobody watching), so they carry the unattended limits; `runId` is set once the run
 * actually starts; `limit` is why the board stopped it.
 */
export interface BoardRun { conversationId: string; startedAt: number; auto: boolean; runId?: string; limit?: string }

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
  /** Who delivered the result, and when. */
  resultBy: BoardActor | null;
  resultAt: number | null;
  /** Earlier results, newest last. */
  versions: BoardDelivery[];
  run: BoardRun | null;
  /** When it is due (a date the person set), or null. */
  dueAt: number | null;
  /** Finished work waits in Review for the person's approval; without it, it goes straight to Done. */
  review: boolean;
  /** Failed or refused automatic starts since the last success or manual start. */
  attempts: number;
  /** No automatic start before this time (a backoff after a failure). */
  retryAt: number | null;
  /** A card set aside in Later comes back to To do at this time, with this note. */
  laterUntil: number | null;
  laterNote: string;
  /** How many times it was set aside; the 21st time fails it. */
  laterCount: number;
  /** Starts its owner's work without a click when it is in To do (assigned by the person or another bot). */
  autoStart: boolean;
  /** When its owner last changed: a card assigned since the app started skips the restart grace. */
  assignedAt: number;
  /** The conversation whose question the card waits on: the person's reply there resumes it. */
  awaiting: string | null;
  /** Cards that must be done before this one starts (ids, at most 10, never a loop). */
  needs: string[];
  /** Short words that group cards (at most 12). */
  labels: string[];
  /** A channel card's own thread in that channel: its work runs there, not in the main thread. */
  threadId: string | null;
  /** A file of the team folder delivered as the result (its path there), beside the result's text. */
  resultFile: string | null;
  createdAt: number;
  updatedAt: number;
}
export interface BoardFile { version: 1; cards: BoardCard[] }

export const BOARD_LIMITS = {
  title: 120, detail: 4000, result: 2000, comment: 2000, comments: 100, history: 100, open: 200, done: 300, versions: 10,
  /** Automatic starts that may fail before the card stops and waits for the person. */
  attempts: 3, laters: 20, laterMinutes: 1440,
  needs: 10, labels: 12, label: 30,
  /** Cards one board_add_card call may add. */
  batch: 15,
} as const;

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

/** Labels as typed: trimmed, without duplicates (any case), at most 12 of up to 30 characters. */
export function cardLabels(value: unknown): string[] {
  if (value === undefined || value === null) return [];
  if (!Array.isArray(value)) throw new BoardError("board_bad_input", "Labels must be a list of words.");
  const out: string[] = [];
  for (const entry of value) {
    const label = text(entry, BOARD_LIMITS.label, "A label", true);
    if (!out.some((seen) => seen.toLowerCase() === label.toLowerCase())) out.push(label);
  }
  if (out.length > BOARD_LIMITS.labels) throw new BoardError("board_bad_input", `A card has at most ${BOARD_LIMITS.labels} labels.`);
  return out;
}

/**
 * Sets what `card` waits for: existing cards, at most 10, never itself and never a loop (a card that
 * already waits, directly or not, for this one).
 */
export function setNeeds(board: BoardFile, card: BoardCard, ids: readonly string[]): void {
  const unique = [...new Set(ids)];
  if (unique.length > BOARD_LIMITS.needs) throw new BoardError("board_bad_input", `A card waits for at most ${BOARD_LIMITS.needs} cards.`);
  for (const id of unique) {
    if (id === card.id) throw new BoardError("board_bad_input", "A card cannot wait for itself.");
    if (!board.cards.some((entry) => entry.id === id)) throw new BoardError("board_not_found", "A card it waits for does not exist.");
    if (waitsFor(board, id, card.id)) {
      const title = board.cards.find((entry) => entry.id === id)!.title;
      throw new BoardError("board_bad_input", `"${title}" already waits for "${card.title}", so "${card.title}" cannot wait for it.`);
    }
  }
  card.needs = unique;
}

/** Whether `from` waits, directly or through other cards, for `target`. */
export function waitsFor(board: BoardFile, from: string, target: string): boolean {
  const seen = new Set<string>();
  const stack = [from];
  while (stack.length) {
    const id = stack.pop()!;
    if (id === target) return true;
    if (seen.has(id)) continue;
    seen.add(id);
    stack.push(...board.cards.find((entry) => entry.id === id)?.needs ?? []);
  }
  return false;
}

/**
 * What holds a card back: the first card it waits for that is not done. "blocked" when that card is
 * stuck (waiting on the person, or set aside), "waiting" while it is still to do or in progress.
 */
export function holdOf(card: BoardCard, cards: readonly BoardCard[]): { kind: "waiting" | "blocked"; card: BoardCard } | null {
  const open = card.needs.map((id) => cards.find((entry) => entry.id === id)).filter((entry): entry is BoardCard => !!entry && entry.status !== "done");
  const stuck = open.find((entry) => entry.status === "waiting" || entry.status === "later");
  if (stuck) return { kind: "blocked", card: stuck };
  return open[0] ? { kind: "waiting", card: open[0] } : null;
}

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
  const run = isObject(value.run) && typeof value.run.conversationId === "string"
    ? { conversationId: value.run.conversationId, startedAt: finite(value.run.startedAt, now), auto: value.run.auto === true,
      ...(typeof value.run.runId === "string" ? { runId: value.run.runId } : {}), ...(typeof value.run.limit === "string" ? { limit: value.run.limit } : {}) } satisfies BoardRun : null;
  const versions = Array.isArray(value.versions) ? value.versions.filter((entry): entry is BoardDelivery =>
    isObject(entry) && typeof entry.text === "string" && isActor(entry.by) && typeof entry.at === "number") : [];
  const optionalTime = (entry: unknown) => typeof entry === "number" && Number.isFinite(entry) ? entry : null;
  return {
    id: value.id, title: value.title.trim().slice(0, BOARD_LIMITS.title), detail: typeof value.detail === "string" ? value.detail.slice(0, BOARD_LIMITS.detail) : "",
    status: value.status, ownerId: optionalId(value.ownerId), channelId: optionalId(value.channelId),
    createdBy: isActor(value.createdBy) ? value.createdBy : { kind: "user" },
    comments: comments.slice(-BOARD_LIMITS.comments), history: history.slice(-BOARD_LIMITS.history),
    order: finite(value.order, 0), result: typeof value.result === "string" ? value.result.slice(0, BOARD_LIMITS.result) : "",
    resultBy: isActor(value.resultBy) ? value.resultBy : null, resultAt: optionalTime(value.resultAt),
    versions: versions.slice(-BOARD_LIMITS.versions), run, dueAt: optionalTime(value.dueAt), review: value.review !== false,
    attempts: finite(value.attempts, 0), retryAt: optionalTime(value.retryAt), laterUntil: optionalTime(value.laterUntil),
    laterNote: typeof value.laterNote === "string" ? value.laterNote.slice(0, BOARD_LIMITS.comment) : "", laterCount: finite(value.laterCount, 0),
    autoStart: value.autoStart === true, assignedAt: finite(value.assignedAt, finite(value.createdAt, now)), awaiting: optionalId(value.awaiting),
    needs: Array.isArray(value.needs) ? [...new Set(value.needs.filter((id): id is string => typeof id === "string" && !!id && id !== value.id))].slice(0, BOARD_LIMITS.needs) : [],
    threadId: optionalId(value.threadId), resultFile: typeof value.resultFile === "string" && value.resultFile ? value.resultFile.slice(0, 1024) : null,
    labels: Array.isArray(value.labels) ? value.labels.filter((label): label is string => typeof label === "string" && !!label.trim()).map((label) => label.trim().slice(0, BOARD_LIMITS.label)).slice(0, BOARD_LIMITS.labels) : [],
    createdAt: finite(value.createdAt, now), updatedAt: finite(value.updatedAt, now),
  };
}

/** The stored board. An unreadable file is an empty board; unreadable cards are left out. */
export function readBoard(value: unknown): BoardFile {
  if (!isObject(value) || !Array.isArray(value.cards)) return { version: 1, cards: [] };
  const seen = new Set<string>();
  const cards = value.cards.map(readCard).filter((card): card is BoardCard => !!card && !seen.has(card.id) && !!seen.add(card.id));
  // A card waits only for cards that still exist.
  for (const card of cards) card.needs = card.needs.filter((id) => seen.has(id));
  return { version: 1, cards };
}

/** Cards of one column, in order. */
export function column(cards: readonly BoardCard[], status: BoardStatus): BoardCard[] {
  return cards.filter((card) => card.status === status).sort((a, b) => a.order - b.order || a.createdAt - b.createdAt);
}

export interface NewCard { title: string; detail: string; status: BoardStatus; ownerId: string | null; channelId: string | null; dueAt?: number | null; review?: boolean; autoStart?: boolean; labels?: string[] }

/** Adds a card at the end of its column. Refuses past 200 open cards; drops the oldest finished ones past 300. */
export function addCard(board: BoardFile, draft: NewCard, by: BoardActor, now = Date.now()): BoardCard {
  if (board.cards.filter((card) => card.status !== "done").length >= BOARD_LIMITS.open) {
    throw new BoardError("board_full", `The board has ${BOARD_LIMITS.open} open cards. Finish or delete some first.`);
  }
  const last = column(board.cards, draft.status).at(-1);
  const card: BoardCard = {
    id: randomUUID(), title: draft.title, detail: draft.detail, status: draft.status, ownerId: draft.ownerId, channelId: draft.channelId,
    createdBy: by, comments: [], history: [{ by, from: null, to: draft.status, at: now }], order: (last?.order ?? -1) + 1,
    result: "", resultBy: null, resultAt: null, versions: [], run: null, dueAt: draft.dueAt ?? null, review: draft.review ?? true, attempts: 0, retryAt: null,
    laterUntil: null, laterNote: "", laterCount: 0, autoStart: (draft.autoStart ?? true) && !!draft.ownerId, assignedAt: now, awaiting: null, needs: [], labels: draft.labels ?? [], threadId: null, resultFile: null, createdAt: now, updatedAt: now,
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
    if (from === "later") { card.laterUntil = null; card.laterNote = ""; }
    if (from === "waiting") card.awaiting = null;
    if (status === "later") {
      if (card.laterCount >= BOARD_LIMITS.laters) throw new BoardError("board_bad_move", `It was set aside ${BOARD_LIMITS.laters} times already; finish it, hand it on or delete it.`);
      card.laterCount += 1;
    }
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

/** Records a new result, keeping the previous one as an earlier version. */
export function deliver(card: BoardCard, text: string, by: BoardActor, now = Date.now()): void {
  if (card.result && card.result !== text) card.versions = [...card.versions, { text: card.result, by: card.resultBy ?? by, at: card.resultAt ?? card.updatedAt }].slice(-BOARD_LIMITS.versions);
  card.result = text;
  card.resultBy = text ? by : null;
  card.resultAt = text ? now : null;
  card.updatedAt = now;
}

/**
 * Changes the owner; a new owner restarts the automatic-start count. `autoStart` is false when a
 * bot takes a card for itself (it is tracking its own work, not handing it on).
 */
export function assign(card: BoardCard, ownerId: string | null, autoStart = true, now = Date.now()): void {
  if (card.ownerId === ownerId) return;
  card.ownerId = ownerId;
  card.autoStart = autoStart && !!ownerId;
  card.assignedAt = now;
  card.attempts = 0;
  card.retryAt = null;
}

/** A date the person or a bot typed: an ISO date or date-time. Null clears it. */
export function dueTime(value: unknown): number | null {
  if (value === undefined || value === null || value === "") return null;
  const time = typeof value === "number" ? value : typeof value === "string" ? Date.parse(value) : Number.NaN;
  if (!Number.isFinite(time)) throw new BoardError("board_bad_input", "The due date must be a date like 2026-12-31.");
  return time;
}
