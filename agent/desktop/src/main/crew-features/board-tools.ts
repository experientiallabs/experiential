import type { CrewBot, CrewRoster } from "../../shared.js";
import type { CrewTool, CrewRunPlan } from "./types.js";
import type { BoardStore } from "./board-store.js";
import {
  BOARD_LIMITS, BOARD_STATUS_LABELS, BOARD_STATUSES, BoardError, addCard, addComment, assign, cardDetail, cardResult, cardTitle, column, commentText, deliver, dueTime, isStatus, moveCard,
  type BoardActor, type BoardCard, type BoardFile, type BoardStatus,
} from "./board-model.js";

/** How tools and transcripts name a card: the first eight characters of its id. */
export const shortId = (id: string) => id.slice(0, 8);
const LIST_LINES = 60;

/** A card by its full id or an unambiguous start of it (at least six characters). */
export function cardByRef(board: BoardFile, ref: unknown): BoardCard {
  if (typeof ref !== "string" || ref.trim().length < 6) throw new BoardError("board_bad_input", "Give the card's id from board_list.");
  const value = ref.trim().toLowerCase();
  const matches = board.cards.filter((card) => card.id === value || card.id.startsWith(value));
  if (matches.length !== 1) throw new BoardError(matches.length ? "board_bad_input" : "board_not_found", matches.length ? "That id matches more than one card; give more of it." : "No card has that id.");
  return matches[0]!;
}

/** A bot by name or id, or null for "nobody". */
export function botByRef(roster: CrewRoster, ref: unknown): CrewBot | null {
  if (ref === undefined || ref === null || ref === "") return null;
  if (typeof ref !== "string") throw new BoardError("board_bad_input", "The owner must be a bot's name.");
  const value = ref.trim().replace(/^@/, "").toLowerCase();
  const bot = roster.bots.find((entry) => entry.id === value || entry.name.toLowerCase() === value);
  if (!bot) throw new BoardError("board_bad_input", `No bot is named "${ref}". Owners: ${roster.bots.map((entry) => entry.name).join(", ") || "none"}.`);
  return bot;
}

/** One line per card, the shape every tool answers with. */
export function cardLine(card: BoardCard, roster: CrewRoster): string {
  const owner = roster.bots.find((bot) => bot.id === card.ownerId)?.name ?? "nobody";
  const channel = roster.channels.find((entry) => entry.id === card.channelId)?.name;
  return `[${shortId(card.id)}] ${card.title} · ${BOARD_STATUS_LABELS[card.status]} · ${owner}${channel ? ` · #${channel}` : ""}`;
}

const statusSchema = { type: "string", enum: [...BOARD_STATUSES], description: "todo, doing, waiting (waiting on the user), review, done or later (set aside)." };
const idSchema = { type: "string", description: "The card's id from board_list (the first eight characters are enough)." };

/**
 * The board's tools. Their names, descriptions and schemas never depend on the board's contents,
 * so a conversation's tool list stays byte-identical from run to run.
 */
export function boardTools(plan: CrewRunPlan, store: BoardStore, roster: () => CrewRoster): CrewTool[] {
  const me: BoardActor = { kind: "bot", id: plan.speaker.id };
  const line = (card: BoardCard) => cardLine(card, roster());
  return [
    {
      name: "board_add_card",
      description: "Add a card to the team board for a piece of work to track. The card is yours unless you name another bot as its owner. Only add cards for real, separate pieces of work; never for small requests you can answer now.",
      parameters: { type: "object", additionalProperties: false, required: ["title"], properties: {
        title: { type: "string", description: "Short title, up to 120 characters." },
        detail: { type: "string", description: "What needs doing, with enough context for whoever picks it up." },
        owner: { type: "string", description: "Name of the bot who owns the card. Leave out to own it yourself." },
        status: { ...statusSchema, description: "Column to start in; todo when left out." },
        due: { type: "string", description: "Due date, like 2026-12-31." },
        review: { type: "boolean", description: "Whether the user approves the result before it is done (true when left out)." },
      } },
      approval: "never",
      run: async (args) => {
        const owner = args.owner === undefined ? plan.speaker : botByRef(roster(), args.owner);
        const status: BoardStatus = args.status === undefined ? "todo" : isStatus(args.status) ? args.status : badStatus();
        // A card handed to another bot starts its work; a card a bot adds for itself only tracks it.
        const card = await store.change((board) => addCard(board, { title: cardTitle(args.title), detail: cardDetail(args.detail), status, ownerId: owner?.id ?? null,
          channelId: plan.channel?.id ?? null, dueAt: dueTime(args.due), review: args.review !== false, autoStart: owner?.id !== plan.speaker.id }, me));
        return `Added card ${line(card)}`;
      },
    },
    {
      name: "board_list",
      description: `List the team board's cards by column, up to ${LIST_LINES} lines. Use it when asked where the work stands; show the result as a short summary, not the raw list.`,
      parameters: { type: "object", additionalProperties: false, properties: {
        status: { ...statusSchema, description: "Only this column." },
        owner: { type: "string", description: "Only cards of this bot (a name, or \"me\")." },
        here: { type: "boolean", description: "Only cards of the channel you are in." },
      } },
      readOnly: true,
      approval: "never",
      run: async (args) => {
        if (args.status !== undefined && !isStatus(args.status)) badStatus();
        const owner = args.owner === "me" ? plan.speaker : args.owner === undefined ? null : botByRef(roster(), args.owner);
        const cards = (await store.read()).cards.filter((card) => (!owner || card.ownerId === owner.id) && (args.here !== true || card.channelId === (plan.channel?.id ?? null)));
        const lines: string[] = [];
        let shown = 0;
        for (const status of BOARD_STATUSES) {
          if (args.status !== undefined && status !== args.status) continue;
          const cardsHere = column(cards, status);
          if (!cardsHere.length) continue;
          lines.push(`${BOARD_STATUS_LABELS[status]} (${cardsHere.length})`);
          for (const card of cardsHere) { if (lines.length >= LIST_LINES - 1) break; lines.push(`- ${line(card)}`); shown += 1; }
          if (lines.length >= LIST_LINES - 1) break;
        }
        if (!cards.length) return "The board has no matching cards.";
        if (shown < cards.length && args.status === undefined) lines.push(`(${cards.length - shown} more not shown; filter by status or owner.)`);
        return lines.join("\n");
      },
    },
    {
      name: "board_move_card",
      description: "Move a card to another column: doing when you start it, review when it is ready for the user to check, waiting when you need the user, later to set it aside (with until_minutes it comes back to To do and to its owner then), done when finished.",
      parameters: { type: "object", additionalProperties: false, required: ["id", "status"], properties: {
        id: idSchema, status: statusSchema, note: { type: "string", description: "Optional comment saying why; for later, what to do when it comes back." },
        until_minutes: { type: "integer", minimum: 1, maximum: BOARD_LIMITS.laterMinutes, description: "For later: minutes until it comes back." },
      } },
      approval: "never",
      run: async (args) => {
        if (!isStatus(args.status)) badStatus();
        const minutes = args.until_minutes;
        if (minutes !== undefined && (args.status !== "later" || typeof minutes !== "number" || !Number.isInteger(minutes) || minutes < 1 || minutes > BOARD_LIMITS.laterMinutes)) {
          throw new BoardError("board_bad_input", `until_minutes is a whole number from 1 to ${BOARD_LIMITS.laterMinutes}, with status later.`);
        }
        const card = await store.change((board) => {
          const target = cardByRef(board, args.id);
          moveCard(board, target, args.status as BoardStatus, me);
          const note = typeof args.note === "string" ? args.note.trim() : "";
          if (args.status === "later") {
            target.laterUntil = typeof minutes === "number" ? Date.now() + minutes * 60_000 : null;
            target.laterNote = note ? commentText(note) : "";
          }
          if (note) addComment(target, note, me);
          return target;
        });
        return `Moved card ${line(card)}`;
      },
    },
    {
      name: "board_update_card",
      description: "Change a card's title, detail or owner, or record its result (what was done, up to 2,000 characters).",
      parameters: { type: "object", additionalProperties: false, required: ["id"], properties: {
        id: idSchema, title: { type: "string" }, detail: { type: "string" },
        owner: { type: "string", description: "Name of the bot who should own it (handing it to another bot starts its work); an empty string for nobody." },
        result: { type: "string", description: "What was done, shown on the card. A new result keeps the earlier one as a version." },
        due: { type: "string", description: "Due date, like 2026-12-31; an empty string clears it." },
      } },
      approval: "never",
      run: async (args) => {
        const card = await store.change((board) => {
          const target = cardByRef(board, args.id);
          if (args.title !== undefined) target.title = cardTitle(args.title);
          if (args.detail !== undefined) target.detail = cardDetail(args.detail);
          if (args.result !== undefined) deliver(target, cardResult(args.result), me);
          if (args.due !== undefined) target.dueAt = dueTime(args.due);
          if (args.owner !== undefined) { const owner = botByRef(roster(), args.owner)?.id ?? null; assign(target, owner, owner !== plan.speaker.id); }
          target.updatedAt = Date.now();
          return target;
        });
        return `Updated card ${line(card)}`;
      },
    },
    {
      name: "board_comment",
      description: "Add a comment to a card: progress, a question for the user, or a note for the next bot.",
      parameters: { type: "object", additionalProperties: false, required: ["id", "text"], properties: { id: idSchema, text: { type: "string" } } },
      approval: "never",
      run: async (args) => {
        const card = await store.change((board) => { const target = cardByRef(board, args.id); addComment(target, args.text, me); return target; });
        return `Commented on card ${line(card)}`;
      },
    },
  ];
}

function badStatus(): never {
  throw new BoardError("board_bad_input", `The status must be one of ${BOARD_STATUSES.join(", ")}.`);
}

/** Standing instructions: the same text for every run. */
export const BOARD_INSTRUCTIONS = "The team board tracks work across bots and channels (board_add_card, board_list, board_move_card, board_update_card, board_comment). When you are asked to work on a board card, move it as you go and record its result with board_update_card.";
