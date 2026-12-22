import type { CrewBot, CrewRoster } from "../../shared.js";
import type { CrewTool, CrewRunPlan } from "./types.js";
import type { BoardStore } from "./board-store.js";
import {
  BOARD_LIMITS, BOARD_STATUS_LABELS, BOARD_STATUSES, BoardError, addCard, addComment, assign, cardDetail, cardLabels, cardResult, cardTitle, column, commentText, deliver, dueTime, holdOf, isStatus, moveCard, setNeeds,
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
export function cardLine(card: BoardCard, roster: CrewRoster, cards: readonly BoardCard[] = []): string {
  const owner = roster.bots.find((bot) => bot.id === card.ownerId)?.name ?? "nobody";
  const channel = roster.channels.find((entry) => entry.id === card.channelId)?.name;
  const hold = card.status === "done" ? null : holdOf(card, cards);
  return `[${shortId(card.id)}] ${card.title} · ${BOARD_STATUS_LABELS[card.status]} · ${owner}${channel ? ` · #${channel}` : ""}`
    + `${card.labels.length ? ` · ${card.labels.join(", ")}` : ""}${hold ? ` · ${hold.kind === "blocked" ? "blocked by" : "waiting for"} [${shortId(hold.card.id)}] ${hold.card.title}` : ""}`;
}

/** A card another card waits for: by its id (or a start of it), or by its exact title (any case) when only one card has it. */
function neededCard(board: BoardFile, ref: unknown, batch: Map<string, BoardCard>): BoardCard {
  if (typeof ref !== "string" || !ref.trim()) throw new BoardError("board_bad_input", "needs lists the cards it waits for, by id or title.");
  const value = ref.trim().toLowerCase();
  const inBatch = batch.get(value);
  if (inBatch) return inBatch;
  const byTitle = board.cards.filter((card) => card.title.toLowerCase() === value);
  if (byTitle.length === 1) return byTitle[0]!;
  if (byTitle.length > 1) throw new BoardError("board_bad_input", `More than one card is titled "${ref}"; give its id.`);
  return cardByRef(board, ref);
}

/** The fields one card takes, besides its title. */
const ITEM_FIELDS = {
  detail: { type: "string", description: "What needs doing, with enough context for whoever picks it up." },
  owner: { type: "string", description: "Name of the bot who owns the card. Leave out to own it yourself." },
  status: { type: "string", enum: ["todo", "doing", "waiting", "review", "done", "later"], description: "Column to start in; todo when left out." },
  due: { type: "string", description: "Due date, like 2026-12-31." },
  review: { type: "boolean", description: "Whether the user approves the result before it is done (true when left out)." },
  labels: { type: "array", maxItems: 12, items: { type: "string" }, description: "Short words that group cards, like design or launch (up to 12)." },
  needs: { type: "array", maxItems: 10, items: { type: "string" }, description: "Cards that must be done before this one starts (ids, or titles)." },
} as const;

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
      description: "Add a card to the team board for a piece of work to track, or several at once with items (up to 15, added together or not at all). A card is yours unless you name another bot as its owner. needs makes a card wait until the cards it names are done. Only add cards for real, separate pieces of work; never for small requests you can answer now.",
      parameters: { type: "object", additionalProperties: false, properties: {
        title: { type: "string", description: "Short title, up to 120 characters (one card)." },
        ...ITEM_FIELDS,
        items: { type: "array", minItems: 1, maxItems: BOARD_LIMITS.batch, description: "Several cards at once, instead of title. A card's needs may name an earlier item by its title.",
          items: { type: "object", additionalProperties: false, required: ["title"], properties: { title: { type: "string" }, ...ITEM_FIELDS } } },
      } },
      approval: "never",
      run: async (args) => {
        const many = args.items !== undefined;
        if (many && args.title !== undefined) throw new BoardError("board_bad_input", "Give either title or items, not both.");
        const drafts = many ? args.items : [args];
        if (!Array.isArray(drafts) || !drafts.length || drafts.length > BOARD_LIMITS.batch) {
          throw new BoardError("board_bad_input", `items holds 1 to ${BOARD_LIMITS.batch} cards. Nothing was added.`);
        }
        const added = await store.change((board) => {
          // Work on a card stays on that card: a batch of new cards is the person's or a lead's call.
          if (many && board.cards.some((card) => card.run?.conversationId === plan.conversationId)) {
            throw new BoardError("board_bad_input", "You are working on a board card, so you cannot add a batch of cards. Add what is left as a comment or one card, or tell the person.");
          }
          const batch = new Map<string, BoardCard>();
          const cards: BoardCard[] = [];
          (drafts as Record<string, unknown>[]).forEach((draft, index) => {
            const where = many ? `Item ${index + 1}: ` : "";
            try {
              if (!draft || typeof draft !== "object") throw new BoardError("board_bad_input", "Each item is a card with a title.");
              const owner = draft.owner === undefined ? plan.speaker : botByRef(roster(), draft.owner);
              const status: BoardStatus = draft.status === undefined ? "todo" : isStatus(draft.status) ? draft.status : badStatus();
              const needs = draft.needs === undefined ? [] : Array.isArray(draft.needs) ? draft.needs.map((ref) => neededCard(board, ref, batch).id) : badNeeds();
              // A card handed to another bot starts its work; a card a bot adds for itself only tracks it.
              const card = addCard(board, { title: cardTitle(draft.title), detail: cardDetail(draft.detail), status, ownerId: owner?.id ?? null,
                channelId: plan.channel?.id ?? null, dueAt: dueTime(draft.due), review: draft.review !== false, autoStart: owner?.id !== plan.speaker.id, labels: cardLabels(draft.labels) }, me);
              setNeeds(board, card, needs);
              batch.set(card.title.toLowerCase(), card);
              cards.push(card);
            } catch (error) {
              if (error instanceof BoardError) throw new BoardError(error.code, `${where}${error.message.replace(/^board_[a-z_]+: /, "")}${many ? " Nothing was added." : ""}`);
              throw error;
            }
          });
          return { cards, all: board.cards };
        });
        return added.cards.length === 1 ? `Added card ${cardLine(added.cards[0]!, roster(), added.all)}` : `Added ${added.cards.length} cards:\n${added.cards.map((card) => `- ${cardLine(card, roster(), added.all)}`).join("\n")}`;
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
        const all = (await store.read()).cards;
        const cards = all.filter((card) => (!owner || card.ownerId === owner.id) && (args.here !== true || card.channelId === (plan.channel?.id ?? null)));
        const lines: string[] = [];
        let shown = 0;
        for (const status of BOARD_STATUSES) {
          if (args.status !== undefined && status !== args.status) continue;
          const cardsHere = column(cards, status);
          if (!cardsHere.length) continue;
          lines.push(`${BOARD_STATUS_LABELS[status]} (${cardsHere.length})`);
          for (const card of cardsHere) { if (lines.length >= LIST_LINES - 1) break; lines.push(`- ${cardLine(card, roster(), all)}`); shown += 1; }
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
        labels: ITEM_FIELDS.labels,
        needs: { ...ITEM_FIELDS.needs, description: "The cards it waits for (ids or titles); an empty list clears them." },
      } },
      approval: "never",
      run: async (args) => {
        const card = await store.change((board) => {
          const target = cardByRef(board, args.id);
          if (args.labels !== undefined) target.labels = cardLabels(args.labels);
          if (args.needs !== undefined) setNeeds(board, target, Array.isArray(args.needs) ? args.needs.map((ref) => neededCard(board, ref, new Map()).id) : badNeeds());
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

function badNeeds(): never {
  throw new BoardError("board_bad_input", "needs is a list of the cards it waits for, by id or title.");
}

function badStatus(): never {
  throw new BoardError("board_bad_input", `The status must be one of ${BOARD_STATUSES.join(", ")}.`);
}

/** Standing instructions: the same text for every run. */
export const BOARD_INSTRUCTIONS = "The team board tracks work across bots and channels (board_add_card, board_list, board_move_card, board_update_card, board_comment). When you are asked to work on a board card, move it as you go and record its result with board_update_card.";
