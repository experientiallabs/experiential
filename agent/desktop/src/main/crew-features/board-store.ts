import type { CrewFeatureContext } from "./types.js";
import { readBoard, type BoardCard, type BoardFile } from "./board-model.js";

export const BOARD_FILE = "board.json";

/**
 * The board in memory, read once and written whole after each change. Changes run one at a time,
 * so a bot's tool call and a drag in the window never write over each other.
 */
export class BoardStore {
  private board: BoardFile | null = null;
  private queue: Promise<unknown> = Promise.resolve();
  constructor(private readonly ctx: CrewFeatureContext) {}

  private async load(): Promise<BoardFile> {
    if (!this.board) {
      let stored: unknown;
      // An unparsable file reads as an empty board; the next change replaces it.
      try { stored = await this.ctx.readJson<unknown>(BOARD_FILE, null); } catch { stored = null; }
      this.board = readBoard(stored);
    }
    return this.board;
  }

  /** A copy of every card, for the window and the tools. */
  read(): Promise<BoardCard[]> {
    return this.run(async (board) => structuredClone(board.cards));
  }

  /** Applies `change`, saves the board and tells the window. A thrown change saves nothing. */
  change<T>(change: (board: BoardFile) => T | Promise<T>): Promise<T> {
    return this.run(async (board) => {
      const draft = structuredClone(board);
      const result = await change(draft);
      await this.ctx.writeJson(BOARD_FILE, draft);
      this.board = draft;
      this.ctx.emit("changed", { cards: draft.cards });
      return structuredClone(result);
    });
  }

  private run<T>(action: (board: BoardFile) => Promise<T>): Promise<T> {
    const next = this.queue.then(async () => action(await this.load()));
    this.queue = next.catch(() => {});
    return next;
  }
}
