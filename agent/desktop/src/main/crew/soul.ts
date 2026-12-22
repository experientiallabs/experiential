import { createHash, randomUUID } from "node:crypto";
import { mkdir, readFile, rename, rm, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { MAX_SOUL_BYTES, type CrewBot, type CrewBotChange, type CrewPromptSection, type CrewSoul } from "../../shared.js";
import { ID } from "../crew-roster.js";
import { writeJson } from "../storage.js";

/** The most changes a bot's history keeps. */
export const MAX_HISTORY = 50;
/** The most instruction changes that keep their previous text, so they can be undone. */
export const MAX_UNDOABLE = 5;
export const STALE_REVISION = "The instructions changed since you opened this. Look again.";

/** The parts of the app the store reaches. Injected so it can be tested without Electron. */
export interface CrewSoulHost {
  /** Shows the file in the system's file manager. */
  reveal(path: string): void;
}

/** A change as saved: instruction changes keep the text from before them while they can be undone. */
interface SavedChange extends CrewBotChange { before?: string }

const hash = (text: string) => createHash("sha256").update(text).digest("hex");
/** What the app compares: editors add trailing newlines and CRLF; the roster trims what it saves. */
const normal = (text: string) => text.replace(/\r\n?/g, "\n").trim();

function isChange(value: unknown): value is SavedChange {
  const change = value as SavedChange;
  return !!change && typeof change === "object" && typeof change.id === "string" && Number.isFinite(change.at)
    && typeof change.summary === "string" && ["instructions", "profile", "model", "settings"].includes(change.field)
    && typeof change.undoable === "boolean" && (change.before === undefined || typeof change.before === "string");
}

/**
 * A bot's standing instructions mirrored to `<root>/bots/<id>/SOUL.md`, and its change history.
 * The roster stays the source of truth: an outside edit of the file is reported as a conflict the
 * user resolves, and the bot keeps its saved instructions until they do.
 */
export class CrewSoulStore {
  /** Per bot: the hash of the text the app last wrote to SOUL.md. */
  private readonly lastWritten = new Map<string, string>();
  private writing: Promise<unknown> = Promise.resolve();
  constructor(private readonly root: string, private readonly host: CrewSoulHost) {}

  private folder(botId: string): string {
    if (!ID.test(botId)) throw new Error("Choose a bot.");
    return join(this.root, "bots", botId);
  }
  path(botId: string): string { return join(this.folder(botId), "SOUL.md"); }

  /** Runs file changes one at a time, so two saves never interleave. */
  private serial<T>(work: () => Promise<T>): Promise<T> {
    const next = this.writing.then(work);
    this.writing = next.catch(() => {});
    return next;
  }

  private async writtenHash(botId: string): Promise<string | null> {
    const known = this.lastWritten.get(botId);
    if (known) return known;
    try {
      const saved = JSON.parse(await readFile(join(this.folder(botId), "soul.json"), "utf8")) as { hash?: unknown };
      if (typeof saved.hash === "string") { this.lastWritten.set(botId, saved.hash); return saved.hash; }
    } catch { /* Never written, or a damaged record: nothing known. */ }
    return null;
  }

  private async write(bot: CrewBot): Promise<void> {
    const folder = this.folder(bot.id);
    await mkdir(folder, { recursive: true, mode: 0o700 });
    const text = normal(bot.personality);
    const temporary = join(folder, `SOUL.md.${randomUUID()}.tmp`);
    await writeFile(temporary, text ? `${text}\n` : "", { mode: 0o600 });
    await rename(temporary, this.path(bot.id));
    this.lastWritten.set(bot.id, hash(text));
    await writeJson(join(folder, "soul.json"), { hash: hash(text) });
  }

  /** The app saved a bot's instructions: mirror them to SOUL.md (owner-only). */
  written(bot: CrewBot): Promise<void> { return this.serial(() => this.write(bot)); }

  private async readFile(botId: string): Promise<string | null> {
    try { return normal(await readFile(this.path(botId), "utf8")); } catch { return null; }
  }

  private soul(bot: CrewBot, conflict: string | null): CrewSoul {
    return { path: this.path(bot.id), conflict, revision: hash(normal(bot.personality)) };
  }

  /** Reads SOUL.md. An outside edit (text unlike both the saved instructions and the app's last write) is a conflict. */
  check(bot: CrewBot): Promise<CrewSoul> {
    return this.serial(async () => {
      const text = await this.readFile(bot.id);
      const saved = normal(bot.personality);
      if (text === null) { await this.write(bot); return this.soul(bot, null); }
      if (text === saved) return this.soul(bot, null);
      if (hash(text) === await this.writtenHash(bot.id)) {
        // The file holds the app's last write; the saved instructions moved on without it: catch up.
        await this.write(bot);
        return this.soul(bot, null);
      }
      return this.soul(bot, text);
    });
  }

  private fresh(bot: CrewBot, revision: string): void {
    if (revision !== hash(normal(bot.personality))) throw new Error(STALE_REVISION);
  }

  /**
   * Resolves an outside edit. `file` returns the text the caller saves as the bot's personality
   * (saving calls `written`); `saved` rewrites the file from the saved instructions.
   */
  resolve(bot: CrewBot, use: "file" | "saved", revision: string): Promise<{ personality?: string; soul: CrewSoul }> {
    return this.serial(async () => {
      this.fresh(bot, revision);
      if (use === "saved") { await this.write(bot); return { soul: this.soul(bot, null) }; }
      const text = await this.readFile(bot.id);
      if (text === null) throw new Error("SOUL.md is gone. Look again.");
      if (Buffer.byteLength(text, "utf8") > MAX_SOUL_BYTES) {
        throw new Error(`SOUL.md is over ${MAX_SOUL_BYTES.toLocaleString("en-US")} bytes. Shorten it, then choose again.`);
      }
      return { personality: text, soul: { path: this.path(bot.id), conflict: null, revision: hash(text) } };
    });
  }

  private async changes(botId: string): Promise<SavedChange[]> {
    try {
      const saved = JSON.parse(await readFile(join(this.folder(botId), "history.json"), "utf8")) as unknown;
      return Array.isArray(saved) ? saved.filter(isChange).slice(0, MAX_HISTORY) : [];
    } catch { return []; }
  }

  /** Records a change, newest first. Only the latest `MAX_UNDOABLE` instruction changes keep their previous text. */
  record(botId: string, change: { field: CrewBotChange["field"]; summary: string; before?: string; by?: string; via?: CrewBotChange["via"] }): Promise<void> {
    return this.serial(async () => {
      const folder = this.folder(botId);
      const undoable = (change.field === "instructions" || change.field === "model") && change.before !== undefined;
      const entry: SavedChange = { id: randomUUID(), at: Date.now(), summary: change.summary, field: change.field, undoable,
        ...(change.by ? { by: change.by } : {}), ...(change.via ? { via: change.via } : {}) };
      if (undoable) entry.before = change.before;
      let kept = 0;
      const list = [entry, ...await this.changes(botId)].slice(0, MAX_HISTORY).map((item) => {
        if (!item.undoable) return item;
        kept += 1;
        if (kept <= MAX_UNDOABLE) return item;
        const { before: _before, ...rest } = item;
        return { ...rest, undoable: false };
      });
      await mkdir(folder, { recursive: true, mode: 0o700 });
      await writeJson(join(folder, "history.json"), list);
    });
  }

  async history(botId: string): Promise<CrewBotChange[]> {
    return (await this.changes(botId)).map(({ before: _before, ...change }) => change);
  }

  /**
   * What a change replaced, for the caller to save: the instructions (refused when they moved since
   * `revision`) or the model.
   */
  async undo(bot: CrewBot, changeId: string, revision: string): Promise<{ field: "instructions" | "model"; before: string }> {
    const change = (await this.changes(bot.id)).find((item) => item.id === changeId);
    if (!change?.undoable || change.before === undefined || (change.field !== "instructions" && change.field !== "model")) throw new Error("This change can't be undone anymore.");
    if (change.field === "instructions") this.fresh(bot, revision);
    return { field: change.field, before: change.before };
  }

  /** The bot was deleted: forget its file and history. */
  removed(botId: string): Promise<void> {
    return this.serial(async () => {
      this.lastWritten.delete(botId);
      await rm(this.folder(botId), { recursive: true, force: true });
    });
  }

  reveal(botId: string): void { this.host.reveal(this.path(botId)); }
}

/**
 * What a bot reads before each message, section by section, for the prompt preview. `app` is the
 * app's own framing; empty sections are left out.
 */
export function promptSections(input: { bot: CrewBot; rules: string; replyStyle: string; features: { label: string; text: string }[]; app: string }): CrewPromptSection[] {
  const sections: CrewPromptSection[] = [
    { label: "App", text: input.app },
    { label: "Standing instructions", text: input.bot.personality },
    { label: "Rules for every bot", text: input.rules },
    { label: "Reply style", text: input.replyStyle },
    ...input.features,
  ];
  return sections.map((section) => ({ label: section.label, text: section.text.trim() })).filter((section) => section.text);
}
