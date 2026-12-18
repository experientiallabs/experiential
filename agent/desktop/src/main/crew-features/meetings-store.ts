import { randomUUID } from "node:crypto";
import { readFile, stat, unlink } from "node:fs/promises";
import { join } from "node:path";
import { localDay, writeTextAtomic } from "./knowledge-io.js";
import { clock, formatTranscript, type Transcription } from "./meetings-transcribe.js";

/**
 * Meeting notes: one Markdown file per meeting in the team folder (`meetings/YYYY-MM-DD-<slug>.md`,
 * readable by every bot) and an index of them in the feature's own data folder. The file is the
 * record (title, date, length, model, speakers, the bot's notes and the transcript); the index only
 * lists and orders them.
 */

/** What a bot wrote about a meeting with `post_meeting_notes`. */
export interface MeetingNotes {
  summary: string;
  decisions: string[];
  actionItems: { owner?: string; item: string; due?: string }[];
  openQuestions: string[];
  attendees: string[];
  by: string;
  at: string;
}

/** Why a recording ended. */
export type EndReason = "stopped" | "silence" | "max-length" | "imported";

export interface MeetingEntry {
  id: string;
  /** File name in the meetings folder. */
  file: string;
  title: string;
  date: string;
  createdAt: string;
  durationMs: number;
  model: string;
  speakers: string[];
  source: "import" | "recording";
  endReason: EndReason;
  /** The first words of the transcript, for the list and the card. */
  excerpt: string;
  lines: number;
  notes?: MeetingNotes;
}

export interface MeetingIndex { version: 1; notes: MeetingEntry[] }
export const EMPTY_INDEX: MeetingIndex = { version: 1, notes: [] };

export const NOTES_HEADING = "## Notes";
export const TRANSCRIPT_HEADING = "## Transcript";
const EXCERPT_CHARS = 240;

/** A file-safe slug from a title. */
export function slugify(title: string): string {
  return title.normalize("NFKD").replace(/[\u0300-\u036f]/g, "").toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 48) || "meeting";
}

/** A one-line title: no newlines, no Markdown heading marks, at most 120 characters. */
export function cleanTitle(value: unknown): string {
  if (typeof value !== "string") throw new Error("Give the meeting a title.");
  const title = value.replace(/[\r\n]+/g, " ").trim().replace(/^#+\s*/, "").replace(/\s+/g, " ").trim().slice(0, 120);
  if (!title) throw new Error("Give the meeting a title.");
  return title;
}

/** The title an imported file gets: its name without the extension. */
export function titleFromFile(name: string): string {
  const stem = name.replace(/^.*[\\/]/, "").replace(/\.[a-z0-9]{1,5}$/i, "").replace(/[_-]+/g, " ").trim();
  return stem ? cleanTitle(stem) : "Meeting";
}

/** The Notes section, as the bot's structured notes in Markdown. */
export function notesMarkdown(notes: MeetingNotes): string {
  const list = (items: string[]) => items.map((item) => `- ${item}`).join("\n");
  const parts = [`### Summary\n\n${notes.summary}`];
  if (notes.decisions.length) parts.push(`### Decisions\n\n${list(notes.decisions)}`);
  if (notes.actionItems.length) {
    parts.push(`### Action items\n\n${notes.actionItems.map((action) => `- [ ] ${action.owner ? `**${action.owner}**: ` : ""}${action.item}${action.due ? ` (due ${action.due})` : ""}`).join("\n")}`);
  }
  if (notes.openQuestions.length) parts.push(`### Open questions\n\n${list(notes.openQuestions)}`);
  if (notes.attendees.length) parts.push(`### Attendees\n\n${notes.attendees.join(", ")}`);
  parts.push(`_Written by ${notes.by}._`);
  return parts.join("\n\n");
}

/** The whole note file. */
export function noteFile(entry: MeetingEntry, transcript: string): string {
  const facts = [`- Date: ${entry.date}`, `- Length: ${clock(entry.durationMs)}`, `- Model: ${entry.model}`];
  if (entry.speakers.length) facts.push(`- Speakers: ${entry.speakers.join(", ")}`);
  return [`# ${entry.title}`, facts.join("\n"), NOTES_HEADING, entry.notes ? notesMarkdown(entry.notes) : "_No notes yet._", TRANSCRIPT_HEADING, transcript || "_No speech found._", ""].join("\n\n");
}

/** The transcript part of a note file (everything after the Transcript heading). */
export function transcriptOf(text: string): string {
  const at = text.indexOf(`\n${TRANSCRIPT_HEADING}\n`);
  if (at === -1) return "";
  const body = text.slice(at + TRANSCRIPT_HEADING.length + 2).trim();
  return body === "_No speech found._" ? "" : body;
}

/** The Notes section of a note file (between the Notes and Transcript headings), or "" when none was written. */
export function notesOf(text: string): string {
  const start = text.indexOf(`\n${NOTES_HEADING}\n`);
  const end = text.indexOf(`\n${TRANSCRIPT_HEADING}\n`);
  if (start === -1 || end < start) return "";
  const body = text.slice(start + NOTES_HEADING.length + 2, end).trim();
  return body === "_No notes yet._" ? "" : body;
}

/** The index and the files, kept in step. Writes are serialized per store. */
export class MeetingStore {
  private queue: Promise<unknown> = Promise.resolve();
  constructor(
    private readonly folder: string,
    private readonly io: { read(): Promise<MeetingIndex>; write(index: MeetingIndex): Promise<void> },
  ) {}

  path(entry: Pick<MeetingEntry, "file">): string {
    return join(this.folder, entry.file);
  }

  private serial<T>(work: () => Promise<T>): Promise<T> {
    const next = this.queue.then(work, work);
    this.queue = next.catch(() => {});
    return next;
  }

  private async index(): Promise<MeetingIndex> {
    const index = await this.io.read();
    return index?.version === 1 && Array.isArray(index.notes) ? index : { ...EMPTY_INDEX, notes: [] };
  }

  /** Every note, newest first; entries whose file was deleted outside the app are dropped. */
  list(): Promise<MeetingEntry[]> {
    return this.serial(async () => {
      const index = await this.index();
      const present = await Promise.all(index.notes.map((entry) => stat(this.path(entry)).then(() => true, () => false)));
      const kept = index.notes.filter((_, at) => present[at]);
      if (kept.length !== index.notes.length) await this.io.write({ version: 1, notes: kept });
      return [...kept].sort((a, b) => b.createdAt.localeCompare(a.createdAt));
    });
  }

  async find(id: unknown): Promise<MeetingEntry> {
    const entry = typeof id === "string" ? (await this.list()).find((note) => note.id === id) : undefined;
    if (!entry) throw new Error("That meeting note no longer exists.");
    return entry;
  }

  private async freeFile(notes: MeetingEntry[], date: string, title: string, except?: string): Promise<string> {
    const base = `${date}-${slugify(title)}`;
    for (let n = 1; n < 1000; n += 1) {
      const file = n === 1 ? `${base}.md` : `${base}-${n}.md`;
      if (file === except) return file;
      const taken = notes.some((entry) => entry.file === file) || await stat(join(this.folder, file)).then(() => true, () => false);
      if (!taken) return file;
    }
    return `${base}-${randomUUID().slice(0, 8)}.md`;
  }

  /** Writes a new note from a transcription. */
  create(input: { title: string; transcription: Transcription; source: MeetingEntry["source"]; endReason: EndReason; at?: Date }): Promise<MeetingEntry> {
    return this.serial(async () => {
      const index = await this.index();
      const at = input.at ?? new Date();
      const title = cleanTitle(input.title);
      const date = localDay(at);
      const transcript = formatTranscript(input.transcription.lines);
      const entry: MeetingEntry = {
        id: randomUUID(), file: await this.freeFile(index.notes, date, title), title, date, createdAt: at.toISOString(),
        durationMs: input.transcription.durationMs, model: input.transcription.model, speakers: input.transcription.speakers,
        source: input.source, endReason: input.endReason, excerpt: input.transcription.lines.map((line) => line.text).join(" ").slice(0, EXCERPT_CHARS),
        lines: input.transcription.lines.length,
      };
      await writeTextAtomic(this.path(entry), noteFile(entry, transcript));
      await this.io.write({ version: 1, notes: [...index.notes, entry] });
      return entry;
    });
  }

  /** The note's file text. */
  async read(id: unknown): Promise<{ entry: MeetingEntry; text: string; notes: string; transcript: string }> {
    const entry = await this.find(id);
    const text = await readFile(this.path(entry), "utf8");
    return { entry, text, notes: notesOf(text), transcript: transcriptOf(text) };
  }

  private update(id: unknown, change: (entry: MeetingEntry, notes: MeetingEntry[]) => Promise<MeetingEntry>): Promise<MeetingEntry> {
    return this.serial(async () => {
      const index = await this.index();
      const current = index.notes.find((entry) => entry.id === id);
      if (!current) throw new Error("That meeting note no longer exists.");
      const transcript = transcriptOf(await readFile(this.path(current), "utf8"));
      const next = await change(current, index.notes);
      await writeTextAtomic(this.path(next), noteFile(next, transcript));
      if (next.file !== current.file) await unlink(this.path(current)).catch(() => {});
      await this.io.write({ version: 1, notes: index.notes.map((entry) => entry.id === current.id ? next : entry) });
      return next;
    });
  }

  /** Renames a note: the title and the file name follow. */
  rename(id: unknown, title: unknown): Promise<MeetingEntry> {
    const clean = cleanTitle(title);
    return this.update(id, async (entry, notes) => ({ ...entry, title: clean, file: await this.freeFile(notes, entry.date, clean, entry.file) }));
  }

  /** Saves a bot's notes into the note's Notes section (and its title, when the bot gives one). */
  postNotes(id: unknown, notes: MeetingNotes, title?: string): Promise<MeetingEntry> {
    return this.update(id, async (entry) => ({ ...entry, ...(title ? { title: cleanTitle(title) } : {}), notes }));
  }

  remove(id: unknown): Promise<void> {
    return this.serial(async () => {
      const index = await this.index();
      const entry = index.notes.find((note) => note.id === id);
      if (!entry) return;
      await unlink(this.path(entry)).catch((error: NodeJS.ErrnoException) => { if (error.code !== "ENOENT") throw error; });
      await this.io.write({ version: 1, notes: index.notes.filter((note) => note.id !== id) });
    });
  }
}
