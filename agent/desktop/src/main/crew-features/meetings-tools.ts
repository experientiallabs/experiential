import { readFile, realpath, stat } from "node:fs/promises";
import { isAbsolute, relative, resolve, sep } from "node:path";
import { teamFilesDir, writeBytesAtomic } from "./knowledge-io.js";
import { describeDiff, diffSentences } from "./meetings-diff.js";
import { currentVersion, describeHistory, emptyPlan, planFile, restorePlan, writePlan, type PlanDocument } from "./meetings-plan.js";
import { audioSeconds, synthesizeSpeech } from "./meetings-speech.js";
import { slugify, type MeetingEntry, type MeetingNotes, type MeetingStore } from "./meetings-store.js";
import { clock } from "./meetings-transcribe.js";
import type { CrewFeatureContext, CrewRunPlan, CrewTool } from "./types.js";

/** The bot tools of the meetings feature. Names, descriptions and schemas never depend on data. */

export const TRANSCRIPT_PAGE_LINES = 200;
const DIFF_FILE_MAX_BYTES = 2 * 1024 * 1024;

/** What the tools need from the feature besides its context. */
export interface MeetingToolDeps {
  store(ctx: CrewFeatureContext): MeetingStore;
  recording(): { startedAt: number } | null;
  stopRecording(ctx: CrewFeatureContext): void;
  notesPosted(ctx: CrewFeatureContext, entry: MeetingEntry): void;
  plan: { read(ctx: CrewFeatureContext, channelId: string): Promise<PlanDocument>; save(ctx: CrewFeatureContext, plan: PlanDocument): Promise<void> };
}

const str = (value: unknown, max: number): string | undefined => typeof value === "string" && value.trim() ? value.trim().slice(0, max) : undefined;
function strings(value: unknown, limit: number, max = 500): string[] {
  if (value === undefined || value === null) return [];
  if (!Array.isArray(value)) throw new Error("Lists are arrays of strings.");
  return value.flatMap((item) => str(item, max) ?? []).slice(0, limit);
}

/** Reads `post_meeting_notes` arguments into notes. */
export function notesFromArgs(args: Record<string, unknown>, by: string, at = new Date()): MeetingNotes {
  const summary = str(args.summary, 6_000);
  if (!summary) throw new Error("Write a summary.");
  const raw = args.action_items ?? [];
  if (!Array.isArray(raw)) throw new Error("action_items is a list of { item, owner, due }.");
  const actionItems = raw.slice(0, 30).flatMap((value) => {
    const action = (value ?? {}) as Record<string, unknown>;
    const item = str(action.item, 500);
    if (!item) return [];
    const owner = str(action.owner, 80);
    const due = str(action.due, 40);
    return [{ item, ...(owner ? { owner } : {}), ...(due ? { due } : {}) }];
  });
  return {
    summary, decisions: strings(args.decisions, 20), actionItems, openQuestions: strings(args.open_questions, 15),
    attendees: strings(args.attendees, 40, 80), by, at: at.toISOString(),
  };
}

/** A note's facts, one per line, for the tools' answers. */
export function describeEntry(entry: MeetingEntry): string {
  return `${entry.id}: "${entry.title}", ${entry.date}, ${clock(entry.durationMs)}${entry.speakers.length ? `, speakers ${entry.speakers.join(", ")}` : ""}${entry.notes ? ", has notes" : ", no notes yet"}`;
}

/** One page of a transcript (`TRANSCRIPT_PAGE_LINES` lines), with where the rest is. */
export function transcriptPage(transcript: string, page: number): { text: string; pages: number } {
  const lines = transcript ? transcript.split("\n") : [];
  const pages = Math.max(1, Math.ceil(lines.length / TRANSCRIPT_PAGE_LINES));
  if (page > pages) throw new Error(`The transcript has ${pages} page${pages === 1 ? "" : "s"}.`);
  return { text: lines.slice((page - 1) * TRANSCRIPT_PAGE_LINES, page * TRANSCRIPT_PAGE_LINES).join("\n"), pages };
}

/** A path inside `root`, or an error: no absolute paths, no `..` out of it, no links out of it. */
export async function insideFolder(root: string, path: unknown, label: string): Promise<string> {
  if (typeof path !== "string" || !path.trim() || isAbsolute(path)) throw new Error(`${label} is a path relative to its folder.`);
  const full = resolve(root, path);
  const within = (base: string, target: string) => { const rel = relative(base, target); return rel !== "" && !rel.startsWith("..") && !isAbsolute(rel); };
  if (!within(root, full)) throw new Error(`${label} must stay inside its folder.`);
  const real = await realpath(full).catch(() => null);
  const realRoot = await realpath(root).catch(() => root);
  if (real && !within(realRoot, real)) throw new Error(`${label} must stay inside its folder.`);
  return full;
}

async function teamText(ctx: CrewFeatureContext, path: unknown, label: string): Promise<string> {
  const full = await insideFolder(teamFilesDir(ctx), path, label);
  const info = await stat(full).catch(() => null);
  if (!info?.isFile()) throw new Error(`${label}: no team file "${String(path)}".`);
  if (info.size > DIFF_FILE_MAX_BYTES) throw new Error(`${label} is larger than 2 MB.`);
  return readFile(full, "utf8");
}

/** Where a spoken file goes in a working folder: `save_as` (made `.mp3`) or a name from the words. */
export function speechTarget(saveAs: unknown, text: string, folder: "speech" | "voice-notes", at = new Date()): string {
  if (typeof saveAs === "string" && saveAs.trim()) {
    const clean = saveAs.trim().replace(/\\/g, "/");
    return /\.mp3$/i.test(clean) ? clean : `${clean.replace(/\.[a-z0-9]{1,5}$/i, "")}.mp3`;
  }
  const stamp = at.toISOString().slice(0, 19).replace(/[:T]/g, "-");
  return `${folder}/${stamp}-${slugify(text.split(/\s+/).slice(0, 6).join(" "))}.mp3`;
}

const NOTE_ID = { type: "string", description: "The note's id, from meeting_notes_list." };

export function meetingTools(plan: CrewRunPlan, ctx: CrewFeatureContext, deps: MeetingToolDeps): CrewTool[] {
  const speak = async (args: Record<string, unknown>, folder: "speech" | "voice-notes", signal: AbortSignal) => {
    const text = typeof args.text === "string" ? args.text : "";
    const { bytes, model } = await synthesizeSpeech(await ctx.app.gateway(), text, { signal });
    const root = await ctx.app.workingDirectory(plan.conversationId);
    const target = speechTarget(args.save_as, text, folder);
    const full = await insideFolder(root, target, "save_as");
    await writeBytesAtomic(full, bytes);
    const length = audioSeconds(bytes);
    return { path: relative(root, full).split(sep).join("/"), length, model };
  };
  const tools: CrewTool[] = [
    {
      name: "meeting_notes_list",
      description: "List the meeting notes (recorded or imported meetings, transcribed): id, title, date, length, speakers, and whether notes were written. Also says if a recording is in progress.",
      parameters: { type: "object", properties: {}, additionalProperties: false },
      readOnly: true, approval: "never",
      run: async () => {
        const notes = await deps.store(ctx).list();
        const live = deps.recording();
        const head = live ? [`Recording in progress (${clock(Date.now() - live.startedAt)}).`] : [];
        return [...head, ...(notes.length ? notes.map(describeEntry) : ["No meeting notes yet. The user records or imports one from Meeting notes in the sidebar."])].join("\n");
      },
    },
    {
      name: "meeting_notes_read",
      description: `Read a meeting note: its facts, any notes already written, and its transcript (one line per speaker turn with the time from the start), ${TRANSCRIPT_PAGE_LINES} lines per page. The note is also the Markdown file meetings/<file> in the team folder.`,
      parameters: { type: "object", properties: { note_id: NOTE_ID, page: { type: "integer", minimum: 1, description: "Transcript page, from 1." } }, required: ["note_id"], additionalProperties: false },
      readOnly: true, approval: "never",
      run: async (args) => {
        const { entry, text, transcript } = await deps.store(ctx).read(args.note_id);
        const page = typeof args.page === "number" && Number.isInteger(args.page) && args.page > 0 ? args.page : 1;
        const part = transcriptPage(transcript, page);
        const notesAt = text.indexOf("\n## Notes\n");
        const transcriptAt = text.indexOf("\n## Transcript\n");
        const notes = notesAt !== -1 && transcriptAt > notesAt ? text.slice(notesAt + 10, transcriptAt).trim() : "";
        return [
          describeEntry(entry), `File: meetings/${entry.file} in the team folder. Model: ${entry.model}.`,
          ...(page === 1 && entry.notes ? [`Notes:\n${notes}`] : []),
          `Transcript, page ${page} of ${part.pages}:`, part.text || "(no speech found)",
        ].join("\n\n");
      },
    },
    {
      name: "post_meeting_notes",
      description: "Write the notes of a meeting into its note: a summary, decisions, action items with owners, open questions and attendees. Replaces notes written before. Read the transcript with meeting_notes_read first.",
      parameters: {
        type: "object",
        properties: {
          note_id: NOTE_ID,
          title: { type: "string", description: "A better title for the meeting, if the current one is a file name." },
          summary: { type: "string", description: "A few sentences on what the meeting was about and its outcome." },
          decisions: { type: "array", maxItems: 20, items: { type: "string" } },
          action_items: { type: "array", maxItems: 30, items: { type: "object", properties: { item: { type: "string" }, owner: { type: "string" }, due: { type: "string" } }, required: ["item"], additionalProperties: false } },
          open_questions: { type: "array", maxItems: 15, items: { type: "string" } },
          attendees: { type: "array", maxItems: 40, items: { type: "string" }, description: "Names, if the transcript says who was there." },
        },
        required: ["note_id", "summary"], additionalProperties: false,
      },
      readOnly: false, approval: "never",
      run: async (args) => {
        const notes = notesFromArgs(args, plan.speaker.name);
        const entry = await deps.store(ctx).postNotes(args.note_id, notes, str(args.title, 120));
        deps.notesPosted(ctx, entry);
        return `Saved the notes in "${entry.title}" (meetings/${entry.file}): ${notes.decisions.length} decisions, ${notes.actionItems.length} action items, ${notes.openQuestions.length} open questions.`;
      },
    },
    {
      name: "meeting_recording_stop",
      description: "Stop the meeting recording in progress. Its transcript then becomes a meeting note.",
      parameters: { type: "object", properties: {}, additionalProperties: false },
      readOnly: false, approval: "never",
      run: () => {
        if (!deps.recording()) return "Nothing is being recorded.";
        deps.stopRecording(ctx);
        return "Stopping the recording. The transcript is saved as a meeting note when it is ready.";
      },
    },
    {
      name: "what_changed",
      description: "Compare two versions of a text sentence by sentence: what was added, removed and moved. Give two texts (before_text, after_text) or two files of the team folder (before_file, after_file), or one of each.",
      parameters: {
        type: "object",
        properties: {
          before_text: { type: "string" }, after_text: { type: "string" },
          before_file: { type: "string", description: "Path in the team folder." }, after_file: { type: "string", description: "Path in the team folder." },
        },
        additionalProperties: false,
      },
      readOnly: true, approval: "never",
      run: async (args) => {
        const side = async (text: unknown, file: unknown, label: string) => {
          if (typeof file === "string" && file.trim()) return { text: await teamText(ctx, file, `${label}_file`), label: file.trim() };
          if (typeof text === "string") return { text, label: `${label} text` };
          throw new Error(`Give ${label}_text or ${label}_file.`);
        };
        const before = await side(args.before_text, args.before_file, "before");
        const after = await side(args.after_text, args.after_file, "after");
        return describeDiff(diffSentences(before.text, after.text), { before: before.label, after: after.label });
      },
    },
    {
      name: "generate_speech",
      description: "Speak text in a voice into an MP3 file in your working folder (not sent to the user). Answers the file's path and its length in seconds.",
      parameters: { type: "object", properties: { text: { type: "string" }, save_as: { type: "string", description: "Path in your working folder; .mp3 is added." } }, required: ["text"], additionalProperties: false },
      readOnly: false, approval: "never",
      run: async (args, call) => {
        const made = await speak(args, "speech", call.signal);
        return `Saved ${made.path}${made.length === null ? "" : ` (${made.length.toFixed(1)} s)`} with ${made.model}.`;
      },
    },
    {
      name: "send_voice_note",
      description: "Send the user a voice note: a short message spoken aloud, shown with your reply. Write it as speakable words, exactly as it should be said: no lists, links or Markdown.",
      parameters: { type: "object", properties: { text: { type: "string" } }, required: ["text"], additionalProperties: false },
      readOnly: false, approval: "never",
      run: async (args, call) => {
        const made = await speak({ text: args.text }, "voice-notes", call.signal);
        return `Voice note ${made.path}${made.length === null ? "" : ` (${made.length.toFixed(1)} s)`}.`;
      },
    },
  ];
  if (plan.channel) {
    const channelId = plan.channel.id;
    tools.push({
      name: "room_plan",
      description: "The channel's shared plan: one Markdown page every member reads and edits, with version history. action read (the current version), write (save text as a new version; pass expected_version from your last read so you never overwrite someone's edit), history, or restore (a version, as a new one).",
      parameters: {
        type: "object",
        properties: {
          action: { type: "string", enum: ["read", "write", "history", "restore"] },
          text: { type: "string", description: "The whole plan, for write." },
          expected_version: { type: "integer", description: "For write: the version you read." },
          version: { type: "integer", description: "For restore." },
        },
        required: ["action"], additionalProperties: false,
      },
      readOnly: false, approval: "never",
      run: async (args) => {
        const doc = await deps.plan.read(ctx, channelId);
        const by = plan.speaker.name;
        switch (args.action) {
          case "read": {
            const now = currentVersion(doc);
            return now ? `Plan version ${now.version} (by ${now.by}, ${now.savedAt}):\n\n${now.text}` : "The plan is empty (version 0). Write it with action write.";
          }
          case "history": return describeHistory(doc);
          case "write": {
            const next = writePlan(doc, args.text, by, args.expected_version);
            if (next === doc) return `No change: the plan already reads that (version ${currentVersion(doc)?.version ?? 0}).`;
            await deps.plan.save(ctx, next);
            return `Saved the plan as version ${currentVersion(next)!.version}.`;
          }
          case "restore": {
            const next = restorePlan(doc, args.version, by);
            if (next === doc) return `Version ${String(args.version)} is already the current plan.`;
            await deps.plan.save(ctx, next);
            return `Restored version ${String(args.version)} as version ${currentVersion(next)!.version}.`;
          }
          default: throw new Error("action is read, write, history or restore.");
        }
      },
    });
  }
  return tools;
}

/** Reads and saves plans through the feature context. */
export const planStorage = {
  read: (ctx: CrewFeatureContext, channelId: string) => ctx.readJson<PlanDocument>(planFile(channelId), emptyPlan(channelId)),
  save: (ctx: CrewFeatureContext, plan: PlanDocument) => ctx.writeJson(planFile(plan.channelId), plan),
};

