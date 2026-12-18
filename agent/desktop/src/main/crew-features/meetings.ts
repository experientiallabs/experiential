import { randomUUID } from "node:crypto";
import { readFile, stat } from "node:fs/promises";
import { basename, extname, join } from "node:path";
import type { CrewChat } from "../../shared.js";
import { teamFilesDir } from "./knowledge-io.js";
import { restorePlan, writePlan, type PlanDocument } from "./meetings-plan.js";
import { EMPTY_INDEX, MeetingStore, titleFromFile, type EndReason, type MeetingEntry, type MeetingIndex } from "./meetings-store.js";
import { insideFolder, meetingTools, planStorage, type MeetingToolDeps } from "./meetings-tools.js";
import { transcribeAudio, type AudioPiece, type Transcription } from "./meetings-transcribe.js";
import { defineCrewFeature, type CrewFeatureContext } from "./types.js";

/**
 * Meeting notes: record this Mac's microphone or import a recording, transcribe it through the
 * gateway, keep it as a Markdown note in the team folder, and have a bot write the notes. Also the
 * channel plan (`room_plan`), `what_changed`, and the speech tools.
 */

export const AUDIO_MAX_BYTES = 100 * 1024 * 1024;
export const AUDIO_EXTENSIONS = ["mp3", "m4a", "wav", "webm", "ogg", "oga", "opus", "flac", "mp4", "aac", "mpga", "mpeg"];
const MIME: Record<string, string> = {
  mp3: "audio/mpeg", mpga: "audio/mpeg", mpeg: "audio/mpeg", m4a: "audio/mp4", mp4: "audio/mp4", aac: "audio/aac", wav: "audio/wav",
  webm: "audio/webm", ogg: "audio/ogg", oga: "audio/ogg", opus: "audio/ogg", flac: "audio/flac",
};
const extension = (name: string) => extname(name).slice(1).toLowerCase();

/** A recording or import being transcribed. */
export interface PendingNote { id: string; title: string; startedAt: string }
/** A bot asked to write a note's notes. */
export interface Summarizing { chat: CrewChat; name: string; conversationId: string; runId?: string; since: string }
export interface MeetingsSnapshot {
  notes: MeetingEntry[];
  pending: PendingNote[];
  recording: { startedAt: number } | null;
  summarizing: Record<string, { name: string; since: string }>;
}
/** A recording, as the renderer hands it over when it stops. */
export interface RecordingInput { pieces: { bytes: Uint8Array; offsetMs: number; mimeType: string }[]; endReason: EndReason; startedAt: number }

export interface MeetingsApi {
  snapshot(): Promise<MeetingsSnapshot>;
  read(id: string): Promise<{ entry: MeetingEntry; text: string; notes: string; transcript: string }>;
  importFiles(): Promise<string[]>;
  importBytes(name: string, bytes: Uint8Array): Promise<string>;
  importRecording(input: RecordingInput): Promise<string>;
  setRecording(startedAt: number | null): Promise<void>;
  rename(id: string, title: string): Promise<MeetingEntry>;
  remove(id: string): Promise<boolean>;
  reveal(id: string): Promise<void>;
  summarize(id: string, chat: CrewChat): Promise<void>;
  planRead(channelId: string): Promise<PlanDocument>;
  planWrite(channelId: string, text: string, expected: number): Promise<PlanDocument>;
  planRestore(channelId: string, version: number): Promise<PlanDocument>;
  openVoiceNote(conversationId: string, path: string, show: boolean): Promise<void>;
}

/** Live state of the feature: one per app (the feature host makes one context per feature). */
interface State {
  store?: MeetingStore;
  pending: Map<string, PendingNote>;
  recording: { startedAt: number } | null;
  summarizing: Map<string, Summarizing>;
}
const state: State = { pending: new Map(), recording: null, summarizing: new Map() };

/** For tests: forget the live state between cases. */
export function resetMeetingsState(): void {
  state.store = undefined;
  state.pending.clear();
  state.recording = null;
  state.summarizing.clear();
}

function storeOf(ctx: CrewFeatureContext): MeetingStore {
  return state.store ??= new MeetingStore(join(teamFilesDir(ctx), "meetings"), {
    read: () => ctx.readJson<MeetingIndex>("notes.json", EMPTY_INDEX),
    write: (index) => ctx.writeJson("notes.json", index),
  });
}

const changed = (ctx: CrewFeatureContext) => ctx.emit("changed");

/** Transcribes and saves, showing a pending row meanwhile. Errors reach the caller as one line. */
async function transcribeInto(ctx: CrewFeatureContext, title: string, source: MeetingEntry["source"], endReason: EndReason, pieces: AudioPiece[], at?: Date): Promise<string> {
  const pending: PendingNote = { id: randomUUID(), title, startedAt: new Date().toISOString() };
  state.pending.set(pending.id, pending);
  changed(ctx);
  try {
    const transcription: Transcription = await transcribeAudio(await ctx.app.gateway(), pieces);
    const entry = await storeOf(ctx).create({ title, transcription, source, endReason, at });
    return entry.id;
  } finally {
    state.pending.delete(pending.id);
    changed(ctx);
  }
}

function checkBytes(bytes: unknown): Uint8Array {
  if (!(bytes instanceof Uint8Array)) throw new Error("That is not an audio file.");
  if (!bytes.byteLength) throw new Error("The audio file is empty.");
  if (bytes.byteLength > AUDIO_MAX_BYTES) throw new Error("Audio files are limited to 100 MB.");
  return bytes;
}

function checkAudioName(name: unknown): string {
  if (typeof name !== "string" || !name.trim()) throw new Error("That is not an audio file.");
  const clean = basename(name.trim());
  if (!AUDIO_EXTENSIONS.includes(extension(clean))) throw new Error("Import an audio file (MP3, M4A, WAV, WebM, OGG, FLAC or MP4).");
  return clean;
}

function recordingTitle(at: Date): string {
  return `Meeting ${at.toLocaleDateString("en-US", { month: "short", day: "numeric" })}, ${at.toLocaleTimeString("en-US", { hour: "numeric", minute: "2-digit" })}`;
}

const END_REASONS: readonly EndReason[] = ["stopped", "silence", "max-length"];

const deps: MeetingToolDeps = {
  store: storeOf,
  recording: () => state.recording,
  stopRecording: (ctx) => ctx.emit("stop-recording"),
  notesPosted: (ctx, entry) => { state.summarizing.delete(entry.id); changed(ctx); },
  plan: { read: planStorage.read, save: (ctx, plan) => savePlan(ctx, plan) },
};

async function savePlan(ctx: CrewFeatureContext, plan: PlanDocument): Promise<void> {
  await planStorage.save(ctx, plan);
  ctx.emit("plan", { channelId: plan.channelId });
}

function channelOf(ctx: CrewFeatureContext, id: unknown): string {
  if (typeof id !== "string" || !ctx.roster().channels.some((channel) => channel.id === id)) throw new Error("That channel no longer exists.");
  return id;
}

export const meetings = defineCrewFeature<MeetingsApi>({
  id: "meetings",
  title: "Meeting notes",
  handlers: {
    snapshot: async (ctx) => ({
      notes: await storeOf(ctx).list(),
      pending: [...state.pending.values()],
      recording: state.recording,
      summarizing: Object.fromEntries([...state.summarizing].map(([id, entry]) => [id, { name: entry.name, since: entry.since }])),
    }),
    read: (ctx, id) => storeOf(ctx).read(id),
    importFiles: async (ctx) => {
      const paths = await ctx.app.pickFiles({ title: "Import a meeting recording", multiple: true, filters: [{ name: "Audio", extensions: AUDIO_EXTENSIONS }] });
      const ids: string[] = [];
      for (const path of paths) {
        const name = checkAudioName(path);
        const info = await stat(path);
        if (info.size > AUDIO_MAX_BYTES) throw new Error(`${name} is larger than 100 MB.`);
        const bytes = new Uint8Array(await readFile(path));
        ids.push(await transcribeInto(ctx, titleFromFile(name), "import", "imported",
          [{ bytes: checkBytes(bytes), offsetMs: 0, name, mimeType: MIME[extension(name)] ?? "application/octet-stream" }], info.mtime));
      }
      return ids;
    },
    importBytes: async (ctx, name, bytes) => {
      const clean = checkAudioName(name);
      return transcribeInto(ctx, titleFromFile(clean), "import", "imported",
        [{ bytes: checkBytes(bytes), offsetMs: 0, name: clean, mimeType: MIME[extension(clean)] ?? "application/octet-stream" }]);
    },
    importRecording: async (ctx, input) => {
      const value = (input ?? {}) as Partial<RecordingInput>;
      if (!Array.isArray(value.pieces) || !value.pieces.length) throw new Error("The recording is empty.");
      const endReason = END_REASONS.includes(value.endReason as EndReason) ? value.endReason as EndReason : "stopped";
      const startedAt = typeof value.startedAt === "number" && Number.isFinite(value.startedAt) ? new Date(value.startedAt) : new Date();
      let total = 0;
      const pieces = value.pieces.map((piece, index): AudioPiece => {
        const bytes = checkBytes(piece?.bytes);
        total += bytes.byteLength;
        const mimeType = typeof piece.mimeType === "string" && /^audio\/[a-z0-9.+-]+(;.*)?$/i.test(piece.mimeType) ? piece.mimeType.split(";")[0]! : "audio/webm";
        const offsetMs = typeof piece.offsetMs === "number" && piece.offsetMs >= 0 ? piece.offsetMs : 0;
        return { bytes, offsetMs, mimeType, name: `recording-${index + 1}.${mimeType.endsWith("ogg") ? "ogg" : mimeType.endsWith("mp4") ? "m4a" : "webm"}` };
      });
      if (total > AUDIO_MAX_BYTES) throw new Error("The recording is larger than 100 MB.");
      return transcribeInto(ctx, recordingTitle(startedAt), "recording", endReason, pieces, startedAt);
    },
    setRecording: (ctx, startedAt) => {
      state.recording = typeof startedAt === "number" && Number.isFinite(startedAt) ? { startedAt } : null;
      changed(ctx);
    },
    rename: async (ctx, id, title) => { const entry = await storeOf(ctx).rename(id, title); changed(ctx); return entry; },
    remove: async (ctx, id) => {
      const entry = await storeOf(ctx).find(id);
      if (!await ctx.app.confirm(`Delete "${entry.title}"?`, "The note and its transcript are deleted from the team folder.", "Delete")) return false;
      await storeOf(ctx).remove(id);
      state.summarizing.delete(entry.id);
      changed(ctx);
      return true;
    },
    reveal: async (ctx, id) => { const store = storeOf(ctx); await ctx.app.reveal(store.path(await store.find(id))); },
    summarize: async (ctx, id, chat) => {
      const entry = await storeOf(ctx).find(id);
      const target = chat as CrewChat | null;
      const roster = ctx.roster();
      const record = target?.kind === "bot" ? roster.bots.find((bot) => bot.id === target.id) : target?.kind === "channel" ? roster.channels.find((channel) => channel.id === target.id) : undefined;
      if (!target || !record) throw new Error("Choose a bot or a channel.");
      const prompt = [
        `Write the notes of the meeting "${entry.title}" (note id ${entry.id}).`,
        "Read its transcript with meeting_notes_read (every page), then save a short summary, the decisions, the action items with their owners and due dates, the open questions and the attendees with post_meeting_notes.",
        "If you have memory tools, remember the key facts and decisions.",
      ].join(" ");
      const conversation = await ctx.send(target, prompt);
      state.summarizing.set(entry.id, { chat: target, name: record.name, conversationId: conversation.id, since: new Date().toISOString() });
      changed(ctx);
    },
    planRead: async (ctx, channelId) => planStorage.read(ctx, channelOf(ctx, channelId)),
    planWrite: async (ctx, channelId, text, expected) => {
      const doc = await planStorage.read(ctx, channelOf(ctx, channelId));
      const next = writePlan(doc, text, "You", expected);
      if (next !== doc) await savePlan(ctx, next);
      return next;
    },
    planRestore: async (ctx, channelId, version) => {
      const doc = await planStorage.read(ctx, channelOf(ctx, channelId));
      const next = restorePlan(doc, version, "You");
      if (next !== doc) await savePlan(ctx, next);
      return next;
    },
    openVoiceNote: async (ctx, conversationId, path, show) => {
      if (typeof conversationId !== "string" || !ctx.chatFor(conversationId)) throw new Error("That chat no longer exists.");
      const full = await insideFolder(await ctx.app.workingDirectory(conversationId), path, "The voice note");
      if (extension(full) !== "mp3") throw new Error("That is not a voice note.");
      await (show === true ? ctx.app.reveal(full) : ctx.app.openPath(full));
    },
  },
  instructions: () => [
    "Meeting notes: the user records a meeting with this Mac's microphone or imports a recording from Meeting notes in the sidebar; each becomes a transcribed note you can list (meeting_notes_list), read (meeting_notes_read) and write notes into (post_meeting_notes).",
    "You cannot join video calls. When the user shares a meeting link or asks you to sit in on a call, say so and point them to Meeting notes > Record (tell everyone in the call that it is being recorded), then offer to write the notes from the transcript.",
  ].join("\n"),
  tools: (plan, ctx) => meetingTools(plan, ctx, deps),
  onRunStart: (run) => {
    for (const entry of state.summarizing.values()) if (entry.conversationId === run.conversationId && !entry.runId) entry.runId = run.runId;
  },
  onRunEnd: (run, ctx) => {
    let any = false;
    for (const [id, entry] of state.summarizing) if (entry.runId === run.runId) { state.summarizing.delete(id); any = true; }
    if (any) changed(ctx);
  },
});

