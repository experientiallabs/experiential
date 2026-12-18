import { mkdir, mkdtemp, readFile, readdir, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { Conversation, CrewBot, CrewChannel } from "../../shared.js";
import type { CrewRunPlan } from "../crew.js";
import { teamFilesDir } from "./knowledge-io.js";
import { meetings, resetMeetingsState, type MeetingsApi } from "./meetings.js";
import { MeetingStore, noteFile, transcriptOf } from "./meetings-store.js";
import { speechTarget, transcriptPage, TRANSCRIPT_PAGE_LINES } from "./meetings-tools.js";
import type { CrewFeatureContext, CrewTool } from "./types.js";

let root: string;
let ctx: CrewFeatureContext;
let emitted: string[];
let sent: { chat: unknown; prompt: string }[];
let confirmAnswer: boolean;
let picked: string[];
const bot: CrewBot = { id: "b0b0b0b0-0000-4000-8000-000000000001", name: "Nova", role: "", personality: "", model: "m", color: "green", avatar: { kind: "initial" }, pinned: false, hidden: false, unread: false, conversationId: "conv-nova", extensions: {} } as unknown as CrewBot;
const channel: CrewChannel = { id: "c0c0c0c0-0000-4000-8000-000000000002", name: "Launch", leadId: bot.id, memberIds: [], instructions: "", folder: "", responder: "lead", pinned: false, unread: false, conversationId: "conv-launch", extensions: {} } as unknown as CrewChannel;

const handler = <K extends keyof MeetingsApi>(name: K) => (...args: unknown[]) => (meetings.handlers![name] as (ctx: CrewFeatureContext, ...rest: unknown[]) => unknown)(ctx, ...args) as ReturnType<MeetingsApi[K]>;
const planFor = (inChannel: boolean): CrewRunPlan => ({ chat: inChannel ? { kind: "channel", id: channel.id } : { kind: "bot", id: bot.id }, conversationId: inChannel ? "conv-launch" : "conv-nova", prompt: "", speaker: bot, teammates: [], ...(inChannel ? { channel } : {}) });
const toolsOf = (inChannel = false) => new Map(meetings.tools!(planFor(inChannel), ctx).map((tool) => [tool.name, tool]));
const run = (tool: CrewTool | undefined, args: Record<string, unknown>, inChannel = false) => Promise.resolve(tool!.run(args, { plan: planFor(inChannel), signal: new AbortController().signal }));

function gatewayFetch(transcript: unknown) {
  const calls: { url: string; body?: unknown }[] = [];
  vi.stubGlobal("fetch", async (url: string, init?: RequestInit) => {
    calls.push({ url, body: init?.body });
    if (url.endsWith("/models")) return new Response(JSON.stringify({ data: [{ id: "chat-model" }, { id: "deepgram/nova-3" }] }));
    return new Response(JSON.stringify(transcript));
  });
  return calls;
}

beforeEach(async () => {
  resetMeetingsState();
  root = await mkdtemp(join(tmpdir(), "crew-meetings-"));
  emitted = []; sent = []; confirmAnswer = true; picked = [];
  const dataDir = join(root, "crew", "meetings");
  ctx = {
    id: "meetings", dataDir,
    readJson: async (file, fallback) => { try { return JSON.parse(await readFile(join(dataDir, file), "utf8")); } catch { return fallback; } },
    writeJson: async (file, value) => { await mkdir(dataDir, { recursive: true }); await writeFile(join(dataDir, file), JSON.stringify(value)); },
    roster: () => ({ version: 2, bots: [bot], channels: [channel] }) as never,
    chatFor: (id) => id === "conv-nova" ? { kind: "bot", id: bot.id } : null,
    setExtension: async () => {},
    emit: (name) => { emitted.push(name); },
    send: async (chat, prompt) => { sent.push({ chat, prompt }); return { id: "conv-nova" } as Conversation; },
    app: {
      workingDirectory: async () => { const dir = join(root, "work"); await mkdir(dir, { recursive: true }); return dir; },
      gateway: async () => ({ baseUrl: "http://gw.test/v1", apiKey: "xpl_test_key_0000" }),
      skills: {} as never,
      reveal: vi.fn(async () => {}), openPath: vi.fn(async () => {}),
      pickFiles: async () => picked, pickSaveTarget: async () => null,
      confirm: async () => confirmAnswer,
    },
  };
});
afterEach(async () => { vi.unstubAllGlobals(); await rm(root, { recursive: true, force: true }); });

describe("meeting notes", () => {
  it("imports a picked audio file into a dated Markdown note in the team folder", async () => {
    const audio = join(root, "Weekly_sync.mp3");
    await writeFile(audio, new Uint8Array([1, 2, 3, 4]));
    picked = [audio];
    const calls = gatewayFetch({ utterances: [{ start: 0, end: 3, speaker: 0, transcript: "We ship Friday." }, { start: 4, end: 9, speaker: 1, transcript: "I'll write the release notes." }] });
    const [id] = await handler("importFiles")();
    expect(calls.map((call) => call.url)).toEqual(["http://gw.test/v1/models", "http://gw.test/v1/audio/transcriptions"]);
    expect((calls[1]!.body as FormData).get("model")).toBe("deepgram/nova-3");
    const snapshot = await handler("snapshot")();
    expect(snapshot.pending).toEqual([]);
    const entry = snapshot.notes[0]!;
    expect(entry).toMatchObject({ id, title: "Weekly sync", model: "deepgram/nova-3", speakers: ["Speaker 1", "Speaker 2"], durationMs: 9000, source: "import" });
    expect(entry.file).toMatch(/^\d{4}-\d{2}-\d{2}-weekly-sync\.md$/);
    const text = await readFile(join(teamFilesDir(ctx), "meetings", entry.file), "utf8");
    expect(text).toContain("# Weekly sync");
    expect(text).toContain("- Speakers: Speaker 1, Speaker 2");
    expect(text).toContain("[0:00] Speaker 1: We ship Friday.\n[0:04] Speaker 2: I'll write the release notes.");
    expect(emitted).toContain("changed");
  });

  it("refuses non-audio and oversized drops, and recordings name their pieces", async () => {
    await expect(handler("importBytes")("notes.txt", new Uint8Array([1]))).rejects.toThrow(/Import an audio file/);
    await expect(handler("importBytes")("a.mp3", new Uint8Array())).rejects.toThrow("The audio file is empty.");
    await expect(handler("importBytes")("a.mp3", "nope")).rejects.toThrow("That is not an audio file.");
    const calls = gatewayFetch({ text: "Hello." });
    const id = await handler("importRecording")({ pieces: [{ bytes: new Uint8Array([1]), offsetMs: 0, mimeType: "audio/webm;codecs=opus" }], endReason: "silence", startedAt: Date.UTC(2026, 11, 17, 15, 0) });
    const { entry } = await handler("read")(id);
    expect(entry).toMatchObject({ source: "recording", endReason: "silence" });
    expect(entry.title).toMatch(/^Meeting Dec 17, /);
    expect(((calls[1]!.body as FormData).get("file") as File).name).toBe("recording-1.webm");
  });

  it("renames, reveals and deletes only after confirming", async () => {
    gatewayFetch({ text: "Hi." });
    const id = await handler("importBytes")("call.m4a", new Uint8Array([1]));
    const renamed = await handler("rename")(id, "  # Design review\n");
    expect(renamed.title).toBe("Design review");
    const folder = join(teamFilesDir(ctx), "meetings");
    expect(await readdir(folder)).toEqual([renamed.file]);
    await handler("reveal")(id);
    expect(ctx.app.reveal).toHaveBeenCalledWith(join(folder, renamed.file));
    confirmAnswer = false;
    expect(await handler("remove")(id)).toBe(false);
    confirmAnswer = true;
    expect(await handler("remove")(id)).toBe(true);
    expect(await readdir(folder)).toEqual([]);
    expect((await handler("snapshot")()).notes).toEqual([]);
  });

  it("asks a bot to write the notes, which it saves with post_meeting_notes", async () => {
    gatewayFetch({ text: "Budget approved." });
    const id = await handler("importBytes")("budget.wav", new Uint8Array([1]));
    await handler("summarize")(id, { kind: "bot", id: bot.id });
    expect(sent[0]!.prompt).toContain(`note id ${id}`);
    expect(sent[0]!.prompt).toContain("post_meeting_notes");
    expect((await handler("snapshot")()).summarizing[id]?.name).toBe("Nova");
    await expect(handler("summarize")(id, { kind: "bot", id: "gone" })).rejects.toThrow("Choose a bot or a channel.");

    const tools = toolsOf();
    expect(await run(tools.get("meeting_notes_list"), {})).toContain(`${id}: "budget", `);
    const answer = await run(tools.get("post_meeting_notes"), {
      note_id: id, title: "Budget review", summary: "The budget passed.", decisions: ["Approve Q1 budget"],
      action_items: [{ item: "Send the numbers", owner: "Ana", due: "Friday" }, { owner: "nobody" }], open_questions: ["Hiring?"], attendees: ["Ana", "Ben"],
    });
    expect(answer).toContain('Saved the notes in "Budget review"');
    expect((await handler("snapshot")()).summarizing[id]).toBeUndefined();
    const { text, entry } = await handler("read")(id);
    expect(entry.notes?.actionItems).toEqual([{ item: "Send the numbers", owner: "Ana", due: "Friday" }]);
    expect(text).toContain("- [ ] **Ana**: Send the numbers (due Friday)");
    expect(text).toContain("### Attendees\n\nAna, Ben");
    expect(transcriptOf(text)).toBe("[0:00] Budget approved.");
    const read = await run(tools.get("meeting_notes_read"), { note_id: id });
    expect(read).toContain("Notes:\n### Summary\n\nThe budget passed.");
    expect(read).toContain("Transcript, page 1 of 1:\n\n[0:00] Budget approved.");
    await expect(run(tools.get("post_meeting_notes"), { note_id: id })).rejects.toThrow("Write a summary.");
  });

  it("stops a recording when a bot asks", async () => {
    const tools = toolsOf();
    expect(await run(tools.get("meeting_recording_stop"), {})).toBe("Nothing is being recorded.");
    await handler("setRecording")(Date.now() - 65_000);
    expect(await run(tools.get("meeting_notes_list"), {})).toMatch(/^Recording in progress \(1:0[5-6]\)\./);
    expect(await run(tools.get("meeting_recording_stop"), {})).toContain("Stopping the recording.");
    expect(emitted).toContain("stop-recording");
  });

  it("keeps the tool list the same whatever the data, with room_plan only in channels", async () => {
    const before = JSON.stringify(meetings.tools!(planFor(false), ctx).map(({ name, description, parameters }) => ({ name, description, parameters })));
    gatewayFetch({ text: "x" });
    await handler("importBytes")("a.mp3", new Uint8Array([1]));
    expect(JSON.stringify(meetings.tools!(planFor(false), ctx).map(({ name, description, parameters }) => ({ name, description, parameters })))).toBe(before);
    expect(toolsOf(false).has("room_plan")).toBe(false);
    expect(toolsOf(true).has("room_plan")).toBe(true);
    for (const tool of toolsOf(true).values()) expect(tool.approval).toBe("never");
  });
});

describe("room plan and what_changed", () => {
  it("reads, writes with a version check, lists history and restores", async () => {
    const plan = toolsOf(true).get("room_plan");
    expect(await run(plan, { action: "read" }, true)).toContain("The plan is empty (version 0)");
    expect(await run(plan, { action: "write", text: "# Launch\n- ship", expected_version: 0 }, true)).toBe("Saved the plan as version 1.");
    await expect(run(plan, { action: "write", text: "other", expected_version: 0 }, true)).rejects.toThrow(/The plan changed since version 0/);
    const doc = await handler("planWrite")(channel.id, "# Launch\n- ship\n- test", 1);
    expect(doc.versions.at(-1)).toMatchObject({ version: 2, by: "You" });
    expect(await run(plan, { action: "history" }, true)).toMatch(/^v2 by You/);
    expect(await run(plan, { action: "restore", version: 1 }, true)).toBe("Restored version 1 as version 3.");
    expect(await run(plan, { action: "read" }, true)).toContain("Plan version 3 (by Nova");
    await expect(handler("planRead")("missing")).rejects.toThrow("That channel no longer exists.");
  });

  it("compares texts and team files, and refuses paths outside the team folder", async () => {
    const tool = toolsOf().get("what_changed");
    await mkdir(teamFilesDir(ctx), { recursive: true });
    await writeFile(join(teamFilesDir(ctx), "v1.md"), "Alpha. Beta.");
    expect(await run(tool, { before_file: "v1.md", after_text: "Beta. Alpha. Gamma." })).toBe(
      "v1.md -> after text: 1 added, 0 removed, 1 moved, 1 unchanged.\nAdded (1):\n+ Gamma.\nMoved (1):\n~ Alpha.");
    await expect(run(tool, { before_file: "../meetings/notes.json", after_text: "x" })).rejects.toThrow("before_file must stay inside its folder.");
    await expect(run(tool, { before_file: "/etc/hosts", after_text: "x" })).rejects.toThrow("before_file is a path relative to its folder.");
    await expect(run(tool, { after_text: "x" })).rejects.toThrow("Give before_text or before_file.");
  });
});

describe("helpers", () => {
  it("pages long transcripts", () => {
    const transcript = Array.from({ length: TRANSCRIPT_PAGE_LINES + 3 }, (_, at) => `[0:00] line ${at}`).join("\n");
    expect(transcriptPage(transcript, 2)).toEqual({ text: `[0:00] line ${TRANSCRIPT_PAGE_LINES}\n[0:00] line ${TRANSCRIPT_PAGE_LINES + 1}\n[0:00] line ${TRANSCRIPT_PAGE_LINES + 2}`, pages: 2 });
    expect(() => transcriptPage(transcript, 3)).toThrow("The transcript has 2 pages.");
  });

  it("names speech files", () => {
    expect(speechTarget("intro", "x", "speech")).toBe("intro.mp3");
    expect(speechTarget("a/b.wav", "x", "speech")).toBe("a/b.mp3");
    expect(speechTarget(undefined, "Good morning team, quick update", "voice-notes", new Date("2026-12-17T09:30:00Z"))).toBe("voice-notes/2026-12-17-09-30-00-good-morning-team-quick-update.mp3");
  });

  it("drops index entries whose file was deleted outside the app", async () => {
    let index = { version: 1 as const, notes: [] as never[] };
    const store = new MeetingStore(join(root, "m"), { read: async () => index, write: async (next) => { index = next as never; } });
    const entry = await store.create({ title: "A", source: "import", endReason: "imported", transcription: { model: "m", lines: [], speakers: [], durationMs: 0 } });
    expect(noteFile(entry, "")).toContain("_No speech found._");
    await rm(store.path(entry));
    expect(await store.list()).toEqual([]);
  });
});
