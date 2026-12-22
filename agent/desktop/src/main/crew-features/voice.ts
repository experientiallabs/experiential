import { randomUUID } from "node:crypto";
import { copyFile, lstat, mkdir, readFile, rm, stat, writeFile } from "node:fs/promises";
import { basename, extname, join } from "node:path";
import { BrowserWindow, clipboard, ClipboardItem, dialog, nativeImage, Notification, screen } from "electron";
import { sniffMime } from "../../../../src/media/files.js";
import {
  checkedBotVoice, checkedSettings, DEFAULT_MEDIA_SETTINGS, effectiveVoice, MAX_ATTACHED_IMAGE_BYTES, MAX_ATTACHED_IMAGES, MAX_VOICE_NOTE_CHARS, redactSecrets, speakable, VOICE_FEATURE,
  type BotVoice, CALL_ENDS, checkedTalkPanel, type CallRecord, type MediaSettings, type VoiceApi, type VoiceNote,
} from "../../crew-media.js";
import { microphoneStatus, openMicrophoneSettings, requestMicrophone } from "./microphone.js";
import { defineCrewFeature, type CrewFeatureContext, type CrewRunPlan, type CrewTool } from "./types.js";
import { TalkKeyListener } from "./voice-talk-key.js";
import { TalkPanel } from "./voice-talk-panel.js";
import { avatarDataUrl, bytesOf, ID, MAX_CALLS, MAX_MEDIA_BYTES, MEDIA_TYPES, text, VoiceHost } from "./voice-host.js";
import { countClips, mediaHandlers, pictureModel, runMedia, widgetTool } from "./voice-media.js";

/** The media instructions a bot runs with. */
function mediaInstructions(plan: CrewRunPlan, settings: MediaSettings, bot: BotVoice): string {
  const lines = [
    "## Voice and media",
    `- Make at most ${settings.imagesPerReply} image${settings.imagesPerReply === 1 ? "" : "s"} and ${settings.clipsPerReply} video clip${settings.clipsPerReply === 1 ? "" : "s"} per reply unless the user asks for more. Never remake a clip that failed or timed out without asking: clips cost credits.`,
    "- Pictures the user attaches are saved in attachments/ of your folder; open them with read.",
  ];
  const voice = effectiveVoice(bot, settings);
  if (bot.voiceNotes) lines.push("- You can send the user a short spoken note with send_voice_note (plain spoken words, no markdown). Do not repeat the note's words in your reply.");
  if (voice.everyReplyNote) lines.push("- The app sends the user a spoken copy of each of your replies as a voice note. Do not call send_voice_note for that.");
  if (plan.channel) lines.push("- Your teammates speak in their own voices when the user calls this channel.");
  return lines.join("\n");
}

export function createVoiceFeature(host = new VoiceHost()) {
  return defineCrewFeature<VoiceApi>({
    id: VOICE_FEATURE,
    title: "Voice",
    handlers: {
      ...mediaHandlers(host),
      catalog: (ctx) => host.gateway(ctx).catalog(true),
      settings: (ctx) => host.settings(ctx),
      saveSettings: async (ctx, patch) => {
        if (typeof patch !== "object" || patch === null) throw new Error("Invalid voice settings.");
        const next = checkedSettings({ ...await host.settings(ctx), ...patch });
        await ctx.writeJson("settings.json", next);
        talkListener.apply(next.talkAnywhere);
        return host.latest = next;
      },
      saveBotVoice: async (ctx, botId, patch) => {
        if (typeof patch !== "object" || patch === null) throw new Error("Invalid voice settings.");
        const bot = host.bot(ctx, botId);
        const next = checkedBotVoice({ ...host.botVoice(bot), ...patch });
        await ctx.setExtension({ kind: "bot", id: bot.id }, next);
        return next;
      },
      speak: async (ctx, request) => {
        const { text: said, botId, voice, requestId } = (request ?? {}) as { text?: unknown; botId?: unknown; voice?: unknown; requestId?: unknown };
        const settings = await host.settings(ctx);
        const bot = botId === undefined ? undefined : host.bot(ctx, botId);
        const chosen = typeof voice === "string" && voice ? voice : effectiveVoice(host.botVoice(bot), settings).voice;
        if (!chosen) throw new Error(bot ? `Pick a voice for ${bot.name} in its Voice tab, or a default voice in Settings > Voice.` : "Pick a default voice in Settings > Voice.");
        const controller = new AbortController();
        const id = typeof requestId === "string" && requestId.length <= 64 ? requestId : undefined;
        if (id) host.calls.set(id, controller);
        try { return await host.gateway(ctx).speak(settings, redactSecrets(text(said, "The text", 2_000)), chosen, controller.signal); }
        finally { if (id) host.calls.delete(id); }
      },
      cancel: (_ctx, requestId) => { if (typeof requestId === "string") host.calls.get(requestId)?.abort(); },
      transcribe: async (ctx, audio, mimeType) => ({
        text: await host.gateway(ctx).transcribe(await host.settings(ctx), bytesOf(audio, "The recording"), typeof mimeType === "string" ? mimeType : ""),
      }),
      microphone: () => microphoneStatus(),
      requestMicrophone: () => requestMicrophone(),
      openMicrophoneSettings: () => openMicrophoneSettings(),
      talkKeyAvailable: () => talkListener.available(),
      talkPanel: async (_ctx, view, lingerMs) => {
        const lingering = typeof lingerMs === "number" && Number.isFinite(lingerMs) ? Math.min(60_000, Math.max(0, lingerMs)) : undefined;
        await talkPanel.show(view === null ? null : checkedTalkPanel(view), lingering);
      },
      readMedia: async (ctx, conversationId, path) => {
        const file = await host.file(ctx, conversationId, path);
        if ((await stat(file)).size > MAX_MEDIA_BYTES) throw new Error("This file is too large to show here. Use Show in folder.");
        const bytes = new Uint8Array(await readFile(file));
        return { bytes, mimeType: sniffMime(bytes)?.mime ?? MEDIA_TYPES[extname(file).toLowerCase()] ?? "application/octet-stream" };
      },
      saveMedia: async (ctx, conversationId, path) => {
        const file = await host.file(ctx, conversationId, path);
        const owner = BrowserWindow.getFocusedWindow() ?? BrowserWindow.getAllWindows()[0];
        const options = { defaultPath: basename(file) };
        const chosen = owner ? await dialog.showSaveDialog(owner, options) : await dialog.showSaveDialog(options);
        if (chosen.canceled || !chosen.filePath) return false;
        await copyFile(file, chosen.filePath);
        return true;
      },
      copyImage: async (ctx, conversationId, path) => {
        const image = nativeImage.createFromPath(await host.file(ctx, conversationId, path));
        if (image.isEmpty()) throw new Error("Couldn't copy the image.");
        await clipboard.write([new ClipboardItem({ "image/png": new Blob([new Uint8Array(image.toPNG())], { type: "image/png" }) })]);
      },
      replyNote: async (ctx, conversationId, runId) => {
        if (typeof conversationId !== "string" || typeof runId !== "string") return null;
        return (await ctx.readJson<VoiceNote[]>("notes.json", [])).find((note) => note.conversationId === conversationId && note.runId === runId) ?? null;
      },
      voiceNote: async (ctx, id) => {
        if (typeof id !== "string" || !ID.test(id)) throw new Error("That voice note no longer exists.");
        const notes = await ctx.readJson<VoiceNote[]>("notes.json", []);
        const note = notes.find((entry) => entry.id === id);
        if (!note) throw new Error("That voice note no longer exists.");
        const audio = new Uint8Array(await readFile(join(ctx.dataDir, "notes", `${id}.mp3`)));
        return { note, audio, mimeType: sniffMime(audio)?.mime ?? "audio/mpeg" };
      },
      detachImage: async (ctx, conversationId, path) => {
        if (typeof conversationId !== "string" || typeof path !== "string") return;
        const pending = host.attached.get(conversationId) ?? [];
        if (!pending.some((entry) => entry.path === path)) return;
        const gone = pending.filter((entry) => entry.path === path || entry.stillOf === path);
        host.attached.set(conversationId, pending.filter((entry) => !gone.includes(entry)));
        for (const entry of gone) await rm(await host.file(ctx, conversationId, entry.path), { force: true }).catch(() => {});
      },
      attachedImages: (_ctx, conversationId) => typeof conversationId === "string" ? (host.attached.get(conversationId) ?? []).filter((entry) => !entry.stillOf).map((entry) => entry.path) : [],
      generateAvatar: async (ctx, botId, direction) => {
        const bot = host.bot(ctx, botId);
        const prompt = `A friendly square profile picture for an assistant named ${bot.name}${bot.role ? `, ${bot.role}` : ""}. ${text(direction, "The direction", 500)} Centered subject, simple background, no text or letters.`;
        const settings = await host.settings(ctx);
        return avatarDataUrl(await host.gateway(ctx).image(effectiveVoice(host.botVoice(bot), settings).imageModel, prompt));
      },
      avatarFromImage: (_ctx, data) => avatarDataUrl(bytesOf(data, "The picture")),
      calls: async (ctx, conversationId) => {
        if (typeof conversationId !== "string" || !ID.test(conversationId)) return [];
        return ctx.readJson<CallRecord[]>(`calls-${conversationId}.json`, []);
      },
      recordCall: async (ctx, value) => {
        const record = value as CallRecord;
        if (!record || typeof record.conversationId !== "string" || !ID.test(record.conversationId) || !ctx.chatFor(record.conversationId)) throw new Error("That chat no longer exists.");
        // A call that never connected leaves no record; one that ended by itself (silence, a lost microphone) does.
        const ended = CALL_ENDS.find((reason) => reason === record.ended);
        if (!Array.isArray(record.runIds) || (record.runIds.length === 0 && (ended === undefined || ended === "you"))) return;
        const clean: CallRecord = {
          id: randomUUID(), conversationId: record.conversationId, chatName: String(record.chatName ?? "").slice(0, 80),
          startedAt: Number(record.startedAt) || Date.now(), endedAt: Number(record.endedAt) || Date.now(),
          runIds: record.runIds.filter((id): id is string => typeof id === "string").slice(0, 200),
          requests: (Array.isArray(record.requests) ? record.requests : []).filter((entry): entry is string => typeof entry === "string").map((entry) => entry.slice(0, 2_000)).slice(0, 200),
          approvals: (Array.isArray(record.approvals) ? record.approvals : []).flatMap((entry: { tool?: unknown; outcome?: unknown }) =>
            typeof entry?.tool === "string" && (entry.outcome === "allowed" || entry.outcome === "denied") ? [{ tool: entry.tool.slice(0, 120), outcome: entry.outcome as "allowed" | "denied" }] : []).slice(0, 100),
          ...(ended && ended !== "you" ? { ended } : {}),
          ...(ended === "idle" && typeof record.idleMinutes === "number" && Number.isInteger(record.idleMinutes) && record.idleMinutes > 0 && record.idleMinutes <= 60 ? { idleMinutes: record.idleMinutes } : {}),
        };
        const file = `calls-${record.conversationId}.json`;
        await ctx.writeJson(file, [...await ctx.readJson<CallRecord[]>(file, []), clean].slice(-MAX_CALLS));
      },
    },
    tools: (plan, ctx) => [widgetTool(ctx, plan), {
      name: "attach_file",
      description: "Show the user a finished file from your folder in the chat: a picture, clip or audio file plays at full size (PNG, JPEG, GIF, WebP, MP4, WebM, MP3, WAV); any other file (a PDF, a document, a sheet) shows as a file card the user opens. Use it for a file you made or changed yourself, once it is written; media you generate with generate_image or generate_video is shown already.",
      parameters: { type: "object", properties: { path: { type: "string", description: "The file, relative to your folder." } }, required: ["path"], additionalProperties: false },
      readOnly: true,
      approval: "never",
      run: async (args) => {
        const file = await host.file(ctx, plan.conversationId, args.path);
        const info = await lstat(file);
        if (!info.isFile()) throw new Error("attach_file shows a file: that path is a folder, a link or a special file.");
        if (info.size > MAX_MEDIA_BYTES) throw new Error("That file is too large to show in the chat.");
        const type = MEDIA_TYPES[extname(file).toLowerCase()];
        return type && type !== "text/plain" && type !== "video/quicktime" ? `Showing ${String(args.path)} in the chat.` : `Showing ${String(args.path)} as a file card in the chat.`;
      },
    }, ...(host.botVoice(plan.speaker).voiceNotes ? [{
      name: "send_voice_note",
      description: `Send the user a short spoken note in your own voice, played with your reply. Write plain speakable words (no markdown, code or links), at most ${MAX_VOICE_NOTE_CHARS} characters. Do not repeat the note's words in your reply.`,
      parameters: { type: "object", properties: { text: { type: "string", description: "The words to say." } }, required: ["text"], additionalProperties: false },
      approval: "never",
      run: async (args, { signal }) => {
        const said = typeof args.text === "string" ? args.text.trim() : "";
        if (!said) throw new Error("send_voice_note needs text: the words to say.");
        if (said.length > MAX_VOICE_NOTE_CHARS) throw new Error(`Voice notes are limited to ${MAX_VOICE_NOTE_CHARS} characters; this one is ${said.length}. Shorten the note.`);
        const settings = await host.settings(ctx);
        const voice = effectiveVoice(host.botVoice(plan.speaker), settings).voice;
        if (!voice) throw new Error("No voice is set up for you. Answer in text; the user can pick a voice in your Voice tab.");
        const { audio } = await host.gateway(ctx).speak(settings, redactSecrets(said), voice, signal);
        const note: VoiceNote = { id: randomUUID(), conversationId: plan.conversationId, botId: plan.speaker.id, text: said, bytes: audio.byteLength, createdAt: Date.now() };
        await mkdir(join(ctx.dataDir, "notes"), { recursive: true, mode: 0o700 });
        await writeFile(join(ctx.dataDir, "notes", `${note.id}.mp3`), audio, { mode: 0o600 });
        await ctx.writeJson("notes.json", [...await ctx.readJson<VoiceNote[]>("notes.json", []), note]);
        return `Voice note ${note.id} attached. The user hears it with your reply.`;
      },
    } satisfies CrewTool] : [])],
    instructions: (plan) => {
      const pictures = host.attached.get(plan.conversationId) ?? [];
      const shown = pictures.filter((entry) => !entry.stillOf).map((entry) => {
        const stills = pictures.filter((still) => still.stillOf === entry.path).map((still) => still.path);
        return stills.length ? `${entry.path} (a clip; stills from it: ${stills.join(", ")})` : entry.path;
      });
      const attached = shown.length ? `\n- With this message the user attached: ${shown.join(", ")}. Look at the pictures with read before answering.` : "";
      return mediaInstructions(plan, host.latest, host.botVoice(plan.speaker)) + attached;
    },
    onRunStart: (run, ctx) => {
      if (!host.attached.has(run.conversationId)) return;
      host.attached.delete(run.conversationId);
      ctx.emit("attachments", { conversationId: run.conversationId });
    },
    onReady: async (ctx) => { talkTarget = ctx; talkListener.apply((await host.settings(ctx)).talkAnywhere); },
    media: async (plan, ctx) => {
      const settings = await host.settings(ctx);
      const voice = effectiveVoice(host.botVoice(plan.speaker), settings);
      const catalog = await host.gateway(ctx).catalog().catch(() => null);
      const speech = catalog ? settings.speechModel && catalog.speech.includes(settings.speechModel) ? settings.speechModel : catalog.speech[0] : undefined;
      const transcription = catalog ? settings.transcriptionModel && catalog.transcription.includes(settings.transcriptionModel) ? settings.transcriptionModel : catalog.transcription[0] : undefined;
      return {
        ...await runMedia(host, plan, ctx),
        ...(voice.imageModel ? { image: voice.imageModel } : {}), ...(voice.videoModel ? { video: voice.videoModel } : {}),
        ...(speech ? { speech } : {}), ...(transcription ? { transcription } : {}), ...(voice.voice && speech ? { voice: voice.voice } : {}),
      };
    },
    model: (plan, ctx) => pictureModel(host, plan, ctx),
    onRunEnd: async (run, ctx) => {
      if (await countClips(ctx, run.conversationId, run.runId).catch(() => false)) ctx.emit("clips");
      if (await replyNote(host, ctx, run).catch((error) => { console.warn(`[voice] reply note: ${(error as Error).message}`); return false; })) ctx.emit("notes", { conversationId: run.conversationId, runId: run.runId });
      if (BrowserWindow.getFocusedWindow() || !Notification.isSupported() || run.status === "aborted") return;
      const bot = run.chat.kind === "bot" ? ctx.roster().bots.find((entry) => entry.id === run.chat.id) : undefined;
      const channel = run.chat.kind === "channel" ? ctx.roster().channels.find((entry) => entry.id === run.chat.id) : undefined;
      if (bot && !host.botVoice(bot).notifications) return;
      const name = bot?.name ?? channel?.name;
      if (!name) return;
      const notice = new Notification({ title: name, body: run.status === "complete" ? "Replied." : "Stopped before finishing.", silent: false });
      notice.on("click", () => { const window = BrowserWindow.getAllWindows()[0]; window?.show(); window?.focus(); });
      notice.show();
    },
  });
}

export const voice = createVoiceFeature();

/** A reply cut to a voice note's length, at its last full sentence when there is one. */
export function noteText(reply: string): string {
  const spoken = speakable(reply).trim();
  if (spoken.length <= MAX_VOICE_NOTE_CHARS) return spoken;
  const cut = spoken.slice(0, MAX_VOICE_NOTE_CHARS);
  const end = Math.max(cut.lastIndexOf(". "), cut.lastIndexOf("! "), cut.lastIndexOf("? "));
  return end > MAX_VOICE_NOTE_CHARS / 2 ? cut.slice(0, end + 1) : cut;
}

/**
 * A voice note with every reply, made by the app (not asked of the model): when a bot's finished
 * reply has words and the bot did not send a note itself, its reply is spoken in its voice and kept
 * as a note of that run. True when a note was made.
 */
async function replyNote(host: VoiceHost, ctx: CrewFeatureContext, run: { conversationId: string; runId: string; status: string; chat: { kind: string; id: string } }): Promise<boolean> {
  if (run.status !== "complete" || run.chat.kind !== "bot") return false;
  const bot = ctx.roster().bots.find((entry) => entry.id === run.chat.id);
  const settings = await host.settings(ctx);
  const voice = effectiveVoice(host.botVoice(bot), settings);
  if (!bot || !voice.everyReplyNote || !voice.voice) return false;
  const turn = (await ctx.history(run.conversationId)).find((entry) => entry.id === run.runId);
  if (!turn || turn.events.some((event) => event.type === "tool_start" && event.name === "send_voice_note")) return false;
  const said = noteText(turn.events.flatMap((event) => event.type === "text" ? [event.delta] : []).join(""));
  if (!said) return false;
  const { audio } = await host.gateway(ctx).speak(settings, redactSecrets(said), voice.voice);
  const note: VoiceNote = { id: randomUUID(), conversationId: run.conversationId, botId: bot.id, text: said, bytes: audio.byteLength, createdAt: Date.now(), runId: run.runId };
  await mkdir(join(ctx.dataDir, "notes"), { recursive: true, mode: 0o700 });
  await writeFile(join(ctx.dataDir, "notes", `${note.id}.mp3`), audio, { mode: 0o600 });
  await ctx.writeJson("notes.json", [...await ctx.readJson<VoiceNote[]>("notes.json", []), note]);
  return true;
}

/** Where the global talk key reports to, once the feature is ready. */
let talkTarget: CrewFeatureContext | null = null;
/**
 * The global hold-to-talk hook: a native key helper calls it when the talk key goes down or up in
 * any app. The renderer talks on the call in progress, else dictates into the open chat.
 */
export function talkKeyChanged(state: "down" | "up"): void {
  talkTarget?.emit("talk-key", { state });
}
/** The talk panel at the bottom of the screen; clicking it brings the app forward on the chat it talked to. */
const talkPanel = new TalkPanel(() => ({
  createWindow: (options) => new BrowserWindow(options),
  workArea: () => screen.getDisplayNearestPoint(screen.getCursorScreenPoint()).workArea,
}), () => {
  const window = BrowserWindow.getAllWindows().find((entry) => entry.title !== "Talk");
  window?.show(); window?.focus();
  talkTarget?.emit("talk-open", {});
});
/** The native helper's held Control+Shift drives the talk key while Settings > Voice says so. */
const talkListener = new TalkKeyListener(talkKeyChanged);
export { mediaInstructions, VoiceHost };

/**
 * A bot's own voice settings changed from outside the voice feature (an allowed `propose_profile`):
 * written through the running voice feature, as its Voice tab would. Null while it is not ready.
 */
export async function saveBotVoiceFromApp(botId: string, patch: Partial<BotVoice>): Promise<BotVoice | null> {
  const ctx = talkTarget;
  if (!ctx) return null;
  const bot = ctx.roster().bots.find((entry) => entry.id === botId);
  if (!bot) throw new Error("That bot no longer exists.");
  const next = checkedBotVoice({ ...checkedBotVoice(bot.extensions[VOICE_FEATURE]), ...patch });
  await ctx.setExtension({ kind: "bot", id: bot.id }, next);
  return next;
}
