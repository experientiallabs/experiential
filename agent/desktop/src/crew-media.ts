/**
 * Crew's voice and media vocabulary, shared by the voice feature's host module and its renderer:
 * the settings shapes, the gateway's speech voices, how a model id is classified, and the text
 * helpers read aloud uses. Pure functions only; no Electron or DOM.
 */
import { redactText } from "./redact.js";

/** The voice feature's id: its IPC channels, data folder and extensions key. */
export const VOICE_FEATURE = "voice";

/** Playback speeds offered for read aloud, voice notes and calls. */
export const PLAYBACK_RATES = [0.75, 1, 1.25, 1.5, 1.75, 2] as const;
/** How long a quiet pause ends your turn in a take-turns call, in seconds. */
export const TURN_PAUSES = [1.2, 1.7, 2.5, 3.5] as const;
/** Minutes of silence before a call hangs up by itself; 0 never does. */
export const CALL_IDLE_MINUTES = [1, 2, 5, 10, 15, 30, 0] as const;
/** The longest note send_voice_note speaks. */
export const MAX_VOICE_NOTE_CHARS = 1_000;
/** One speech request's text: Deepgram's Aura lanes take 2,000 characters; we stay well under. */
export const MAX_UTTERANCE_CHARS = 500;
/** The first utterance is short so the first sound comes quickly. */
export const FIRST_UTTERANCE_CHARS = 90;
/** The longest recording one transcription request carries (about six minutes of 16 kHz WAV). */
export const MAX_RECORDING_BYTES = 12 * 1024 * 1024;
/** Images a user may attach to one message, and each image's size. */
export const MAX_ATTACHED_IMAGES = 10;
export const MAX_ATTACHED_IMAGE_BYTES = 10 * 1024 * 1024;
/** An attached clip's size; stills sampled from it go to the bot. */
export const MAX_ATTACHED_VIDEO_BYTES = 100 * 1024 * 1024;
/** Stills sampled from an attached clip. */
export const CLIP_FRAMES = 4;
/** The sample every voice reads when you try it. */
export const VOICE_SAMPLE = "Hello. I finished the report and left two notes for you in the chat.";

/** Languages the gateway's Aura voices speak and Deepgram's Nova models hear. */
export const VOICE_LANGUAGES = { en: "English", es: "Spanish", de: "German", fr: "French", it: "Italian", ja: "Japanese", nl: "Dutch" } as const;
export type VoiceLanguage = keyof typeof VOICE_LANGUAGES;

/** The gateway's Deepgram Aura-2 voices, by language (the engine checks the same list). */
export const AURA_VOICES: Record<VoiceLanguage, readonly string[]> = {
  en: ["amalthea", "andromeda", "apollo", "arcas", "aries", "asteria", "athena", "atlas", "aurora", "callista", "cora", "cordelia", "delia", "draco", "electra",
    "harmonia", "helena", "hera", "hermes", "hyperion", "iris", "janus", "juno", "jupiter", "luna", "mars", "minerva", "neptune", "odysseus", "ophelia",
    "orion", "orpheus", "pandora", "phoebe", "pluto", "saturn", "selene", "thalia", "theia", "vesta", "zeus"],
  es: ["agustina", "alvaro", "antonia", "aquila", "carina", "celeste", "diana", "estrella", "gloria", "javier", "leon", "luciano", "nestor", "olivia",
    "selena", "silvia", "sirio", "valentina", "valerio"],
  de: ["aurelia", "elara", "fabian", "julius", "kara", "lara", "viktoria"],
  fr: ["agathe", "hector"],
  it: ["cesare", "cinzia", "demetra", "dionisio", "elio", "flavio", "livia", "maia", "melia"],
  ja: ["ama", "ebisu", "fujin", "izanami", "uzume"],
  nl: ["beatrix", "cornelia", "daphne", "hestia", "lars", "leda", "rhea", "roman", "sander"],
};
/** The voice a new install reads in. */
export const DEFAULT_VOICE = "thalia";

export interface VoiceOption { id: string; label: string; language: VoiceLanguage }
/** Every voice, with a display name ("Thalia") and its language. */
export const VOICE_OPTIONS: readonly VoiceOption[] = (Object.entries(AURA_VOICES) as [VoiceLanguage, readonly string[]][])
  .flatMap(([language, names]) => names.map((id) => ({ id, label: id[0]!.toUpperCase() + id.slice(1), language })));
export const voiceLabel = (id: string | null | undefined) => VOICE_OPTIONS.find((voice) => voice.id === id)?.label ?? id ?? "";
export const isVoice = (value: unknown): value is string => typeof value === "string" && VOICE_OPTIONS.some((voice) => voice.id === value);

/** What a voice check heard: the models it used (ids, shown by their names) and the words heard back. */
export interface VoiceTestResult { speech: string; listening: string; said: string; heard: string }

/** App-wide voice and media settings (Settings > Voice, Settings > Images and video). */
export interface MediaSettings {
  /** Text-to-speech model; null picks the gateway's Deepgram Aura model (the voices are Aura's, so only Aura models are offered). */
  speechModel: string | null;
  /** Speech-to-text model; null picks Deepgram Nova-3, else the first transcription model. */
  transcriptionModel: string | null;
  /** The voice bots without their own speak in; null means no voice is set up. */
  defaultVoice: string | null;
  playbackRate: number;
  /** Every bot also sends each reply as a voice note, unless the bot says otherwise. */
  everyReplyNote: boolean;
  /** The quiet that ends your turn in a call, in seconds. */
  turnPause: number;
  /** A call hangs up after this many minutes with nothing said by either side; 0 never. */
  callIdleMinutes: number;
  /** On a call, replies to messages you type are read aloud too (off: only spoken turns are). */
  readTypedOnCall: boolean;
  /** The language you speak; null leaves it to the model (Deepgram defaults to English). */
  language: VoiceLanguage | null;
  /** Image model for bots and avatars; null lets each request pick the best listed one. */
  imageModel: string | null;
  /** The image model that makes a picture when the chosen one fails; null for none. */
  backupImageModel: string | null;
  imagesPerReply: number;
  /** Image detail for models that take one; auto leaves it to the model. */
  imageQuality: "auto" | "low" | "medium" | "high";
  /** The model a message with pictures goes to when the bot's own model cannot see them; null picks one. */
  pictureModel: string | null;
  videoModel: string | null;
  clipsPerReply: number;
  /** Credits a day bots may spend on clips (1 credit = 1 cent), counted from each clip's cost or published price. */
  videoDailyCredits: number;
  /** The microphone dictation, calls and meetings record from (a device id of this computer); null is the system default. */
  microphone: string | null;
  /** That microphone's name, to say which one is missing when it is unplugged. */
  microphoneLabel: string | null;
  /** Hold the talk key (Control+Shift) in any app to talk on a call or dictate; needs the native key helper. */
  talkAnywhere: boolean;
}
export const DEFAULT_MEDIA_SETTINGS: MediaSettings = {
  speechModel: null, transcriptionModel: null, defaultVoice: DEFAULT_VOICE, playbackRate: 1, everyReplyNote: false, turnPause: 1.7, callIdleMinutes: 5, readTypedOnCall: true, language: null,
  imageModel: null, backupImageModel: null, imagesPerReply: 4, imageQuality: "auto", pictureModel: null, videoModel: null, clipsPerReply: 12, videoDailyCredits: 2_000, microphone: null, microphoneLabel: null, talkAnywhere: false,
};

/** One bot's voice and media settings: `extensions.voice` on the bot. Null fields follow the app's. */
export interface BotVoice {
  voice: string | null;
  /** Speak this bot's replies as they arrive, even when another chat is open. */
  readAloud: boolean;
  /** The bot may send spoken notes (the send_voice_note tool). */
  voiceNotes: boolean;
  everyReplyNote: boolean | null;
  playbackRate: number | null;
  /** A desktop notice when the bot finishes or needs you while the window is in the background. */
  notifications: boolean;
  imageModel: string | null;
  videoModel: string | null;
}
export const DEFAULT_BOT_VOICE: BotVoice = { voice: null, readAloud: false, voiceNotes: true, everyReplyNote: null, playbackRate: null, notifications: true, imageModel: null, videoModel: null };

const clampTo = <T extends number>(values: readonly T[], value: unknown, fallback: T): T => values.includes(value as T) ? value as T : fallback;
const range = (value: unknown, min: number, max: number, fallback: number) =>
  typeof value === "number" && Number.isInteger(value) && value >= min && value <= max ? value : fallback;
const modelId = (value: unknown) => typeof value === "string" && /^[A-Za-z0-9._:/-]{1,160}$/.test(value) ? value : null;

/** Settings from disk or the renderer, with anything unknown replaced by its default. */
export function checkedSettings(value: unknown): MediaSettings {
  const raw = (value ?? {}) as Partial<Record<keyof MediaSettings, unknown>>;
  const d = DEFAULT_MEDIA_SETTINGS;
  const microphone = typeof raw.microphone === "string" && /^[A-Za-z0-9+/=_-]{1,256}$/.test(raw.microphone) ? raw.microphone : null;
  return {
    speechModel: modelId(raw.speechModel), transcriptionModel: modelId(raw.transcriptionModel),
    defaultVoice: raw.defaultVoice === null ? null : isVoice(raw.defaultVoice) ? raw.defaultVoice : d.defaultVoice,
    playbackRate: clampTo(PLAYBACK_RATES, raw.playbackRate, 1), everyReplyNote: raw.everyReplyNote === true,
    turnPause: clampTo(TURN_PAUSES, raw.turnPause, 1.7),
    callIdleMinutes: clampTo(CALL_IDLE_MINUTES, raw.callIdleMinutes, 5), readTypedOnCall: raw.readTypedOnCall !== false,
    language: typeof raw.language === "string" && Object.hasOwn(VOICE_LANGUAGES, raw.language) ? raw.language as VoiceLanguage : null,
    imageModel: modelId(raw.imageModel), backupImageModel: modelId(raw.backupImageModel), imagesPerReply: range(raw.imagesPerReply, 1, 10, d.imagesPerReply),
    imageQuality: (["auto", "low", "medium", "high"] as const).find((quality) => quality === raw.imageQuality) ?? "auto",
    pictureModel: modelId(raw.pictureModel),
    videoModel: modelId(raw.videoModel), clipsPerReply: range(raw.clipsPerReply, 1, 30, d.clipsPerReply),
    videoDailyCredits: range(raw.videoDailyCredits, 100, 100_000, d.videoDailyCredits),
    microphone, microphoneLabel: microphone && typeof raw.microphoneLabel === "string" ? raw.microphoneLabel.slice(0, 120) : null,
    talkAnywhere: raw.talkAnywhere === true,
  };
}

/** A bot's voice settings, with anything unknown replaced by its default. */
export function checkedBotVoice(value: unknown): BotVoice {
  const raw = (value ?? {}) as Partial<Record<keyof BotVoice, unknown>>;
  return {
    voice: isVoice(raw.voice) ? raw.voice : null, readAloud: raw.readAloud === true, voiceNotes: raw.voiceNotes !== false,
    everyReplyNote: typeof raw.everyReplyNote === "boolean" ? raw.everyReplyNote : null,
    playbackRate: raw.playbackRate === null || raw.playbackRate === undefined ? null : clampTo(PLAYBACK_RATES, raw.playbackRate, 1),
    notifications: raw.notifications !== false, imageModel: modelId(raw.imageModel), videoModel: modelId(raw.videoModel),
  };
}

/** What a bot actually uses: its own choice, else the app's. */
export function effectiveVoice(bot: BotVoice, app: MediaSettings) {
  return {
    voice: bot.voice ?? app.defaultVoice, ownVoice: bot.voice !== null,
    playbackRate: bot.playbackRate ?? app.playbackRate,
    everyReplyNote: bot.voiceNotes && (bot.everyReplyNote ?? app.everyReplyNote),
    imageModel: bot.imageModel ?? app.imageModel, videoModel: bot.videoModel ?? app.videoModel,
  };
}

/**
 * A model the audio surfaces may use: its id, and when the listing publishes them, what it reads
 * and writes (`GET /api/v1/models` `architecture`) and its vendor (the `deepgram/` of `deepgram/deepgram-aura-2`).
 */
export interface AudioCandidate { id: string; input?: readonly string[]; output?: readonly string[]; vendor?: string }

const only = (values: readonly string[] | undefined, value: string) => values?.length === 1 && values[0] === value;
const bareName = (id: string) => id.toLowerCase().split("/").at(-1)!.split(":")[0]!;

/**
 * Which audio surface a model serves: by its declared modalities (text in, audio out is speech;
 * audio in, text out is transcription) when the listing publishes them, else by the gateway's
 * real model names (`deepgram-aura-2`, `deepgram-nova-3`, `whisper-1`, `tts-1`). A chat model that
 * merely shares a name (Amazon's `nova-2-lite-v1`) is never transcription.
 */
export function audioKind(model: AudioCandidate | string): "speech" | "transcription" | null {
  const candidate = typeof model === "string" ? { id: model } : model;
  if (candidate.input && candidate.output) {
    if (only(candidate.input, "text") && only(candidate.output, "audio")) return "speech";
    if (only(candidate.input, "audio") && only(candidate.output, "text")) return "transcription";
    return null;
  }
  const name = bareName(candidate.id);
  if (/^(deepgram-)?aura(-|$)/.test(name) || /(^|[-_.])tts([-_.]|$)/.test(name) || name.startsWith("eleven_")) return "speech";
  if (/^deepgram-nova(-|$)/.test(name) || /^nova-[23](-(general|medical|meeting|phonecall|finance|voicemail|video|conversationalai|drivethru|automotive))?$/.test(name)
    || /^(deepgram-)?flux(-|$)/.test(name) || name.includes("whisper") || name.includes("transcribe")) return "transcription";
  return null;
}

/**
 * The voices a speech model speaks: Deepgram Aura's for Deepgram's Aura models, otherwise none we
 * can name (so the model is not offered: a voice is never sent to a model of another provider).
 */
export function speechVoices(model: AudioCandidate | string): readonly VoiceOption[] {
  const candidate = typeof model === "string" ? { id: model } : model;
  const name = bareName(candidate.id);
  const deepgram = candidate.vendor === undefined || candidate.vendor === "deepgram";
  return deepgram && /^(deepgram-)?aura(-|$)/.test(name) ? VOICE_OPTIONS : [];
}

/** The speech and transcription models a key can call, Deepgram first (speech only where we have its voices). */
export function audioModels(models: readonly (AudioCandidate | string)[]): { speech: string[]; transcription: string[] } {
  const candidates = models.map((model) => typeof model === "string" ? { id: model } : model);
  const deepgram = (candidate: AudioCandidate) => candidate.vendor === "deepgram" || bareName(candidate.id).startsWith("deepgram-");
  // The preferred Deepgram model, then Deepgram's others, then the rest in the listing's order.
  const order = (preferred: RegExp) => (a: AudioCandidate, b: AudioCandidate) =>
    Number(preferred.test(bareName(b.id))) - Number(preferred.test(bareName(a.id))) || Number(deepgram(b)) - Number(deepgram(a));
  return {
    speech: candidates.filter((candidate) => audioKind(candidate) === "speech" && speechVoices(candidate).length > 0)
      .sort(order(/^(deepgram-)?aura-2$/)).map((candidate) => candidate.id),
    transcription: candidates.filter((candidate) => audioKind(candidate) === "transcription")
      .sort(order(/^(deepgram-)?nova-3$/)).map((candidate) => candidate.id),
  };
}

/** Rewrites markdown into words worth saying: prose stays, code and tables are named, syntax goes. */
export function speakable(markdown: string): string {
  return markdown
    .replace(/```[\s\S]*?(```|$)/g, " There is a code block in the chat. ")
    .replace(/^\s*\|.*\|\s*$(\n^\s*\|.*\|\s*$)*/gm, " There is a table in the chat. ")
    .replace(/!\[([^\]]*)\]\([^)]*\)/g, (_all, alt: string) => alt ? ` Image: ${alt}. ` : " An image. ")
    .replace(/\[([^\]]+)\]\([^)]*\)/g, "$1")
    .replace(/https?:\/\/\S+/g, "a link")
    .replace(/`([^`]+)`/g, "$1")
    .replace(/^\s{0,3}#{1,6}\s+/gm, "")
    .replace(/^\s*[-*+]\s+/gm, "")
    .replace(/^\s*>\s?/gm, "")
    .replace(/(\*\*|__|\*|_|~~)(?=\S)([^\n]*?\S)\1/g, "$2")
    .replace(/\s+/g, " ")
    .trim();
}

/** Masks anything shaped like a key or token before text leaves for a voice (the one redactor, `redact.ts`). */
export function redactSecrets(text: string): string {
  return redactText(text, { mask: "a hidden key" });
}

/** Splits text into utterances at sentence ends: a short first one, the rest up to the cap. */
export function utterances(text: string, first = FIRST_UTTERANCE_CHARS, cap = MAX_UTTERANCE_CHARS): string[] {
  const sentences = text.match(/[^.!?。！？]+[.!?。！？]+["')\]]*\s*|[^.!?。！？]+$/g)?.map((part) => part.trim()).filter(Boolean) ?? [];
  const out: string[] = [];
  let current = "";
  const limit = () => out.length === 0 ? first : cap;
  const push = () => { if (current) out.push(current); current = ""; };
  for (const sentence of sentences) {
    if (sentence.length > limit()) {
      push();
      // A sentence longer than the cap splits at word boundaries.
      let rest = sentence;
      while (rest.length > limit()) {
        const cut = rest.lastIndexOf(" ", limit());
        const at = cut > 20 ? cut : limit();
        out.push(rest.slice(0, at).trim());
        rest = rest.slice(at).trim();
      }
      current = rest;
      continue;
    }
    if (current && current.length + 1 + sentence.length > limit()) push();
    current = current ? `${current} ${sentence}` : sentence;
  }
  push();
  return out;
}

/** A spoken yes or no to an approval; anything else is unclear. Filler is never consent. */
export function spokenDecision(transcript: string): "yes" | "no" | null {
  const words = transcript.toLowerCase().replace(/[^a-z' ]+/g, " ").trim().split(/\s+/).filter(Boolean);
  if (words.length === 0 || words.length > 6) return null;
  const yes = ["yes", "yeah", "yep", "allow", "approve", "approved", "go", "proceed", "confirm", "do", "it"];
  const no = ["no", "nope", "deny", "denied", "don't", "dont", "stop", "cancel", "decline", "not"];
  const hasNo = words.some((word) => no.includes(word));
  const hasYes = words.some((word) => ["yes", "yeah", "yep", "allow", "approve", "approved", "proceed", "confirm"].includes(word));
  if (hasNo && !hasYes) return "no";
  if (hasYes && !hasNo && words.every((word) => yes.includes(word) || ["please", "go", "ahead", "sure"].includes(word))) return "yes";
  return null;
}

/** Whether a spoken turn asks to end the call. */
export const hangUpPhrase = (transcript: string) => /^(please )?(hang up|end (the )?call|goodbye|bye)[.! ]*$/i.test(transcript.trim());

/** "1:05" for 65 seconds. */
export const clock = (seconds: number) => `${Math.floor(seconds / 60)}:${String(Math.floor(seconds % 60)).padStart(2, "0")}`;

/** One finished take-turns call, kept so the chat shows a row for it. */
export interface CallRecord {
  id: string;
  conversationId: string;
  /** The bot called, or the channel. */
  chatName: string;
  startedAt: number;
  endedAt: number;
  /** The runs the call's spoken turns started, in order. */
  runIds: string[];
  requests: string[];
  approvals: { tool: string; outcome: "allowed" | "denied" }[];
  /** Why the call ended when you did not hang up: minutes of silence, the microphone was lost, or the chat was deleted. */
  ended?: CallEnd;
  /** The minutes of silence that ended an idle call. */
  idleMinutes?: number;
}
/** How a call ended. "you": you hung up, said goodbye or left its chat. */
export type CallEnd = "you" | "idle" | "mic-lost" | "chat-deleted";
export const CALL_ENDS: readonly CallEnd[] = ["you", "idle", "mic-lost", "chat-deleted"];

/** A voice note a bot sent, with its words (the transcript). */
export interface VoiceNote {
  id: string; conversationId: string; botId: string; text: string; bytes: number; createdAt: number;
  /** A note the app made of a whole reply (a voice note with every reply): the run it reads. */
  runId?: string;
}

/** Clip spending: today's total (local day) and the first clip ever made, which carries the one-time notice. */
export interface ClipSpend { day: string; usd: number; firstClip: { conversationId: string; runId: string; toolId: string } | null; counted: string[] }
/** The local calendar day, `2026-12-17`. */
export const localDay = (at = new Date()) => `${at.getFullYear()}-${String(at.getMonth() + 1).padStart(2, "0")}-${String(at.getDate()).padStart(2, "0")}`;

/** What the gateway offers for voice and media, for the settings pages. */
export interface MediaCatalogView {
  speech: string[];
  transcription: string[];
  image: string[];
  video: string[];
  /** Chat models that read pictures, for messages with pictures. */
  seeing: string[];
  /** A video model's published price for a 720p clip, in credits a second (models without a price are left out). */
  videoCreditsPerSecond?: Record<string, number>;
  /** Why the media listing could not be read, if it could not. */
  problem: string | null;
}

/** What the talk panel shows, already in the window's language: who, what it is doing, what was heard, the answer so far. */
export interface TalkPanelView {
  name: string;
  phase: string;
  heard?: string;
  answer?: string;
  /** The panel's accessible name: what clicking it does. */
  open: string;
  /** Listening or working (the dot is lit). */
  live: boolean;
}
const panelText = (value: unknown, limit: number) => typeof value === "string" ? value.slice(0, limit) : "";
/** A talk panel view from the renderer, bounded; null when it is not one. */
export function checkedTalkPanel(value: unknown): TalkPanelView | null {
  if (!value || typeof value !== "object") return null;
  const raw = value as Record<string, unknown>;
  return { name: panelText(raw.name, 80), phase: panelText(raw.phase, 120), heard: panelText(raw.heard, 500), answer: panelText(raw.answer, 2_000), open: panelText(raw.open, 120), live: raw.live === true };
}

/** The voice feature's renderer-facing API (`crewFeature<VoiceApi>("voice")`). */
export interface VoiceApi {
  catalog(): Promise<MediaCatalogView>;
  settings(): Promise<MediaSettings>;
  saveSettings(patch: Partial<MediaSettings>): Promise<MediaSettings>;
  saveBotVoice(botId: string, patch: Partial<BotVoice>): Promise<BotVoice>;
  /** Speaks one utterance in a bot's voice (or `voice`); `requestId` lets `cancel` stop it. */
  speak(request: { text: string; botId?: string; voice?: string; requestId?: string }): Promise<{ audio: Uint8Array; mimeType: string }>;
  cancel(requestId: string): Promise<void>;
  transcribe(audio: Uint8Array, mimeType: string): Promise<{ text: string }>;
  microphone(): Promise<"granted" | "denied" | "restricted" | "not-determined" | "unknown">;
  requestMicrophone(): Promise<boolean>;
  openMicrophoneSettings(): Promise<void>;
  /** Whether the talk key can be heard in other apps on this computer (the native key helper is there). */
  talkKeyAvailable(): Promise<boolean>;
  /** Shows the talk panel (null hides it); `lingerMs` hides it that long after this view. */
  talkPanel(view: TalkPanelView | null, lingerMs?: number): Promise<void>;
  /** A file of a chat's folder, for media cards and the viewer (images, audio, clips). */
  readMedia(conversationId: string, path: string): Promise<{ bytes: Uint8Array; mimeType: string }>;
  saveMedia(conversationId: string, path: string): Promise<boolean>;
  copyImage(conversationId: string, path: string): Promise<void>;
  voiceNote(id: string): Promise<{ note: VoiceNote; audio: Uint8Array; mimeType: string }>;
  /** Saves a pasted or chosen picture or clip into the chat's folder for the next message; returns its path there. */
  attachImage(conversationId: string, name: string, bytes: Uint8Array): Promise<string>;
  detachImage(conversationId: string, path: string): Promise<void>;
  /** Images waiting to go with the chat's next message. */
  attachedImages(conversationId: string): Promise<string[]>;
  generateAvatar(botId: string, direction: string): Promise<string>;
  avatarFromImage(bytes: Uint8Array): Promise<string>;
  /** A real short call through the gateway: speech then transcription of it, one small image, the clips surface. */
  testVoice(): Promise<VoiceTestResult>;
  testImages(): Promise<{ model: string }>;
  testVideo(): Promise<{ model: string }>;
  clipSpend(): Promise<ClipSpend>;
  /** The voice note the app made of a reply (a voice note with every reply), or null. */
  replyNote(conversationId: string, runId: string): Promise<VoiceNote | null>;
  /** Saves stills sampled from an attached clip beside it, for models that read pictures; returns their paths. */
  attachFrames(conversationId: string, video: string, frames: Uint8Array[]): Promise<string[]>;
  /** A widget a bot showed with show_widget. */
  widget(id: string): Promise<{ title: string; html: string; height: number; replacedBy?: string; path?: string }>;
  /** The pages (widgets) a bot showed, newest first; a widget another replaced (same app_id) is left out. */
  pages(botId: string): Promise<{ id: string; title: string; conversationId: string; at: number; path?: string }[]>;
  calls(conversationId: string): Promise<CallRecord[]>;
  recordCall(record: CallRecord): Promise<void>;
}

/** The one field a widget page posts to the window: its content height in CSS pixels, so the card fits it. */
export const WIDGET_HEIGHT_FIELD = "expCodeWidgetHeight";
/** A widget card is never shorter than one line nor taller than this; a taller page scrolls inside its frame. */
export const WIDGET_MIN_HEIGHT = 40;
export const WIDGET_MAX_HEIGHT = 480;

/**
 * The height a widget's frame asked for, or null to ignore the message. Accepts only a message from the
 * card's own frame (`source` is exactly that frame's window) whose data is a plain object with the one
 * numeric field and nothing else; the height is rounded up and clamped. Everything else is dropped.
 */
export function widgetHeight(message: { source: unknown; data: unknown }, frame: unknown): number | null {
  if (frame == null || message.source !== frame) return null;
  const data = message.data;
  if (typeof data !== "object" || data === null || Array.isArray(data) || Object.getPrototypeOf(data) !== Object.prototype) return null;
  const keys = Object.keys(data);
  if (keys.length !== 1 || keys[0] !== WIDGET_HEIGHT_FIELD) return null;
  const value = (data as Record<string, unknown>)[WIDGET_HEIGHT_FIELD];
  if (typeof value !== "number" || !Number.isFinite(value)) return null;
  return Math.min(WIDGET_MAX_HEIGHT, Math.max(WIDGET_MIN_HEIGHT, Math.ceil(value)));
}
