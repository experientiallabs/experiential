import { nativeImage } from "electron";
import { checkedBotVoice, checkedSettings, DEFAULT_MEDIA_SETTINGS, VOICE_FEATURE, type BotVoice, type MediaSettings } from "../../crew-media.js";
import type { CrewBot } from "../../shared.js";
import { workspaceFile } from "../storage.js";
import type { CrewFeatureContext } from "./types.js";
import { VoiceGateway } from "./voice-gateway.js";

/** The largest file a media card or the viewer reads (a long clip). */
export const MAX_MEDIA_BYTES = 150 * 1024 * 1024;
const MAX_AVATAR_SOURCE_BYTES = 10 * 1024 * 1024;
export const MAX_ATTACHED_TOTAL_BYTES = 40 * 1024 * 1024;
const AVATAR_PIXELS = 256;
export const MAX_CALLS = 200;
export const ID = /^[0-9a-f-]{36}$/;

export const MEDIA_TYPES: Record<string, string> = {
  ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".gif": "image/gif", ".webp": "image/webp",
  ".mp3": "audio/mpeg", ".wav": "audio/wav", ".ogg": "audio/ogg", ".m4a": "audio/mp4", ".flac": "audio/flac", ".aac": "audio/aac",
  ".mp4": "video/mp4", ".webm": "video/webm", ".mov": "video/quicktime", ".txt": "text/plain",
};

export const text = (value: unknown, what: string, max: number) => {
  if (typeof value !== "string" || !value.trim()) throw new Error(`${what} is missing.`);
  if (value.length > max) throw new Error(`${what} is longer than ${max} characters.`);
  return value.trim();
};
export const bytesOf = (value: unknown, what: string) => {
  if (value instanceof Uint8Array) return value;
  if (value instanceof ArrayBuffer) return new Uint8Array(value);
  throw new Error(`${what} is not a file.`);
};

/** Shared by every handler: the settings file, the gateway calls and in-flight speech. */
export class VoiceHost {
  readonly calls = new Map<string, AbortController>();
  /** Pictures attached to each chat's next message: path and size. */
  readonly attached = new Map<string, { path: string; bytes: number; kind: "image" | "video"; stillOf?: string }[]>();
  private gatewayClient: VoiceGateway | undefined;
  constructor(readonly fetchImpl: typeof globalThis.fetch = globalThis.fetch) {}
  gateway(ctx: CrewFeatureContext) { return this.gatewayClient ??= new VoiceGateway(() => signedInGateway(ctx), this.fetchImpl); }
  /** The last settings read, for the synchronous instructions hook. */
  latest: MediaSettings = DEFAULT_MEDIA_SETTINGS;
  async settings(ctx: CrewFeatureContext): Promise<MediaSettings> { return this.latest = checkedSettings(await ctx.readJson("settings.json", DEFAULT_MEDIA_SETTINGS)); }
  bot(ctx: CrewFeatureContext, id: unknown): CrewBot {
    const bot = ctx.roster().bots.find((entry) => entry.id === id);
    if (!bot) throw new Error("That bot no longer exists.");
    return bot;
  }
  botVoice(bot: CrewBot | undefined): BotVoice { return checkedBotVoice(bot?.extensions[VOICE_FEATURE]); }
  async file(ctx: CrewFeatureContext, conversationId: unknown, path: unknown): Promise<string> {
    if (typeof conversationId !== "string" || !ctx.chatFor(conversationId)) throw new Error("That chat no longer exists.");
    return workspaceFile(await ctx.workingDirectory(conversationId), path);
  }
}

/** Shrinks a picture to a square avatar data URL the roster accepts. */
export function avatarDataUrl(bytes: Uint8Array): string {
  if (bytes.byteLength > MAX_AVATAR_SOURCE_BYTES) throw new Error("Pick a picture smaller than 10 MB.");
  const source = nativeImage.createFromBuffer(Buffer.from(bytes));
  const size = source.getSize();
  if (source.isEmpty() || size.width < 64 || size.height < 64) throw new Error("Pick a PNG, JPEG, GIF or WebP picture at least 64 pixels wide.");
  const side = Math.min(size.width, size.height);
  const square = source.crop({ x: Math.floor((size.width - side) / 2), y: Math.floor((size.height - side) / 2), width: side, height: side });
  const small = square.resize({ width: AVATAR_PIXELS, height: AVATAR_PIXELS, quality: "best" });
  const png = small.toPNG();
  return png.byteLength < 280_000 ? `data:image/png;base64,${png.toString("base64")}` : `data:image/jpeg;base64,${small.toJPEG(88).toString("base64")}`;
}

/** The signed-in gateway for a voice or picture call; signed out, the call says so. */
export async function signedInGateway(ctx: CrewFeatureContext): Promise<NonNullable<Awaited<ReturnType<CrewFeatureContext["gateway"]>>>> {
  const gateway = await ctx.gateway();
  if (!gateway) throw new Error("Sign in to Exp Desktop first.");
  return gateway;
}
