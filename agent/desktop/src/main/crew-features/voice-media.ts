import { randomUUID } from "node:crypto";
import { mkdir, readdir, readFile, writeFile } from "node:fs/promises";
import { workspaceFile } from "../storage.js";
import { basename, extname, join } from "node:path";
import { fetchGatewayModels } from "../../../../src/gateway/models.js";
import { sniffMime } from "../../../../src/media/files.js";
import {
  CLIP_FRAMES, localDay, MAX_ATTACHED_IMAGE_BYTES, MAX_ATTACHED_IMAGES, MAX_ATTACHED_VIDEO_BYTES,
  type ClipSpend, type VoiceApi, WIDGET_HEIGHT_FIELD,
} from "../../crew-media.js";
import type { RunEvent } from "../../shared.js";
import type { CrewFeatureContext, CrewHandlers, CrewRunPlan, CrewTool } from "./types.js";
import { bytesOf, MAX_ATTACHED_TOTAL_BYTES, signedInGateway, text, type VoiceHost } from "./voice-host.js";

const WIDGET_ID = /^[0-9a-f-]{36}$/;
const MAX_WIDGET_BYTES = 200 * 1024;
const NO_SPEND: ClipSpend = { day: "", usd: 0, firstClip: null, counted: [] };

/** Today's clip spending; a new day starts at zero. */
export async function clipSpend(ctx: CrewFeatureContext): Promise<ClipSpend> {
  const saved = await ctx.readJson<ClipSpend>("clips.json", NO_SPEND);
  return saved.day === localDay() ? saved : { ...saved, day: localDay(), usd: 0 };
}

/**
 * Adds the clips one run made to today's spending: each clip's cost as the gateway reported it,
 * else as estimated from the catalog's published price. A tool call is counted once.
 */
export async function countClips(ctx: CrewFeatureContext, conversationId: string, runId: string): Promise<boolean> {
  const turn = (await ctx.history(conversationId)).find((entry) => entry.id === runId);
  if (!turn) return false;
  const videos = new Set(turn.events.flatMap((event) => event.type === "tool_start" && event.name === "generate_video" ? [event.id] : []));
  const ends = turn.events.filter((event): event is Extract<RunEvent, { type: "tool_end" }> => event.type === "tool_end" && videos.has(event.id) && !event.isError && (event.media ?? []).some((item) => item.kind === "video"));
  if (!ends.length) return false;
  const spend = await clipSpend(ctx);
  for (const end of ends) {
    const key = `${runId}:${end.id}`;
    if (spend.counted.includes(key)) continue;
    spend.counted = [...spend.counted, key].slice(-500);
    spend.usd += (end.media ?? []).reduce((sum, item) => sum + (item.costUsd ?? 0), 0);
    spend.firstClip ??= { conversationId, runId, toolId: end.id };
  }
  await ctx.writeJson("clips.json", spend);
  return true;
}

/** The voice feature's media additions to a run: quality, the person-only gate and the clip budget. */
export async function runMedia(host: VoiceHost, plan: CrewRunPlan, ctx: CrewFeatureContext) {
  const settings = await host.settings(ctx);
  const spend = await clipSpend(ctx);
  return {
    ...(settings.imageQuality !== "auto" ? { imageQuality: settings.imageQuality } : {}),
    ...(plan.origin && plan.origin !== "person" ? { automated: true } : {}),
    videoBudgetUsd: Math.max(0, settings.videoDailyCredits / 100 - spend.usd),
    // Settings > Images and video's per-reply limits, enforced by the tools (not only asked of the model).
    imagesPerReply: settings.imagesPerReply, clipsPerReply: settings.clipsPerReply,
    ...(settings.backupImageModel ? { imageBackup: settings.backupImageModel } : {}),
    // speak is a voice note by another name: offered only while the bot may send voice notes.
    speak: host.botVoice(plan.speaker).voiceNotes,
  };
}

/**
 * A message with pictures goes to a model that can see them when the bot's own cannot: the one
 * chosen in Settings > Images and video, else the first listed model that reads pictures.
 */
export async function pictureModel(host: VoiceHost, plan: CrewRunPlan, ctx: CrewFeatureContext): Promise<string | undefined> {
  if (!(host.attached.get(plan.conversationId) ?? []).length) return undefined;
  const models = await fetchGatewayModels(await signedInGateway(ctx), { fetch: host.fetchImpl }).catch(() => []);
  if (models.find((model) => model.id === plan.speaker.model)?.vision === true) return undefined;
  const settings = await host.settings(ctx);
  const seeing = models.filter((model) => model.vision === true).map((model) => model.id);
  const chosen = settings.pictureModel && seeing.includes(settings.pictureModel) ? settings.pictureModel : seeing[0];
  if (chosen) ctx.emit("picture-model", { conversationId: plan.conversationId, model: chosen });
  return chosen;
}

/**
 * The window's theme for a widget page: light or dark with the app (system colors), a transparent page
 * on the card's own surface, the app's type. Inserted first in <head> so the widget's own styles win.
 * Its script posts the page's content height to the window (one numeric field, nothing else) whenever
 * it changes, so the card fits the widget; the window checks the sender and clamps (`widgetHeight`).
 * The height is measured from the content, not the body: a page without a doctype renders in quirks
 * mode, where the body is as tall as the frame and would only ever report the frame's height back.
 */
const WIDGET_SIZE = `<script>(()=>{const measure=()=>{const b=document.body;const range=document.createRange();range.selectNodeContents(b);`
  + `let h=range.getBoundingClientRect().bottom;for(const c of b.children){h=Math.max(h,c.getBoundingClientRect().bottom+(parseFloat(getComputedStyle(c).marginBottom)||0))}`
  + `return h+scrollY+(parseFloat(getComputedStyle(b).paddingBottom)||0)};let last=-1;const post=()=>{if(!document.body)return;const h=Math.ceil(measure());`
  + `if(h!==last){last=h;parent.postMessage({${WIDGET_HEIGHT_FIELD}:h},"*")}};addEventListener("DOMContentLoaded",()=>{post();new ResizeObserver(post).observe(document.body);`
  + `new MutationObserver(post).observe(document.body,{subtree:true,childList:true,characterData:true,attributes:true})});addEventListener("load",post)})()</script>`;
const WIDGET_THEME = '<meta name="color-scheme" content="light dark"><style>:root{color-scheme:light dark}html,body{margin:0;background:transparent;color:CanvasText;font:14px/1.5 system-ui,-apple-system,sans-serif}body{padding:12px 16px}</style>' + WIDGET_SIZE;
export function themedWidget(html: string): string {
  const head = /<head[^>]*>/i.exec(html);
  if (head) return html.slice(0, head.index + head[0].length) + WIDGET_THEME + html.slice(head.index + head[0].length);
  const doctype = /^\s*<!doctype[^>]*>/i.exec(html);
  return doctype ? doctype[0] + WIDGET_THEME + html.slice(doctype[0].length) : WIDGET_THEME + html;
}

/** What is kept of a widget: its card, where it was shown, and for a page in the folder the file it reloads from. */
export interface WidgetMeta {
  title: string;
  height: number;
  conversationId?: string;
  botId?: string;
  at?: number;
  /** A page of the chat's folder (`path`): the card reads it again when the folder changes. */
  path?: string;
  /** The widget's app id: a later widget with the same id replaces it. */
  appId?: string;
  /** The widget that replaced this one (same `app_id`). */
  replacedBy?: string;
}

/** A page path of the chat's folder: a folder means its index.html. */
const widgetPage = (path: string) => /\.html?$/i.test(path) ? path : `${path.replace(/\/+$/, "")}/index.html`;

/** The interactive widget tool: a small sandboxed page shown in the chat. */
export function widgetTool(ctx: CrewFeatureContext, plan?: Pick<CrewRunPlan, "conversationId" | "speaker">): CrewTool {
  return {
    name: "show_widget",
    description: "Show the user a small interactive widget in the chat: a self-contained HTML page (inline CSS and JavaScript, no network, no external files) such as a chart, calculator, timer or form preview. Give the page as html, or as path: an .html file (or a folder with index.html) in your folder, which the card shows again whenever you change the file. It runs in a sandbox with no access to the app, files or the network. Give app_id to update a widget you showed earlier: the new one replaces it. The page follows the app's light and dark theme: leave the page background transparent and use the system colors Canvas, CanvasText, ButtonFace and ButtonText (or light-dark()) rather than fixed light colors.",
    parameters: { type: "object", additionalProperties: false, required: ["title"], properties: {
      title: { type: "string", description: "A short name for the widget." },
      html: { type: "string", description: "The complete HTML document, at most 200 KB." },
      path: { type: "string", description: "Instead of html: an .html file or a folder with index.html in your folder, shown live." },
      app_id: { type: "string", description: "A short id of your choosing; showing a widget with the same id again replaces the earlier one." },
      height: { type: "number", description: "Height in pixels, 120 to 720 (default 320)." },
    } },
    approval: "never",
    run: async (args) => {
      const title = text(args.title, "The title", 80);
      const path = typeof args.path === "string" && args.path.trim() ? widgetPage(args.path.trim().replace(/^\.\//, "")) : undefined;
      let html = typeof args.html === "string" ? args.html : "";
      if (path) {
        if (!plan) throw new Error("show_widget path needs a chat.");
        const file = await workspaceFile(await ctx.workingDirectory(plan.conversationId), path);
        html = await readFile(file, "utf8");
      }
      if (!html.trim()) throw new Error("show_widget needs html (the widget's page) or path (an .html file in your folder).");
      if (Buffer.byteLength(html) > MAX_WIDGET_BYTES) throw new Error("Widgets are limited to 200 KB. Make it smaller.");
      const appId = typeof args.app_id === "string" && args.app_id.trim() ? args.app_id.trim().slice(0, 80) : undefined;
      const height = typeof args.height === "number" && Number.isFinite(args.height) ? Math.min(720, Math.max(120, Math.round(args.height))) : 320;
      const id = randomUUID();
      await mkdir(join(ctx.dataDir, "frames"), { recursive: true, mode: 0o700 });
      await writeFile(join(ctx.dataDir, "frames", `${id}.html`), themedWidget(html), { mode: 0o600 });
      const meta: WidgetMeta = { title, height, at: Date.now(), ...(plan ? { conversationId: plan.conversationId, botId: plan.speaker.id } : {}), ...(path ? { path } : {}), ...(appId ? { appId } : {}) };
      if (appId && plan) for (const earlier of await widgets(ctx)) {
        if (earlier.meta.appId === appId && earlier.meta.conversationId === plan.conversationId && !earlier.meta.replacedBy) await ctx.writeJson(`widget-${earlier.id}.json`, { ...earlier.meta, replacedBy: id });
      }
      await ctx.writeJson(`widget-${id}.json`, meta);
      return appId ? `Widget ${id} shown in the chat; it replaces the earlier ${appId}.` : `Widget ${id} shown in the chat.`;
    },
  };
}

/** Every kept widget with its id. */
export async function widgets(ctx: CrewFeatureContext): Promise<{ id: string; meta: WidgetMeta }[]> {
  const names = (await readdir(ctx.dataDir).catch(() => [] as string[])).filter((name) => /^widget-[0-9a-f-]{36}\.json$/.test(name));
  const found: { id: string; meta: WidgetMeta }[] = [];
  for (const name of names) {
    const meta = await ctx.readJson<WidgetMeta | null>(name, null);
    if (meta) found.push({ id: name.slice(7, -5), meta });
  }
  return found;
}

type Handlers = Pick<CrewHandlers<VoiceApi>, "attachImage" | "attachFrames" | "testVoice" | "testImages" | "testVideo" | "clipSpend" | "widget" | "pages">;

/** Handlers for attachments, the settings' tests, clip spending and widgets. */
export function mediaHandlers(host: VoiceHost): Handlers {
  return {
    attachImage: async (ctx, conversationId, name, data) => {
      if (typeof conversationId !== "string" || !ctx.chatFor(conversationId)) throw new Error("That chat no longer exists.");
      const bytes = bytesOf(data, "The file");
      const kind = sniffMime(bytes);
      const video = kind?.mime.startsWith("video/") === true;
      if (!kind || (!kind.mime.startsWith("image/") && !video)) throw new Error("Could not read that file. Attach a PNG, JPEG, GIF or WebP picture, or an MP4 or WebM clip.");
      if (bytes.byteLength > (video ? MAX_ATTACHED_VIDEO_BYTES : MAX_ATTACHED_IMAGE_BYTES)) throw new Error(video ? "Clips are limited to 100 MB each." : "Images are limited to 10 MB each.");
      const pending = host.attached.get(conversationId) ?? [];
      if (!video && pending.filter((entry) => entry.kind === "image").length >= MAX_ATTACHED_IMAGES) throw new Error(`Attach at most ${MAX_ATTACHED_IMAGES} images to one message.`);
      if (!video && pending.filter((entry) => entry.kind === "image").reduce((sum, entry) => sum + entry.bytes, 0) + bytes.byteLength > MAX_ATTACHED_TOTAL_BYTES) throw new Error("Attach at most 40 MB of images to one message.");
      const stem = (typeof name === "string" ? basename(name, extname(name)) : "").toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "").slice(0, 40) || (video ? "clip" : "image");
      const folder = join(await ctx.workingDirectory(conversationId), "attachments");
      await mkdir(folder, { recursive: true, mode: 0o700 });
      const file = `${stem}-${randomUUID().slice(0, 6)}.${kind.ext}`;
      await writeFile(join(folder, file), bytes, { mode: 0o600, flag: "wx" });
      const path = `attachments/${file}`;
      host.attached.set(conversationId, [...pending, { path, bytes: bytes.byteLength, kind: video ? "video" : "image" }]);
      return path;
    },
    attachFrames: async (ctx, conversationId, video, frames) => {
      if (typeof conversationId !== "string" || typeof video !== "string" || !Array.isArray(frames)) throw new Error("Invalid frames.");
      const pending = host.attached.get(conversationId) ?? [];
      if (!pending.some((entry) => entry.path === video && entry.kind === "video")) throw new Error("That clip is no longer attached.");
      const folder = join(await ctx.workingDirectory(conversationId), "attachments");
      const paths: string[] = [];
      for (const [index, frame] of frames.slice(0, CLIP_FRAMES).entries()) {
        const bytes = bytesOf(frame, "The still");
        if (sniffMime(bytes)?.mime !== "image/png" || bytes.byteLength > MAX_ATTACHED_IMAGE_BYTES) throw new Error("A still from the clip could not be read.");
        const file = `${basename(video, extname(video))}-still-${index + 1}.png`;
        await writeFile(join(folder, file), bytes, { mode: 0o600 });
        paths.push(`attachments/${file}`);
      }
      host.attached.set(conversationId, [...(host.attached.get(conversationId) ?? []), ...paths.map((path) => ({ path, bytes: 0, kind: "image" as const, stillOf: video }))]);
      return paths;
    },
    testVoice: async (ctx) => {
      const settings = await host.settings(ctx);
      const voice = settings.defaultVoice ?? "thalia";
      const gateway = host.gateway(ctx);
      const said = "Testing one two three.";
      const { audio, mimeType } = await gateway.speak(settings, said, voice);
      const heard = await gateway.transcribe(settings, audio, mimeType === "audio/mpeg" ? "audio/mpeg" : mimeType);
      const speech = await gateway.model("speech", settings.speechModel), listening = await gateway.model("transcription", settings.transcriptionModel);
      return { speech, listening, said, heard };
    },
    testImages: async (ctx) => {
      const settings = await host.settings(ctx);
      const gateway = host.gateway(ctx);
      const model = await gateway.model("image", settings.imageModel);
      const picture = await gateway.image(model, "A small blue circle on a white background.", "low");
      if (picture.byteLength === 0) throw new Error(`${model} answered the test with an empty picture.`);
      return { model };
    },
    testVideo: async (ctx) => {
      const settings = await host.settings(ctx);
      const gateway = host.gateway(ctx);
      const model = await gateway.model("video", settings.videoModel);
      await gateway.videosAnswer();
      return { model };
    },
    clipSpend: (ctx) => clipSpend(ctx),
    widget: async (ctx, id) => {
      if (typeof id !== "string" || !WIDGET_ID.test(id)) throw new Error("That widget no longer exists.");
      const meta = await ctx.readJson<WidgetMeta | null>(`widget-${id}.json`, null);
      if (!meta) throw new Error("That widget no longer exists.");
      // A page of the folder is read again, so the card shows the file as it is now (live).
      const live = meta.path && meta.conversationId && ctx.chatFor(meta.conversationId)
        ? await workspaceFile(await ctx.workingDirectory(meta.conversationId), meta.path).then((file) => readFile(file, "utf8")).then((page) => Buffer.byteLength(page) <= MAX_WIDGET_BYTES ? themedWidget(page) : null, () => null)
        : null;
      if (live) await writeFile(join(ctx.dataDir, "frames", `${id}.html`), live, { mode: 0o600 });
      return { title: meta.title, height: meta.height, html: live ?? await readFile(join(ctx.dataDir, "frames", `${id}.html`), "utf8"),
        ...(meta.replacedBy ? { replacedBy: meta.replacedBy } : {}), ...(meta.path ? { path: meta.path } : {}) };
    },
    pages: async (ctx, botId) => {
      if (typeof botId !== "string") throw new Error("Choose a bot.");
      return (await widgets(ctx)).filter(({ meta }) => meta.botId === botId && !meta.replacedBy && meta.conversationId)
        .sort((a, b) => (b.meta.at ?? 0) - (a.meta.at ?? 0))
        .map(({ id, meta }) => ({ id, title: meta.title, conversationId: meta.conversationId!, at: meta.at ?? 0, ...(meta.path ? { path: meta.path } : {}) }));
    },
  };
}
