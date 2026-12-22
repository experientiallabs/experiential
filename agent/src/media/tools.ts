/**
 * `generate_image`, `edit_image`, `speak` and `transcribe`: the agent calls the platform's other
 * models through the gateway with the session's own key, saves what they produce under
 * `generated/` in the working directory, and returns a result naming the file plus a structured
 * `details.media` list (protocol ToolMedia) a host renders inline at the tool call.
 */

import { basename } from "node:path";
import { defineTool } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import { literalUnion } from "../platform/format.js";
import type { RunMediaDefaults, ToolMedia } from "../runner/protocol.js";
import type { MediaCatalog } from "./catalog.js";
import {
  FileTooLargeError,
  fileStem,
  type MediaFileOperations,
  resolveSaveAs,
  type SaveAsTarget,
  saveOutput,
  saveWorkingOrOutput,
  slugFromPrompt,
  sniffMime,
  workspacePath
} from "./files.js";
import { MEDIA_CALL_TIMEOUT_MS, MediaCallError, type MediaGateway, readBounded } from "./gateway.js";
import { audioSeconds } from "./audio-length.js";
import { encodeGif } from "./gif.js";
import { decodePng, isPng, PngError, pngHasAlpha, type RgbaImage } from "./png.js";
import { GIF_FRAME_MS, GIF_FRAMES, pictureSize, type SheetLayout, sheetLayout, sheetPrompt, sliceSheet } from "./sprite.js";

/** Image sizes the gateway's images contract accepts (engine `ImageSize`). */
export const IMAGE_SIZES = ["auto", "1024x1024", "1536x1024", "1024x1536", "1792x1024", "1024x1792", "512x512", "256x256"] as const;
/** Voices the OpenAI speech wire names; the gateway maps or passes them to other speech families. */
export const SPEECH_VOICES = ["alloy", "ash", "ballad", "coral", "echo", "fable", "nova", "onyx", "sage", "shimmer", "verse"] as const;
export const MAX_IMAGES = 4;
export const MAX_SPEECH_CHARS = 4_096;
/** The largest input image or audio the tools upload (the gateway's own limit is 25 MB). */
export const MAX_UPLOAD_BYTES = 25 * 1024 * 1024;
/** The most transcript characters carried on the event (the file keeps all of it). */
export const TRANSCRIPT_EVENT_CHARS = 4_000;
/** The most transcript characters returned to the model. */
export const TRANSCRIPT_RESULT_CHARS = 20_000;

/** What every media tool needs. */
export interface MediaToolDeps {
  catalog: MediaCatalog;
  gateway: MediaGateway;
  files: MediaFileOperations;
  /** The working directory outputs are saved under; defaults to the session's. */
  cwd?: string;
  fetch?: typeof globalThis.fetch;
  /** The host's default models and voice, used when the agent names none and the listing offers them. */
  defaults?: RunMediaDefaults;
  /** What this reply made so far, for the host's per-reply limits (one set of tools serves one reply). */
  made?: { images: number; clips: number };
}

/** Refuses a request that would take this reply past its limit of pictures or clips; `count` is what it would add. */
export function checkReplyLimit(deps: MediaToolDeps, kind: "images" | "clips", count: number): void {
  const limit = kind === "images" ? deps.defaults?.imagesPerReply : deps.defaults?.clipsPerReply;
  const made = deps.made?.[kind] ?? 0;
  if (limit === undefined || made + count <= limit) return;
  const noun = kind === "images" ? (limit === 1 ? "picture" : "pictures") : (limit === 1 ? "clip" : "clips");
  throw new MediaCallError(`This reply may make at most ${limit} ${noun} (Settings > Images and video), and ${made} ${made === 1 ? "is" : "are"} made already. Answer with what you have, or ask the user to raise the limit.`, 0);
}
/** Counts what a reply made toward its limits. */
export function countMade(deps: MediaToolDeps, kind: "images" | "clips", count: number): void {
  if (deps.made) deps.made[kind] += count;
}

/** The details every media tool returns: the model used and the files it produced. */
export interface MediaToolDetails {
  model: string | null;
  media: ToolMedia[];
}

export function mediaFailure(error: unknown, model: string | null = null) {
  const message = error instanceof Error ? error.message : String(error);
  return { content: [{ type: "text" as const, text: message }], details: { model, media: [] } as MediaToolDetails, isError: true };
}

/** The other models a result mentions, so the agent can switch without another lookup. */
export function othersLine(others: string[]): string {
  if (others.length === 0) return "";
  const more = others.length > 8 ? ` and ${others.length - 8} more` : "";
  return `\nOther models for this: ${others.slice(0, 8).join(", ")}${more}.`;
}

/** The working directory a call saves into. */
export const cwdOf = (deps: MediaToolDeps, ctx: { cwd?: string } | undefined) => deps.cwd ?? ctx?.cwd ?? process.cwd();

/** One Images API answer's pictures, as bytes (`b64_json`, or the provider's https URL). */
export async function imagesFromAnswer(answer: unknown, fetchImpl: typeof globalThis.fetch, signal?: AbortSignal): Promise<Uint8Array[]> {
  const data = (answer as { data?: unknown } | null)?.data;
  if (!Array.isArray(data)) throw new MediaCallError("The model returned a malformed image answer.", 200);
  const out: Uint8Array[] = [];
  for (const item of data) {
    const entry = item as { b64_json?: unknown; url?: unknown } | null;
    if (typeof entry?.b64_json === "string" && entry.b64_json !== "") {
      out.push(new Uint8Array(Buffer.from(entry.b64_json, "base64")));
    } else if (typeof entry?.url === "string" && entry.url.startsWith("https://")) {
      // The provider's own host: bounded like a gateway call, the deadline held through the body.
      const deadline = AbortSignal.timeout(MEDIA_CALL_TIMEOUT_MS);
      const response = await fetchImpl(entry.url, { signal: signal === undefined ? deadline : AbortSignal.any([signal, deadline]) }).catch((error: unknown) => {
        throw new MediaCallError(deadline.aborted ? "The generated image could not be downloaded in time." : `The generated image could not be downloaded: ${(error as Error).message}`, 0);
      });
      if (!response.ok) throw new MediaCallError(`The generated image could not be downloaded (${response.status}).`, response.status);
      out.push(await readBounded(response));
    }
  }
  if (out.length === 0) throw new MediaCallError("The model returned no image.", 200);
  return out;
}

/** The refusal every picture tool gives in a run no person started (a trigger or schedule). */
export const AUTOMATED_IMAGE_REFUSAL = "Images are made only in chats a person started.";
/** Image detail levels; `auto` sends none and leaves the model's default. */
export const IMAGE_QUALITIES = ["auto", "low", "medium", "high"] as const;
/** Aspect ratios and the sizes they map to (`size` wins when both are given). */
export const IMAGE_ASPECTS = { "1:1": "1024x1024", "16:9": "1536x1024", "9:16": "1024x1536" } as const;
export const MAX_REFERENCES = 4;
/** The largest reference picture generate_image uploads. */
export const MAX_REFERENCE_BYTES = 10 * 1024 * 1024;
const PICTURE_MIMES = ["image/png", "image/jpeg", "image/webp"];
const PICTURE_EXTS = ["png", "jpg", "jpeg", "webp"] as const;

/**
 * Whether a model takes the OpenAI image controls (`quality`, `output_format`): the GPT image
 * families do; xAI, MAI, FLUX and Stability lanes refuse them by name (gateway media contract).
 */
export const takesOpenAiImageControls = (model: string) => /(^|\/)(chatgpt|gpt)-image-/.test(model);

/** The `output_format` a GPT image model is asked for so its bytes match a file extension. */
const OUTPUT_FORMAT: Record<string, string> = { png: "png", jpg: "jpeg", jpeg: "jpeg", webp: "webp", gif: "png" };

/** A produced picture: its bytes and type, before it is saved. */
interface Picture {
  bytes: Uint8Array;
  mime: string;
  ext: string;
  size?: string;
  frames?: number;
}

/** Each answer picture as a typed image, or a refusal when the model returned something else. */
function picturesOf(pictures: Uint8Array[], size: string | undefined): Picture[] {
  return pictures.map((bytes) => {
    const sniffed = sniffMime(bytes);
    if (sniffed === null || !sniffed.mime.startsWith("image/")) throw new MediaCallError("The model returned something that is not an image.", 200);
    return { bytes, mime: sniffed.mime, ext: sniffed.ext, ...(size !== undefined && size !== "auto" ? { size } : {}) };
  });
}

/** Save pictures under generated/, or the one picture where `save_as` names. */
async function savePictures(
  deps: MediaToolDeps,
  cwd: string,
  stem: string,
  pictures: Picture[],
  model: string,
  target: SaveAsTarget | undefined
): Promise<{ media: ToolMedia[]; note: string }> {
  const media: ToolMedia[] = [];
  let note = "";
  for (const picture of pictures) {
    const item = { kind: "image" as const, mimeType: picture.mime, bytes: picture.bytes.byteLength, model, ...(picture.size !== undefined ? { size: picture.size } : {}), ...(picture.frames !== undefined ? { frames: picture.frames } : {}) };
    if (target !== undefined) {
      const saved = await saveWorkingOrOutput(deps.files, cwd, target, picture.ext, stem, picture.bytes);
      note += saved.note;
      media.push({ ...item, path: saved.path, ...(saved.working ? { working: true } : {}) });
    } else {
      media.push({ ...item, path: await saveOutput(deps.files, cwd, stem, picture.ext, picture.bytes) });
    }
  }
  return { media, note };
}

function savedText(media: ToolMedia[], what: string, model: string, others: string[], note = ""): string {
  const files = media.map((item) => item.path).join(", ");
  if (media.length === 1 && media[0]!.working === true) {
    return `Saved ${what} as a working file at ${files} (model ${model}). It is shown small in the chat as a step, not as the answer.${note}${othersLine(others)}`;
  }
  return `Saved ${what} to ${files} (model ${model}). The user sees ${media.length === 1 ? "it" : "them"} in the chat already; refer to the file by name rather than describing it again.${note}${othersLine(others)}`;
}

async function readInput(deps: MediaToolDeps, cwd: string, path: string, what: string, maxBytes = MAX_UPLOAD_BYTES): Promise<{ bytes: Uint8Array; relative: string }> {
  const resolved = workspacePath(cwd, path);
  if (resolved === undefined) throw new MediaCallError(`${path} is outside the working directory. Copy the ${what} into it first.`, 0);
  let bytes: Uint8Array;
  try {
    bytes = await deps.files.readFile(resolved.absolute, maxBytes);
  } catch (error) {
    if (error instanceof FileTooLargeError) throw new MediaCallError(`${resolved.relative} is larger than ${maxBytes / 1024 / 1024} MB.`, 0);
    throw new MediaCallError(`Could not read ${resolved.relative}: ${(error as Error).message}`, 0);
  }
  if (bytes.byteLength === 0) throw new MediaCallError(`${resolved.relative} is empty.`, 0);
  return { bytes, relative: resolved.relative };
}

/** A workspace picture the tools may upload (PNG, JPEG or WebP), with its sniffed type. */
async function readPicture(deps: MediaToolDeps, cwd: string, path: string, maxBytes = MAX_UPLOAD_BYTES) {
  const input = await readInput(deps, cwd, path, "picture", maxBytes);
  const sniffed = sniffMime(input.bytes);
  if (sniffed === null || !PICTURE_MIMES.includes(sniffed.mime)) throw new MediaCallError(`${input.relative} is not a PNG, JPEG or WebP picture.`, 0);
  return { ...input, mime: sniffed.mime, ext: sniffed.ext };
}

const pictureBlob = (picture: { bytes: Uint8Array; mime: string }) => new Blob([Buffer.from(picture.bytes)], { type: picture.mime });

/** A save_as check that reports as a tool refusal. */
export async function saveAsTarget(deps: MediaToolDeps, cwd: string, saveAs: string | undefined, allowed: readonly string[]): Promise<SaveAsTarget | undefined> {
  if (saveAs === undefined || saveAs.trim() === "") return undefined;
  try {
    return await resolveSaveAs(deps.files, cwd, saveAs, allowed);
  } catch (error) {
    throw new MediaCallError((error as Error).message, 0);
  }
}

/** A whole number in a range, or a refusal naming the range. */
function bounded(value: number | undefined, range: { min: number; max: number; default: number }, name: string): number {
  if (value === undefined) return range.default;
  if (!Number.isFinite(value) || Math.round(value) < range.min || Math.round(value) > range.max) {
    throw new MediaCallError(`${name} must be from ${range.min} to ${range.max}.`, 0);
  }
  return Math.round(value);
}

/** The animated GIF a sprite sheet answer becomes. */
function gifFromSheet(sheetBytes: Uint8Array, layout: SheetLayout, frameDurationMs: number): Picture {
  const sniffed = sniffMime(sheetBytes);
  if (sniffed?.mime !== "image/png") {
    throw new MediaCallError(`The model returned a ${sniffed?.ext.toUpperCase() ?? "non-image"} sheet; an animated GIF needs a PNG one. Try a GPT image model.`, 200);
  }
  let frames: RgbaImage[];
  try {
    frames = sliceSheet(decodePng(sheetBytes), layout);
  } catch (error) {
    throw new MediaCallError(`The sprite sheet could not be read: ${(error as Error).message}`, 200);
  }
  const bytes = encodeGif(frames, { frameDurationMs });
  return { bytes, mime: "image/gif", ext: "gif", size: `${frames[0]!.width}x${frames[0]!.height}`, frames: frames.length };
}

const modelParam = (kind: string) =>
  Type.Optional(Type.String({ description: `A catalog model id for ${kind}. Leave it out to use the best available one; the result names the alternatives.` }));

export function createGenerateImageTool(deps: MediaToolDeps) {
  return defineTool({
    name: "generate_image",
    label: "Generate image",
    description:
      "Create a picture from a text description with one of the platform's image models (drawings, illustrations, photos, logos, icons, diagrams in a visual style), optionally guided by up to 4 reference pictures from the working directory, or a short looping animated GIF. Saves it under generated/ (or where save_as names) and shows it to the user in the chat. Use it whenever the user asks you to draw, paint, illustrate, design or picture something.",
    promptSnippet: "Generate images or animated GIFs from a text prompt and optional reference pictures (saved under generated/, shown in the chat)",
    promptGuidelines: [
      "When the user asks to draw, illustrate, design or show a picture of something, call generate_image instead of describing the image or writing code that draws it. Write a vivid, specific prompt (subject, style, composition, lighting).",
      "Pass references when the picture must match given pictures (a product, a face, a style). Use format gif for a small looping animation (a sticker, an icon that moves). Use save_as only for an intermediate file you will use in a later step, not for the picture the user asked for."
    ],
    parameters: Type.Object({
      prompt: Type.String({ description: "What the picture shows: subject, style, composition, colors, mood. Be specific." }),
      model: modelParam("image generation"),
      size: Type.Optional(literalUnion(IMAGE_SIZES, { description: "Width x height in pixels (default 1024x1024): 1536x1024 landscape, 1024x1536 portrait. Wins over aspect." })),
      aspect: Type.Optional(literalUnion(Object.keys(IMAGE_ASPECTS) as ["1:1", "16:9", "9:16"], { description: "Aspect ratio: 1:1 square, 16:9 landscape, 9:16 portrait" })),
      quality: Type.Optional(literalUnion(IMAGE_QUALITIES, { description: "Detail level for models that take one (low is fastest and cheapest); default: the host's setting, else auto" })),
      n: Type.Optional(Type.Number({ description: `How many variations, 1 to ${MAX_IMAGES} (default 1)` })),
      references: Type.Optional(
        Type.Array(Type.String(), { description: `1 to ${MAX_REFERENCES} reference pictures (PNG, JPEG or WebP, at most 10 MB each), relative to the working directory` })
      ),
      format: Type.Optional(literalUnion(["image", "gif"] as const, { description: "image (default) or gif: a short looping animation" })),
      frames: Type.Optional(Type.Number({ description: `GIF frames, ${GIF_FRAMES.min} to ${GIF_FRAMES.max} (default ${GIF_FRAMES.default})` })),
      frameDurationMs: Type.Optional(Type.Number({ description: `How long each GIF frame shows, ${GIF_FRAME_MS.min} to ${GIF_FRAME_MS.max} ms (default ${GIF_FRAME_MS.default})` })),
      save_as: Type.Optional(Type.String({ description: "Save as a working file at this new path in the working directory (.png, .jpg, .webp, or .gif for a GIF) instead of generated/" }))
    }),
    async execute(_id, params, signal, _onUpdate, ctx) {
      let model: string | null = null;
      try {
        if (deps.defaults?.automated === true) throw new MediaCallError(AUTOMATED_IMAGE_REFUSAL, 0);
        const cwd = cwdOf(deps, ctx);
        const gif = params.format === "gif";
        const frames = gif ? bounded(params.frames, GIF_FRAMES, "frames") : undefined;
        const frameDurationMs = gif ? bounded(params.frameDurationMs, GIF_FRAME_MS, "frameDurationMs") : undefined;
        const n = Math.min(MAX_IMAGES, Math.max(1, Math.round(params.n ?? 1)));
        if (gif && n > 1) throw new MediaCallError("An animated GIF is made one at a time; leave n out.", 0);
        if (params.save_as !== undefined && n > 1) throw new MediaCallError("save_as names one file; ask for n 1, or leave save_as out.", 0);
        checkReplyLimit(deps, "images", n);
        const target = await saveAsTarget(deps, cwd, params.save_as, gif ? ["gif"] : PICTURE_EXTS);
        const references = params.references ?? [];
        if (params.references !== undefined && (references.length < 1 || references.length > MAX_REFERENCES)) {
          throw new MediaCallError(`references takes 1 to ${MAX_REFERENCES} pictures.`, 0);
        }
        // Every reference is checked before anything is spent; none is dropped.
        const pictures = [];
        for (const path of references) pictures.push(await readPicture(deps, cwd, path, MAX_REFERENCE_BYTES));
        const asked = params.size ?? (params.aspect === undefined ? undefined : IMAGE_ASPECTS[params.aspect]);
        const layout = frames === undefined ? undefined : sheetLayout(frames, asked);
        const size = layout?.size ?? asked ?? "1024x1024";
        const chosen = await deps.catalog.choose(pictures.length > 0 ? "image_edit" : "image", params.model, signal, deps.defaults?.image);
        model = chosen.model;
        const controls = takesOpenAiImageControls(model);
        const quality = params.quality ?? deps.defaults?.imageQuality ?? "auto";
        const outputFormat = controls ? OUTPUT_FORMAT[gif ? "gif" : (target?.ext ?? "")] : undefined;
        const prompt = layout === undefined ? params.prompt : sheetPrompt(params.prompt, layout);
        const fields: Record<string, string | number> = { model, prompt, n };
        if (size !== "auto") fields.size = size;
        if (controls && quality !== "auto") fields.quality = quality;
        if (outputFormat !== undefined) fields.output_format = outputFormat;
        let answer: unknown;
        let fallback = "";
        if (pictures.length > 0) {
          const form = new FormData();
          for (const [name, value] of Object.entries(fields)) form.set(name, String(value));
          pictures.forEach((picture, index) => form.append("image[]", pictureBlob(picture), `reference-${index + 1}.${picture.ext}`));
          answer = await deps.gateway.postForm("/images/edits", form, signal);
        } else {
          try { answer = await deps.gateway.postJson("/images/generations", fields, signal); }
          catch (error) {
            // The host's backup image model makes the picture when the chosen default fails (not when the agent named a model).
            const backup = deps.defaults?.imageBackup;
            if (params.model !== undefined || !backup || backup === model || signal?.aborted || !(error instanceof MediaCallError) || (error.status !== 0 && error.status < 500 && error.status !== 429)) throw error;
            fallback = ` ${model} could not make it, so the backup image model ${backup} did.`;
            model = backup;
            fields.model = backup;
            if (!takesOpenAiImageControls(backup)) { delete fields.quality; delete fields.output_format; }
            answer = await deps.gateway.postJson("/images/generations", fields, signal);
          }
        }
        const produced = await imagesFromAnswer(answer, deps.fetch ?? globalThis.fetch, signal);
        const made = layout === undefined ? picturesOf(produced, size) : [gifFromSheet(produced[0]!, layout, frameDurationMs!)];
        const { media, note } = await savePictures(deps, cwd, slugFromPrompt(params.prompt, gif ? "animation" : "image"), made, model, target);
        const what = gif ? `the ${made[0]!.frames}-frame GIF` : media.length === 1 ? "the image" : `${media.length} images`;
        const skipped = params.quality !== undefined && params.quality !== "auto" && !controls ? ` (${model} takes no quality setting, so it was left out.)` : "";
        countMade(deps, "images", media.length);
        return { content: [{ type: "text", text: savedText(media, what, model, chosen.others, note + skipped + fallback) }], details: { model, media } as MediaToolDetails };
      } catch (error) {
        return mediaFailure(error, model);
      }
    }
  });
}

export function createEditImageTool(deps: MediaToolDeps) {
  return defineTool({
    name: "edit_image",
    label: "Edit image",
    description:
      "Change an existing picture in the working directory with one of the platform's image models: restyle it, add or remove things, change colors or background, optionally only where a markup mask allows. Saves the result under generated/ (the original is kept) or where save_as names, and shows it in the chat.",
    promptSnippet: "Edit an image file in the working directory from a text instruction",
    promptGuidelines: [
      "When the user asks to change, restyle or fix a picture they gave you or one you made, call edit_image with that file's path. Pass markup (a transparent PNG of the same size; its clear areas are where the edit goes) to keep the rest untouched."
    ],
    parameters: Type.Object({
      path: Type.String({ description: "The picture to edit (PNG, JPEG or WebP), relative to the working directory" }),
      prompt: Type.String({ description: "What to change, and what the result should look like" }),
      model: modelParam("image editing"),
      size: Type.Optional(literalUnion(IMAGE_SIZES, { description: "Output size (default: the model's choice)" })),
      markup: Type.Optional(Type.String({ description: "A PNG with transparency, the same size as the picture: fully transparent areas are edited, the rest is kept" })),
      save_as: Type.Optional(Type.String({ description: "Save as a working file at this new path in the working directory (.png, .jpg or .webp) instead of generated/" }))
    }),
    async execute(_id, params, signal, _onUpdate, ctx) {
      let model: string | null = null;
      try {
        if (deps.defaults?.automated === true) throw new MediaCallError(AUTOMATED_IMAGE_REFUSAL, 0);
        const cwd = cwdOf(deps, ctx);
        checkReplyLimit(deps, "images", 1);
        const input = await readPicture(deps, cwd, params.path);
        const target = await saveAsTarget(deps, cwd, params.save_as, PICTURE_EXTS);
        let mask: { bytes: Uint8Array; relative: string } | undefined;
        if (params.markup !== undefined && params.markup.trim() !== "") {
          mask = await readInput(deps, cwd, params.markup, "markup");
          if (!isPng(mask.bytes)) throw new MediaCallError(`The markup ${mask.relative} must be a PNG.`, 0);
          try {
            if (!pngHasAlpha(mask.bytes)) throw new MediaCallError(`The markup ${mask.relative} has no transparency; its transparent areas mark where to edit.`, 0);
          } catch (error) {
            throw error instanceof PngError ? new MediaCallError(`The markup ${mask.relative} could not be read: ${error.message}`, 0) : error;
          }
          const pictureDims = pictureSize(input.bytes);
          const maskDims = pictureSize(mask.bytes);
          if (pictureDims === null) throw new MediaCallError(`Could not read the size of ${input.relative} to check the markup against it.`, 0);
          if (maskDims === null || maskDims.width !== pictureDims.width || maskDims.height !== pictureDims.height) {
            throw new MediaCallError(`The markup must be the picture's size (${pictureDims.width}x${pictureDims.height}); ${mask.relative} is ${maskDims === null ? "unreadable" : `${maskDims.width}x${maskDims.height}`}.`, 0);
          }
        }
        const chosen = await deps.catalog.choose("image_edit", params.model, signal, deps.defaults?.image);
        model = chosen.model;
        const form = new FormData();
        form.set("model", model);
        form.set("prompt", params.prompt);
        form.set("image", pictureBlob(input), `image.${input.ext}`);
        if (mask !== undefined) form.set("mask", new Blob([Buffer.from(mask.bytes)], { type: "image/png" }), "mask.png");
        if (params.size !== undefined && params.size !== "auto") form.set("size", params.size);
        const outputFormat = target !== undefined && takesOpenAiImageControls(model) ? OUTPUT_FORMAT[target.ext] : undefined;
        if (outputFormat !== undefined) form.set("output_format", outputFormat);
        const answer = await deps.gateway.postForm("/images/edits", form, signal);
        const produced = await imagesFromAnswer(answer, deps.fetch ?? globalThis.fetch, signal);
        const stem = slugFromPrompt(`${fileStem(input.relative)}-edited`, "edited");
        const { media, note } = await savePictures(deps, cwd, stem, picturesOf(target === undefined ? produced : produced.slice(0, 1), params.size), model, target);
        countMade(deps, "images", media.length);
        return { content: [{ type: "text", text: savedText(media, "the edited image", model, chosen.others, note) }], details: { model, media } as MediaToolDetails };
      } catch (error) {
        return mediaFailure(error, model);
      }
    }
  });
}

export function createSpeakTool(deps: MediaToolDeps) {
  return defineTool({
    name: "speak",
    label: "Speak",
    description:
      "Turn text into natural speech with one of the platform's voice models and give the user an audio player in the chat. Saves an MP3 under generated/ (or an MP3 or WAV where save_as names). Use it when the user asks you to read something aloud, say it, narrate it, or make a voice-over or audio version.",
    promptSnippet: "Read text aloud: synthesize speech (MP3 under generated/, playable in the chat)",
    promptGuidelines: ["When the user asks to hear something, read it aloud, narrate or voice it, call speak with the exact words to say."],
    parameters: Type.Object({
      text: Type.String({ description: `The exact words to say, at most ${MAX_SPEECH_CHARS} characters` }),
      voice: Type.Optional(Type.String({ description: `A voice: ${SPEECH_VOICES.join(", ")} (default alloy), or a provider voice id` })),
      model: modelParam("speech"),
      instructions: Type.Optional(Type.String({ description: "How to deliver it (tone, pace, accent), for models that take delivery instructions" })),
      save_as: Type.Optional(Type.String({ description: "Save as a working file at this new path in the working directory (.mp3 or .wav) instead of generated/" }))
    }),
    async execute(_id, params, signal, _onUpdate, ctx) {
      let model: string | null = null;
      try {
        if (params.text.trim() === "") throw new MediaCallError("Give the words to say.", 0);
        if (params.text.length > MAX_SPEECH_CHARS) throw new MediaCallError(`Speech is limited to ${MAX_SPEECH_CHARS} characters per call; split the text.`, 0);
        const cwd = cwdOf(deps, ctx);
        const target = await saveAsTarget(deps, cwd, params.save_as, ["mp3", "wav"]);
        const chosen = await deps.catalog.choose("speech", params.model, signal, deps.defaults?.speech);
        model = chosen.model;
        // The host's voice belongs to its speech model; another model keeps the OpenAI default.
        const voice = params.voice?.trim() || (model === deps.defaults?.speech ? deps.defaults.voice : undefined) || "alloy";
        const body: Record<string, unknown> = { model, input: params.text, voice, response_format: target?.ext ?? "mp3" };
        if (params.instructions !== undefined && params.instructions.trim() !== "") body.instructions = params.instructions;
        const answer = await deps.gateway.bytes("/audio/speech", body, signal);
        const sniffed = sniffMime(answer.bytes);
        if (sniffed === null || !sniffed.mime.startsWith("audio/")) throw new MediaCallError("The model did not return audio.", 200);
        const stem = slugFromPrompt(params.text, "speech");
        const saved =
          target === undefined
            ? { path: await saveOutput(deps.files, cwd, stem, sniffed.ext, answer.bytes), working: false, note: "" }
            : await saveWorkingOrOutput(deps.files, cwd, target, sniffed.ext, stem, answer.bytes);
        const seconds = audioSeconds(answer.bytes);
        const media: ToolMedia[] = [{ kind: "audio", path: saved.path, mimeType: sniffed.mime, bytes: answer.bytes.byteLength, model, voice, ...(seconds !== null ? { seconds } : {}), ...(saved.working ? { working: true } : {}) }];
        return { content: [{ type: "text", text: savedText(media, "the speech", model, chosen.others, `${seconds !== null ? ` It runs ${seconds} s.` : ""}${saved.note}`) }], details: { model, media } as MediaToolDetails };
      } catch (error) {
        return mediaFailure(error, model);
      }
    }
  });
}

export function createTranscribeTool(deps: MediaToolDeps) {
  return defineTool({
    name: "transcribe",
    label: "Transcribe",
    description:
      "Turn speech in an audio file of the working directory (MP3, WAV, M4A, OGG, FLAC, WebM, or an MP4 video's sound) into text with one of the platform's speech recognition models. Saves the transcript under generated/ and returns its text.",
    promptSnippet: "Transcribe an audio file in the working directory to text",
    promptGuidelines: ["When the user gives you a recording, a voice note or a meeting audio file and wants its words, a summary or notes, call transcribe on it first."],
    parameters: Type.Object({
      path: Type.String({ description: "The audio file, relative to the working directory" }),
      model: modelParam("transcription"),
      language: Type.Optional(Type.String({ description: "The spoken language as an ISO-639-1 code (en, fr, ...), when known" }))
    }),
    async execute(_id, params, signal, _onUpdate, ctx) {
      let model: string | null = null;
      try {
        const cwd = cwdOf(deps, ctx);
        const input = await readInput(deps, cwd, params.path, "audio file");
        const sniffed = sniffMime(input.bytes);
        if (sniffed !== null && sniffed.mime.startsWith("image/")) throw new MediaCallError(`${input.relative} is a picture, not audio.`, 0);
        const chosen = await deps.catalog.choose("transcription", params.model, signal, deps.defaults?.transcription);
        model = chosen.model;
        const name = basename(input.relative);
        const form = new FormData();
        form.set("model", model);
        form.set("file", new Blob([Buffer.from(input.bytes)], { type: sniffed?.mime ?? "application/octet-stream" }), name);
        form.set("response_format", "json");
        if (params.language !== undefined && /^[a-z]{2}$/i.test(params.language)) form.set("language", params.language.toLowerCase());
        const answer = await deps.gateway.postForm<{ text?: unknown }>("/audio/transcriptions", form, signal);
        if (typeof answer?.text !== "string") throw new MediaCallError("The model returned no transcript.", 200);
        const text = answer.text.trim();
        const bytes = new TextEncoder().encode(`${text}\n`);
        const path = await saveOutput(deps.files, cwd, slugFromPrompt(`${fileStem(name)} transcript`, "transcript"), "txt", bytes);
        const media: ToolMedia[] = [
          { kind: "transcript", path, mimeType: "text/plain", bytes: bytes.byteLength, model, text: text.slice(0, TRANSCRIPT_EVENT_CHARS) }
        ];
        const shown = text.length > TRANSCRIPT_RESULT_CHARS ? `${text.slice(0, TRANSCRIPT_RESULT_CHARS)}\n[... ${text.length - TRANSCRIPT_RESULT_CHARS} more characters in ${path}]` : text;
        return {
          content: [{ type: "text", text: `Transcript of ${input.relative} (model ${model}), saved to ${path}:\n\n${shown === "" ? "(no speech found)" : shown}${othersLine(chosen.others)}` }],
          details: { model, media } as MediaToolDetails
        };
      } catch (error) {
        return mediaFailure(error, model);
      }
    }
  });
}
