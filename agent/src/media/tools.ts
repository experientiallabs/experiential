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
import { FileTooLargeError, fileStem, type MediaFileOperations, saveOutput, slugFromPrompt, sniffMime, workspacePath } from "./files.js";
import { MEDIA_CALL_TIMEOUT_MS, MediaCallError, type MediaGateway, readBounded } from "./gateway.js";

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

/** Save each picture and describe it. */
async function saveImages(deps: MediaToolDeps, cwd: string, stem: string, pictures: Uint8Array[], model: string, size: string | undefined): Promise<ToolMedia[]> {
  const media: ToolMedia[] = [];
  for (const bytes of pictures) {
    const sniffed = sniffMime(bytes);
    if (sniffed === null || !sniffed.mime.startsWith("image/")) throw new MediaCallError("The model returned something that is not an image.", 200);
    const path = await saveOutput(deps.files, cwd, stem, sniffed.ext, bytes);
    media.push({ kind: "image", path, mimeType: sniffed.mime, bytes: bytes.byteLength, model, ...(size !== undefined && size !== "auto" ? { size } : {}) });
  }
  return media;
}

function savedText(media: ToolMedia[], what: string, model: string, others: string[]): string {
  const files = media.map((item) => item.path).join(", ");
  return `Saved ${what} to ${files} (model ${model}). The user sees ${media.length === 1 ? "it" : "them"} in the chat already; refer to the file by name rather than describing it again.${othersLine(others)}`;
}

async function readInput(deps: MediaToolDeps, cwd: string, path: string, what: string): Promise<{ bytes: Uint8Array; relative: string }> {
  const resolved = workspacePath(cwd, path);
  if (resolved === undefined) throw new MediaCallError(`${path} is outside the working directory. Copy the ${what} into it first.`, 0);
  let bytes: Uint8Array;
  try {
    bytes = await deps.files.readFile(resolved.absolute, MAX_UPLOAD_BYTES);
  } catch (error) {
    if (error instanceof FileTooLargeError) throw new MediaCallError(`${resolved.relative} is larger than ${MAX_UPLOAD_BYTES / 1024 / 1024} MB.`, 0);
    throw new MediaCallError(`Could not read ${resolved.relative}: ${(error as Error).message}`, 0);
  }
  if (bytes.byteLength === 0) throw new MediaCallError(`${resolved.relative} is empty.`, 0);
  return { bytes, relative: resolved.relative };
}

const modelParam = (kind: string) =>
  Type.Optional(Type.String({ description: `A catalog model id for ${kind}. Leave it out to use the best available one; the result names the alternatives.` }));

export function createGenerateImageTool(deps: MediaToolDeps) {
  return defineTool({
    name: "generate_image",
    label: "Generate image",
    description:
      "Create a picture from a text description with one of the platform's image models (drawings, illustrations, photos, logos, icons, diagrams in a visual style). Saves it under generated/ and shows it to the user in the chat. Use it whenever the user asks you to draw, paint, illustrate, design or picture something.",
    promptSnippet: "Generate images from a text prompt (saved under generated/, shown in the chat)",
    promptGuidelines: [
      "When the user asks to draw, illustrate, design or show a picture of something, call generate_image instead of describing the image or writing code that draws it. Write a vivid, specific prompt (subject, style, composition, lighting)."
    ],
    parameters: Type.Object({
      prompt: Type.String({ description: "What the picture shows: subject, style, composition, colors, mood. Be specific." }),
      model: modelParam("image generation"),
      size: Type.Optional(literalUnion(IMAGE_SIZES, { description: "Width x height in pixels (default 1024x1024): 1536x1024 landscape, 1024x1536 portrait" })),
      n: Type.Optional(Type.Number({ description: `How many variations, 1 to ${MAX_IMAGES} (default 1)` }))
    }),
    async execute(_id, params, signal, _onUpdate, ctx) {
      let model: string | null = null;
      try {
        const chosen = await deps.catalog.choose("image", params.model, signal, deps.defaults?.image);
        model = chosen.model;
        const n = Math.min(MAX_IMAGES, Math.max(1, Math.round(params.n ?? 1)));
        const size = params.size ?? "1024x1024";
        const body: Record<string, unknown> = { model, prompt: params.prompt, n };
        if (size !== "auto") body.size = size;
        const answer = await deps.gateway.postJson("/images/generations", body, signal);
        const pictures = await imagesFromAnswer(answer, deps.fetch ?? globalThis.fetch, signal);
        const media = await saveImages(deps, cwdOf(deps, ctx), slugFromPrompt(params.prompt, "image"), pictures, model, size);
        return { content: [{ type: "text", text: savedText(media, media.length === 1 ? "the image" : `${media.length} images`, model, chosen.others) }], details: { model, media } as MediaToolDetails };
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
      "Change an existing picture in the working directory with one of the platform's image models: restyle it, add or remove things, change colors or background. Saves the result under generated/ (the original is kept) and shows it in the chat.",
    promptSnippet: "Edit an image file in the working directory from a text instruction",
    promptGuidelines: ["When the user asks to change, restyle or fix a picture they gave you or one you made, call edit_image with that file's path."],
    parameters: Type.Object({
      path: Type.String({ description: "The picture to edit (PNG, JPEG or WebP), relative to the working directory" }),
      prompt: Type.String({ description: "What to change, and what the result should look like" }),
      model: modelParam("image editing"),
      size: Type.Optional(literalUnion(IMAGE_SIZES, { description: "Output size (default: the model's choice)" }))
    }),
    async execute(_id, params, signal, _onUpdate, ctx) {
      let model: string | null = null;
      try {
        const cwd = cwdOf(deps, ctx);
        const input = await readInput(deps, cwd, params.path, "picture");
        const sniffed = sniffMime(input.bytes);
        if (sniffed === null || !["image/png", "image/jpeg", "image/webp"].includes(sniffed.mime)) {
          throw new MediaCallError(`${input.relative} is not a PNG, JPEG or WebP picture.`, 0);
        }
        const chosen = await deps.catalog.choose("image_edit", params.model, signal, deps.defaults?.image);
        model = chosen.model;
        const form = new FormData();
        form.set("model", model);
        form.set("prompt", params.prompt);
        form.set("image", new Blob([Buffer.from(input.bytes)], { type: sniffed.mime }), `image.${sniffed.ext}`);
        if (params.size !== undefined && params.size !== "auto") form.set("size", params.size);
        const answer = await deps.gateway.postForm("/images/edits", form, signal);
        const pictures = await imagesFromAnswer(answer, deps.fetch ?? globalThis.fetch, signal);
        const stem = `${fileStem(input.relative)}-edited`;
        const media = await saveImages(deps, cwd, slugFromPrompt(stem, "edited"), pictures, model, params.size);
        return { content: [{ type: "text", text: savedText(media, "the edited image", model, chosen.others) }], details: { model, media } as MediaToolDetails };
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
      "Turn text into natural speech with one of the platform's voice models and give the user an audio player in the chat. Saves an MP3 under generated/. Use it when the user asks you to read something aloud, say it, narrate it, or make a voice-over or audio version.",
    promptSnippet: "Read text aloud: synthesize speech (MP3 under generated/, playable in the chat)",
    promptGuidelines: ["When the user asks to hear something, read it aloud, narrate or voice it, call speak with the exact words to say."],
    parameters: Type.Object({
      text: Type.String({ description: `The exact words to say, at most ${MAX_SPEECH_CHARS} characters` }),
      voice: Type.Optional(Type.String({ description: `A voice: ${SPEECH_VOICES.join(", ")} (default alloy), or a provider voice id` })),
      model: modelParam("speech"),
      instructions: Type.Optional(Type.String({ description: "How to deliver it (tone, pace, accent), for models that take delivery instructions" }))
    }),
    async execute(_id, params, signal, _onUpdate, ctx) {
      let model: string | null = null;
      try {
        if (params.text.trim() === "") throw new MediaCallError("Give the words to say.", 0);
        if (params.text.length > MAX_SPEECH_CHARS) throw new MediaCallError(`Speech is limited to ${MAX_SPEECH_CHARS} characters per call; split the text.`, 0);
        const chosen = await deps.catalog.choose("speech", params.model, signal, deps.defaults?.speech);
        model = chosen.model;
        // The host's voice belongs to its speech model; another model keeps the OpenAI default.
        const voice = params.voice?.trim() || (model === deps.defaults?.speech ? deps.defaults.voice : undefined) || "alloy";
        const body: Record<string, unknown> = { model, input: params.text, voice, response_format: "mp3" };
        if (params.instructions !== undefined && params.instructions.trim() !== "") body.instructions = params.instructions;
        const answer = await deps.gateway.bytes("/audio/speech", body, signal);
        const sniffed = sniffMime(answer.bytes);
        if (sniffed === null || !sniffed.mime.startsWith("audio/")) throw new MediaCallError("The model did not return audio.", 200);
        const path = await saveOutput(deps.files, cwdOf(deps, ctx), slugFromPrompt(params.text, "speech"), sniffed.ext, answer.bytes);
        const media: ToolMedia[] = [{ kind: "audio", path, mimeType: sniffed.mime, bytes: answer.bytes.byteLength, model, voice }];
        return { content: [{ type: "text", text: savedText(media, "the speech", model, chosen.others) }], details: { model, media } as MediaToolDetails };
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
