/**
 * `generate_video`: a short clip from a prompt with one of the platform's video models.
 *
 * Video jobs are asynchronous: `POST /v1/videos` answers a queued job, `GET /v1/videos/{id}`
 * reports its status and progress, and `GET /v1/videos/{id}/content` answers the MP4 once it is
 * done. The tool polls until the job ends, reporting progress as partial results (the runner turns
 * them into `tool_update` events with `progress`), then saves the clip under `generated/`.
 */

import { defineTool } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import { literalUnion } from "../platform/format.js";
import type { ToolMedia, ToolProgress } from "../runner/protocol.js";
import { saveOutput, slugFromPrompt, sniffMime } from "./files.js";
import { MediaCallError, redact } from "./gateway.js";
import { cwdOf, mediaFailure, type MediaToolDeps, type MediaToolDetails, othersLine } from "./tools.js";

/** Video sizes the gateway's videos contract renders (engine `VIDEO_SIZES`). */
export const VIDEO_SIZES = ["1280x720", "720x1280", "1920x1080", "1080x1920", "854x480", "480x854"] as const;
/** Clip lengths every video family accepts (Veo: 4, 6 or 8). */
export const VIDEO_SECONDS = [4, 6, 8] as const;
export const MAX_VIDEO_PROMPT_CHARS = 4_000;
/** How often a job is read while it renders. */
export const VIDEO_POLL_MS = 4_000;
/** How long the tool waits for one job before giving up (it keeps rendering on the platform). */
export const VIDEO_WAIT_MS = 15 * 60_000;

const VIDEO_ID = /^video_[0-9a-f]{1,58}$/;

/** A video job as the gateway reports it (only the fields the tool reads). */
export interface VideoJob {
  id: string;
  status: "queued" | "in_progress" | "completed" | "failed";
  progress: number;
  error: string | null;
}

/** Read the gateway's OpenAI-shaped video object, or throw. */
export function parseVideoJob(value: unknown): VideoJob {
  const job = value as { id?: unknown; status?: unknown; progress?: unknown; error?: { message?: unknown } | null } | null;
  if (typeof job?.id !== "string" || !VIDEO_ID.test(job.id)) throw new MediaCallError("The gateway returned a malformed video job.", 200);
  const status = job.status;
  if (status !== "queued" && status !== "in_progress" && status !== "completed" && status !== "failed") {
    throw new MediaCallError(`The video job reported an unknown status (${String(status)}).`, 200);
  }
  const progress = typeof job.progress === "number" && Number.isFinite(job.progress) ? Math.min(100, Math.max(0, Math.round(job.progress))) : 0;
  const error = typeof job.error?.message === "string" ? job.error.message : null;
  return { id: job.id, status, progress, error };
}

/** The supported clip length nearest to the one asked for (4 when none). */
export function clipSeconds(requested: number | undefined): number {
  if (requested === undefined || !Number.isFinite(requested)) return VIDEO_SECONDS[0];
  return VIDEO_SECONDS.reduce((best, value) => (Math.abs(value - requested) < Math.abs(best - requested) ? value : best), VIDEO_SECONDS[0] as number);
}

export interface VideoToolOptions {
  pollMs?: number;
  waitMs?: number;
  /** Waits between polls (tests replace it). */
  sleep?: (ms: number, signal?: AbortSignal) => Promise<void>;
  now?: () => number;
}

const defaultSleep = (ms: number, signal?: AbortSignal) =>
  new Promise<void>((resolve, reject) => {
    if (signal?.aborted) return reject(new MediaCallError("The request was cancelled.", 0));
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      clearTimeout(timer);
      reject(new MediaCallError("The request was cancelled.", 0));
    };
    signal?.addEventListener("abort", onAbort, { once: true });
  });

export function createGenerateVideoTool(deps: MediaToolDeps, options: VideoToolOptions = {}) {
  const sleep = options.sleep ?? defaultSleep;
  const now = options.now ?? Date.now;
  return defineTool({
    name: "generate_video",
    label: "Generate video",
    description:
      "Create a short video clip (4 to 8 seconds) from a text description with one of the platform's video models. Rendering takes from seconds to a few minutes; the user sees its progress and then a player in the chat. Saves an MP4 under generated/. Use it when the user asks for a video, clip, animation or moving scene.",
    promptSnippet: "Generate a short video clip from a prompt (MP4 under generated/, playable in the chat)",
    promptGuidelines: [
      "When the user asks for a video, clip or animation, call generate_video with a cinematic prompt (subject, action, camera, setting, style). It is slower and costlier than an image, so make one clip unless asked for more."
    ],
    parameters: Type.Object({
      prompt: Type.String({ description: "What happens in the clip: subject, action, camera movement, setting, style" }),
      model: Type.Optional(Type.String({ description: "A catalog model id for video generation. Leave it out to use the best available one." })),
      seconds: Type.Optional(Type.Number({ description: "Clip length in seconds: 4, 6 or 8 (default 4)" })),
      size: Type.Optional(literalUnion(VIDEO_SIZES, { description: "Width x height (default 1280x720 landscape; 720x1280 portrait)" }))
    }),
    async execute(_id, params, signal, onUpdate, ctx) {
      let model: string | null = null;
      try {
        if (params.prompt.trim() === "") throw new MediaCallError("Describe the video.", 0);
        if (params.prompt.length > MAX_VIDEO_PROMPT_CHARS) throw new MediaCallError(`Video prompts are limited to ${MAX_VIDEO_PROMPT_CHARS} characters.`, 0);
        const chosen = await deps.catalog.choose("video", params.model, signal, deps.defaults?.video);
        model = chosen.model;
        const seconds = clipSeconds(params.seconds);
        const size = params.size ?? "1280x720";
        const report = (progress: ToolProgress) =>
          onUpdate?.({
            content: [{ type: "text", text: progress.status === "queued" ? "Video queued" : `Rendering video: ${progress.percent}%` }],
            details: { model, media: [], progress } as MediaToolDetails & { progress: ToolProgress }
          });
        let job = parseVideoJob(await deps.gateway.postJson("/videos", { model, prompt: params.prompt, seconds: String(seconds), size }, signal));
        const startedAt = now();
        while (job.status === "queued" || job.status === "in_progress") {
          report({ status: job.status, percent: job.progress });
          if (now() - startedAt > (options.waitMs ?? VIDEO_WAIT_MS)) {
            throw new MediaCallError(`The video (${job.id}) is still rendering after ${Math.round((options.waitMs ?? VIDEO_WAIT_MS) / 60_000)} minutes; it was not saved.`, 0);
          }
          await sleep(options.pollMs ?? VIDEO_POLL_MS, signal);
          job = parseVideoJob(await deps.gateway.getJson(`/videos/${job.id}`, signal));
        }
        if (job.status === "failed") throw new MediaCallError(`The video failed${job.error === null ? "" : `: ${redact(job.error).slice(0, 500)}`}`, 200);
        const content = await deps.gateway.bytes(`/videos/${job.id}/content`, undefined, signal);
        const sniffed = sniffMime(content.bytes);
        if (sniffed === null || !sniffed.mime.startsWith("video/")) throw new MediaCallError("The model did not return a video.", 200);
        const path = await saveOutput(deps.files, cwdOf(deps, ctx), slugFromPrompt(params.prompt, "video"), sniffed.ext, content.bytes);
        const media: ToolMedia[] = [{ kind: "video", path, mimeType: sniffed.mime, bytes: content.bytes.byteLength, model, size, seconds }];
        return {
          content: [
            {
              type: "text",
              text: `Saved the ${seconds} s video to ${path} (model ${model}). The user sees it in the chat already; refer to the file by name rather than describing it again.${othersLine(chosen.others)}`
            }
          ],
          details: { model, media } as MediaToolDetails
        };
      } catch (error) {
        return mediaFailure(error, model);
      }
    }
  });
}
