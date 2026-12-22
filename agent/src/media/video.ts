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
import { videoSecondUsd } from "./catalog.js";
import { saveOutput, saveWorkingOrOutput, slugFromPrompt, sniffMime } from "./files.js";
import { MediaCallError, redact } from "./gateway.js";
import { checkReplyLimit, countMade, cwdOf, mediaFailure, type MediaToolDeps, type MediaToolDetails, othersLine, saveAsTarget } from "./tools.js";

/** The refusal in a run no person started (a trigger or schedule). */
export const AUTOMATED_VIDEO_REFUSAL = "Videos are made only in chats a person started.";

/** Video sizes the gateway's videos contract renders (engine `VIDEO_SIZES`). */
export const VIDEO_SIZES = ["1280x720", "720x1280", "1920x1080", "1080x1920", "854x480", "480x854"] as const;
/** Aspect ratios and resolutions, as people name them: a pair picks one of the sizes. */
export const VIDEO_ASPECTS = ["16:9", "9:16"] as const;
export const VIDEO_RESOLUTIONS = ["480p", "720p", "1080p"] as const;
const SIZE_OF: Record<(typeof VIDEO_ASPECTS)[number], Record<(typeof VIDEO_RESOLUTIONS)[number], (typeof VIDEO_SIZES)[number]>> = {
  "16:9": { "480p": "854x480", "720p": "1280x720", "1080p": "1920x1080" },
  "9:16": { "480p": "480x854", "720p": "720x1280", "1080p": "1080x1920" },
};
/** The size a request names: `size` wins; else its aspect and resolution (16:9 and 720p when left out). */
export function videoSize(size: (typeof VIDEO_SIZES)[number] | undefined, aspect?: (typeof VIDEO_ASPECTS)[number], resolution?: (typeof VIDEO_RESOLUTIONS)[number]): (typeof VIDEO_SIZES)[number] {
  return size ?? SIZE_OF[aspect ?? "16:9"][resolution ?? "720p"];
}
/** Clip lengths every video family accepts (Veo: 4, 6 or 8). */
export const VIDEO_SECONDS = [4, 6, 8] as const;
export const MAX_VIDEO_PROMPT_CHARS = 4_000;
/** How often a job is read in its first minute, and after it. */
export const VIDEO_POLL_FIRST_MINUTE_MS = 10_000;
export const VIDEO_POLL_MS = 20_000;
/** How long the tool waits for one job before giving up (it keeps rendering on the platform). */
export const VIDEO_WAIT_MS = 14 * 60_000;
/** The longest a poll waits on a gateway's Retry-After before reading again. */
const MAX_RETRY_AFTER_MS = 120_000;

/** The wait before the next read of a job that has been rendering for `elapsedMs`. */
export const videoPollDelay = (elapsedMs: number) => (elapsedMs < 60_000 ? VIDEO_POLL_FIRST_MINUTE_MS : VIDEO_POLL_MS);

/**
 * Credits for an answer line (1 credit = 1 US cent, the unit people see everywhere), rounded the way the
 * clip card rounds them: whole credits, at least 1 for any cost above zero, grouped ("2,000 credits").
 */
export function formatCredits(usd: number): string {
  const credits = usd > 0 ? Math.max(1, Math.round(usd * 100)) : 0;
  return `${credits.toLocaleString("en-US")} ${credits === 1 ? "credit" : "credits"}`;
}

/** The cost a job reports (`usage.cost` or `cost`, USD), or undefined. */
export function reportedCost(value: unknown): number | undefined {
  const job = value as { usage?: { cost?: unknown } | null; cost?: unknown } | null;
  for (const cost of [job?.usage?.cost, job?.cost]) {
    if (typeof cost === "number" && Number.isFinite(cost) && cost >= 0) return cost;
    if (typeof cost === "string" && cost.trim() !== "" && Number.isFinite(Number(cost)) && Number(cost) >= 0) return Number(cost);
  }
  return undefined;
}

/** Statuses of a create whose answer is lost: the job may exist and be billed. */
const UNCERTAIN_SUBMIT = (error: MediaCallError) => error.facts.answerLost === true || error.status >= 500 || error.status === 408 || error.status === 409;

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
  /** The wait between reads for a job rendering for `elapsedMs` (tests replace it). */
  pollDelay?: (elapsedMs: number) => number;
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
      "Create a short video clip (4 to 8 seconds) from a text description with one of the platform's video models. Rendering takes from seconds to a few minutes; the user sees its progress and then a player in the chat. Saves an MP4 under generated/ (or where save_as names). Clips are priced per second; quote: true answers the price and makes nothing.",
    promptSnippet: "Generate a short video clip from a prompt (MP4 under generated/, playable in the chat)",
    promptGuidelines: [
      "When the user asks for a video, clip or animation, call generate_video with a cinematic prompt (subject, action, camera, setting, style). It is slower and costlier than an image, so make one clip unless asked for more.",
      "When the user asks what a clip would cost, or before a long or 1080p clip, call it with quote: true first. If a clip fails or times out, do not make it again without asking the user: the first may still be billed."
    ],
    parameters: Type.Object({
      prompt: Type.String({ description: "What happens in the clip: subject, action, camera movement, setting, style" }),
      model: Type.Optional(Type.String({ description: "A catalog model id for video generation. Leave it out to use the best available one." })),
      seconds: Type.Optional(Type.Number({ description: "Clip length in seconds: 4, 6 or 8 (default 4)" })),
      size: Type.Optional(literalUnion(VIDEO_SIZES, { description: "Width x height (default 1280x720 landscape; 720x1280 portrait). Wins over aspect and resolution." })),
      aspect: Type.Optional(literalUnion(VIDEO_ASPECTS, { description: "Aspect ratio: 16:9 landscape (default) or 9:16 portrait" })),
      resolution: Type.Optional(literalUnion(VIDEO_RESOLUTIONS, { description: "480p, 720p (default) or 1080p" })),
      quote: Type.Optional(Type.Boolean({ description: "Answer the price and settings only; make nothing" })),
      save_as: Type.Optional(Type.String({ description: "Save as a working file at this new .mp4 path in the working directory instead of generated/" }))
    }),
    async execute(_id, params, signal, onUpdate, ctx) {
      let model: string | null = null;
      try {
        if (params.prompt.trim() === "") throw new MediaCallError("Describe the video.", 0);
        if (params.prompt.length > MAX_VIDEO_PROMPT_CHARS) throw new MediaCallError(`Video prompts are limited to ${MAX_VIDEO_PROMPT_CHARS} characters.`, 0);
        const quote = params.quote === true;
        if (!quote && deps.defaults?.automated === true) throw new MediaCallError(AUTOMATED_VIDEO_REFUSAL, 0);
        if (!quote) checkReplyLimit(deps, "clips", 1);
        const cwd = cwdOf(deps, ctx);
        const target = quote ? undefined : await saveAsTarget(deps, cwd, params.save_as, ["mp4"]);
        const chosen = await deps.catalog.choose("video", params.model, signal, deps.defaults?.video);
        model = chosen.model;
        const seconds = clipSeconds(params.seconds);
        const size = videoSize(params.size, params.aspect, params.resolution);
        const perSecond = videoSecondUsd(await deps.catalog.videoSecondRates(model, signal), size);
        const estimate = perSecond === undefined ? undefined : perSecond * seconds;
        const budget = deps.defaults?.videoBudgetUsd;
        const settings = `a ${seconds} s ${size} clip on ${model}`;
        if (quote) {
          const price = estimate === undefined ? `The price of ${settings} is not published, so it cannot be quoted.` : `About ${formatCredits(estimate)} for ${settings}.`;
          const over = budget !== undefined && estimate !== undefined && estimate > budget ? ` That is more than the ${formatCredits(budget)} left in today's video budget.` : "";
          return { content: [{ type: "text", text: `${price}${over}${othersLine(chosen.others)}` }], details: { model, media: [] } as MediaToolDetails };
        }
        if (budget !== undefined) {
          if (estimate === undefined) throw new MediaCallError(`${model}'s price is not published, so it cannot be checked against the ${formatCredits(budget)} left in today's video budget.`, 0);
          if (estimate > budget) throw new MediaCallError(`This clip would cost about ${formatCredits(estimate)}, more than the ${formatCredits(budget)} left in today's video budget. Try a shorter or smaller clip, or a cheaper model.`, 0);
        }
        const report = (progress: ToolProgress) =>
          onUpdate?.({
            content: [{ type: "text", text: progress.status === "queued" ? "Video queued" : `Rendering video: ${progress.percent}%` }],
            details: { model, media: [], progress } as MediaToolDetails & { progress: ToolProgress }
          });
        let raw: unknown;
        try {
          raw = await deps.gateway.postJson("/videos", { model, prompt: params.prompt, seconds: String(seconds), size }, signal);
        } catch (error) {
          if (error instanceof MediaCallError && UNCERTAIN_SUBMIT(error)) {
            throw new MediaCallError(
              `${error.message} The video request may still have been accepted and billed, so do not make this clip again without asking the user.`,
              error.status,
              error.facts
            );
          }
          throw error;
        }
        let job = parseVideoJob(raw);
        // A submitted clip counts toward the reply's limit even if it never finishes (it may still be billed).
        countMade(deps, "clips", 1);
        const startedAt = now();
        const waitMs = options.waitMs ?? VIDEO_WAIT_MS;
        while (job.status === "queued" || job.status === "in_progress") {
          report({ status: job.status, percent: job.progress });
          const elapsed = now() - startedAt;
          if (elapsed > waitMs) {
            throw new MediaCallError(
              `The video (${job.id}) is still rendering after ${Math.round(waitMs / 60_000)} minutes; it was not saved. It may still finish and be billed, so do not make it again without asking the user.`,
              0
            );
          }
          await sleep((options.pollDelay ?? videoPollDelay)(elapsed), signal);
          try {
            raw = await deps.gateway.getJson(`/videos/${job.id}`, signal);
            job = parseVideoJob(raw);
          } catch (error) {
            if (!(error instanceof MediaCallError) || error.status !== 429) throw error;
            // The gateway asked the tool to slow down: wait as told, then read again.
            await sleep(Math.min(MAX_RETRY_AFTER_MS, error.facts.retryAfterMs ?? VIDEO_POLL_MS), signal);
          }
        }
        if (job.status === "failed") throw new MediaCallError(`The video failed${job.error === null ? "" : `: ${redact(job.error).slice(0, 500)}`}`, 200);
        const content = await deps.gateway.bytes(`/videos/${job.id}/content`, undefined, signal);
        const sniffed = sniffMime(content.bytes);
        if (sniffed === null || !sniffed.mime.startsWith("video/")) throw new MediaCallError("The model did not return a video.", 200);
        const charged = reportedCost(raw);
        const costUsd = charged ?? estimate;
        const stem = slugFromPrompt(params.prompt, "video");
        const saved =
          target === undefined
            ? { path: await saveOutput(deps.files, cwd, stem, sniffed.ext, content.bytes), working: false, note: "" }
            : await saveWorkingOrOutput(deps.files, cwd, target, sniffed.ext, stem, content.bytes);
        const media: ToolMedia[] = [
          {
            kind: "video",
            path: saved.path,
            mimeType: sniffed.mime,
            bytes: content.bytes.byteLength,
            model,
            size,
            seconds,
            ...(costUsd !== undefined ? { costUsd, ...(charged === undefined ? { costEstimated: true } : {}) } : {}),
            ...(saved.working ? { working: true } : {})
          }
        ];
        const cost = costUsd === undefined ? "" : ` for ${charged === undefined ? "about " : ""}${formatCredits(costUsd)}`;
        const where = saved.working ? `as a working file at ${saved.path}` : `to ${saved.path}`;
        const shown = saved.working ? "It is shown small in the chat as a step, not as the answer." : "The user sees it in the chat already; refer to the file by name rather than describing it again.";
        return {
          content: [{ type: "text", text: `Saved the ${seconds} s video ${where} (model ${model})${cost}. ${shown}${saved.note}${othersLine(chosen.others)}` }],
          details: { model, media } as MediaToolDetails
        };
      } catch (error) {
        return mediaFailure(error, model);
      }
    }
  });
}
