import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import type { GatewayConfig } from "../gateway/config.js";
import { LISTING } from "./catalog.test.js";
import { MediaCatalog } from "./catalog.js";
import { MP4 } from "./files.test.js";
import { localMediaFileOperations } from "./files.js";
import { MediaGateway } from "./gateway.js";
import type { MediaToolDeps, MediaToolDetails } from "./tools.js";
import { clipSeconds, createGenerateVideoTool, formatCredits, parseVideoJob, reportedCost, videoPollDelay } from "./video.js";

const hosted: GatewayConfig = { kind: "hosted", baseUrl: "https://api.example/v1", apiKey: "xpl_k" };
let cwd: string;
beforeEach(async () => {
  cwd = await mkdtemp(join(tmpdir(), "exp-code-media-video-"));
});
afterEach(async () => {
  await rm(cwd, { recursive: true, force: true });
});

type Answer = { status: string; progress: number; error?: { message: string }; usage?: { cost: number }; http?: number; retryAfter?: string };

const PRICED = { providers: [{ unit_prices: { kind: "video_second", rates: { "": 50_000_000, "720p": 82_500_000 } } }] };

function setup(statuses: Answer[], options: { prices?: unknown; defaults?: MediaToolDeps["defaults"]; submit?: () => Response } = {}) {
  const urls: string[] = [];
  let reads = 0;
  const fetch = (async (url: string, init: RequestInit = {}) => {
    if (url.endsWith("/api/v1/models")) return Response.json(LISTING);
    if (url.endsWith("/providers")) return Response.json(options.prices ?? { providers: [] });
    if (init.method === "POST" && options.submit !== undefined) {
      urls.push(`POST ${url}`);
      return options.submit();
    }
    urls.push(`${init.method} ${url}${typeof init.body === "string" ? ` ${init.body}` : ""}`);
    if (url.endsWith("/content")) return new Response(MP4, { headers: { "content-type": "video/mp4" } });
    const { http, retryAfter, ...state } = statuses[Math.min(reads, statuses.length - 1)]!;
    reads += 1;
    if (http !== undefined) return new Response("busy", { status: http, headers: retryAfter === undefined ? {} : { "retry-after": retryAfter } });
    return Response.json({ id: "video_ab12", ...state });
  }) as unknown as typeof globalThis.fetch;
  const deps: MediaToolDeps = { catalog: new MediaCatalog(hosted, { fetch }), gateway: new MediaGateway(hosted, { fetch }), files: localMediaFileOperations, cwd, fetch, defaults: options.defaults };
  return { deps, urls };
}

const mediaOf = (result: { details: unknown }) => (result.details as MediaToolDetails).media;
const text = (result: { content: { type: string; text?: string }[] }) => result.content.map((part) => part.text ?? "").join("");
const run = (deps: MediaToolDeps, params: Record<string, unknown>, options: Parameters<typeof createGenerateVideoTool>[1] = { sleep: async () => undefined }) =>
  createGenerateVideoTool(deps, options).execute("t", params as never, undefined, undefined, undefined as never);

describe("generate_video", () => {
  it("submits, polls with progress until done, and saves the clip", async () => {
    const { deps, urls } = setup([
      { status: "queued", progress: 0 },
      { status: "in_progress", progress: 40 },
      { status: "completed", progress: 100 }
    ]);
    const updates: unknown[] = [];
    const tool = createGenerateVideoTool(deps, { sleep: async () => undefined });
    const result = await tool.execute("t", { prompt: "A paper boat on a stream", seconds: 7.5 }, undefined, (partial) => updates.push(partial.details), undefined as never);
    expect(urls).toEqual([
      'POST https://api.example/v1/videos {"model":"veo-3.1-generate-preview","prompt":"A paper boat on a stream","seconds":"8","size":"1280x720"}',
      "GET https://api.example/v1/videos/video_ab12",
      "GET https://api.example/v1/videos/video_ab12",
      "GET https://api.example/v1/videos/video_ab12/content"
    ]);
    expect(updates.map((details) => (details as { progress: unknown }).progress)).toEqual([
      { status: "queued", percent: 0 },
      { status: "in_progress", percent: 40 }
    ]);
    expect(mediaOf(result)).toEqual([
      { kind: "video", path: "generated/paper-boat-on-stream.mp4", mimeType: "video/mp4", bytes: MP4.length, model: "veo-3.1-generate-preview", size: "1280x720", seconds: 8 }
    ]);
  });

  it("reports a failed job and gives up after the wait", async () => {
    const failed = await createGenerateVideoTool(setup([{ status: "failed", progress: 0, error: { message: "policy for xpl_secret" } }]).deps, { sleep: async () => undefined }).execute("t", { prompt: "x" }, undefined, undefined, undefined as never);
    expect(failed.content[0]).toEqual({ type: "text", text: "The video failed: policy for [redacted key]" });
    let clock = 0;
    const slow = await createGenerateVideoTool(setup([{ status: "in_progress", progress: 5 }]).deps, { sleep: async () => void (clock += 60_000), now: () => clock, waitMs: 120_000 }).execute(
      "t",
      { prompt: "x" },
      undefined,
      undefined,
      undefined as never
    );
    expect(slow.isError).toBe(true);
    expect(slow.content[0]).toMatchObject({ text: expect.stringMatching(/still rendering after 2 minutes/) });
  });

  it("reads jobs strictly and rounds clip lengths", () => {
    expect(parseVideoJob({ id: "video_1", status: "in_progress", progress: 33.4 })).toEqual({ id: "video_1", status: "in_progress", progress: 33, error: null });
    expect(() => parseVideoJob({ id: "../x", status: "queued" })).toThrow(/malformed/);
    expect(clipSeconds(undefined)).toBe(4);
    expect(clipSeconds(5.9)).toBe(6);
    expect(clipSeconds(20)).toBe(8);
  });

  it("quotes the published price and makes nothing", async () => {
    const priced = setup([{ status: "completed", progress: 100 }], { prices: PRICED });
    const quote = await run(priced.deps, { prompt: "x", quote: true });
    expect(text(quote)).toMatch(/^About 33 credits for a 4 s 1280x720 clip on veo-3\.1-generate-preview\./);
    expect(priced.urls).toEqual([]);
    const unknown = setup([{ status: "completed", progress: 100 }]);
    expect(text(await run(unknown.deps, { prompt: "x", quote: true, size: "1920x1080" }))).toMatch(/price of a 4 s 1920x1080 clip on veo-3.1-generate-preview is not published/);
  });

  it("refuses a clip over the budget, or of unknown price under one, before any submit", async () => {
    const over = setup([{ status: "completed", progress: 100 }], { prices: PRICED, defaults: { videoBudgetUsd: 0.5 } });
    expect(text(await run(over.deps, { prompt: "x", seconds: 8 }))).toBe(
      "This clip would cost about 66 credits, more than the 50 credits left in today's video budget. Try a shorter or smaller clip, or a cheaper model."
    );
    const unpriced = setup([{ status: "completed", progress: 100 }], { defaults: { videoBudgetUsd: 5 } });
    expect(text(await run(unpriced.deps, { prompt: "x" }))).toMatch(/price is not published, so it cannot be checked against the 500 credits left/);
    expect([...over.urls, ...unpriced.urls]).toEqual([]);
    const automated = setup([{ status: "completed", progress: 100 }], { defaults: { automated: true } });
    expect(text(await run(automated.deps, { prompt: "x" }))).toBe("Videos are made only in chats a person started.");
  });

  it("puts the gateway's cost on the clip, else the estimate, and saves a working file", async () => {
    const charged = setup([{ status: "completed", progress: 100, usage: { cost: 0.3 } }], { prices: PRICED, defaults: { videoBudgetUsd: 1 } });
    const result = await run(charged.deps, { prompt: "A boat", save_as: "clips/boat.mp4" });
    expect(mediaOf(result)[0]).toMatchObject({ path: "clips/boat.mp4", working: true, costUsd: 0.3 });
    expect(mediaOf(result)[0]).not.toHaveProperty("costEstimated");
    expect(text(result)).toMatch(/^Saved the 4 s video as a working file at clips\/boat.mp4 \(model veo-3.1-generate-preview\) for 30 credits\./);
    const estimated = setup([{ status: "completed", progress: 100 }], { prices: PRICED });
    const second = await run(estimated.deps, { prompt: "A boat" });
    expect(mediaOf(second)[0]).toMatchObject({ path: "generated/boat.mp4", costUsd: 0.33, costEstimated: true });
    expect(text(second)).toMatch(/for about 33 credits\./);
    const unknown = setup([{ status: "completed", progress: 100 }]);
    expect(mediaOf(await run(unknown.deps, { prompt: "A boat" }))[0]).not.toHaveProperty("costUsd");
  });

  it("polls every 10 s, then 20 s, and honors a poll's Retry-After", async () => {
    expect(videoPollDelay(0)).toBe(10_000);
    expect(videoPollDelay(59_000)).toBe(10_000);
    expect(videoPollDelay(60_000)).toBe(20_000);
    const waits: number[] = [];
    const { deps } = setup([{ status: "queued", progress: 0 }, { status: "queued", progress: 0, http: 429, retryAfter: "7" }, { status: "completed", progress: 100 }]);
    const result = await run(deps, { prompt: "x" }, { sleep: async (ms) => void waits.push(ms) });
    expect(result.isError).toBeUndefined();
    expect(waits).toEqual([10_000, 7_000, 10_000]);
  });

  it("never resubmits a create whose answer may be lost, and says not to remake it", async () => {
    for (const status of [500, 408, 409]) {
      const { deps, urls } = setup([], { submit: () => new Response("x", { status }) });
      const result = await run(deps, { prompt: "x" });
      expect(text(result)).toMatch(/may still have been accepted and billed, so do not make this clip again without asking the user/);
      expect(urls).toEqual(["POST https://api.example/v1/videos"]);
    }
    const refused = setup([], { submit: () => Response.json({ error: { message: "bad size" } }, { status: 400 }) });
    expect(text(await run(refused.deps, { prompt: "x" }))).toBe("The gateway refused the request (400): bad size");
  });

  it("reads reported costs and formats credits", () => {
    expect(reportedCost({ usage: { cost: 0.25 } })).toBe(0.25);
    expect(reportedCost({ cost: "1.5" })).toBe(1.5);
    expect(reportedCost({ id: "video_1" })).toBeUndefined();
    expect(formatCredits(0.33)).toBe("33 credits");
    expect(formatCredits(0.0042)).toBe("1 credit");
    expect(formatCredits(20)).toBe("2,000 credits");
  });
});
