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
import type { MediaToolDetails } from "./tools.js";
import { clipSeconds, createGenerateVideoTool, parseVideoJob } from "./video.js";

const hosted: GatewayConfig = { kind: "hosted", baseUrl: "https://api.example/v1", apiKey: "xpl_k" };
let cwd: string;
beforeEach(async () => {
  cwd = await mkdtemp(join(tmpdir(), "exp-code-media-video-"));
});
afterEach(async () => {
  await rm(cwd, { recursive: true, force: true });
});

function setup(statuses: { status: string; progress: number; error?: { message: string } }[]) {
  const urls: string[] = [];
  let reads = 0;
  const fetch = (async (url: string, init: RequestInit = {}) => {
    if (url.endsWith("/api/v1/models")) return Response.json(LISTING);
    urls.push(`${init.method} ${url}${typeof init.body === "string" ? ` ${init.body}` : ""}`);
    if (url.endsWith("/content")) return new Response(MP4, { headers: { "content-type": "video/mp4" } });
    const state = statuses[Math.min(reads, statuses.length - 1)]!;
    reads += 1;
    return Response.json({ id: "video_ab12", ...state });
  }) as unknown as typeof globalThis.fetch;
  const deps = { catalog: new MediaCatalog(hosted, { fetch }), gateway: new MediaGateway(hosted, { fetch }), files: localMediaFileOperations, cwd, fetch };
  return { deps, urls };
}

const mediaOf = (result: { details: unknown }) => (result.details as MediaToolDetails).media;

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
});
