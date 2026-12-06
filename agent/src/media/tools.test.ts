import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import type { GatewayConfig } from "../gateway/config.js";
import { LISTING } from "./catalog.test.js";
import { MediaCatalog } from "./catalog.js";
import { MP3, PNG } from "./files.test.js";
import { localMediaFileOperations } from "./files.js";
import { MediaGateway } from "./gateway.js";
import { createEditImageTool, createGenerateImageTool, createSpeakTool, createTranscribeTool, type MediaToolDeps, type MediaToolDetails } from "./tools.js";

const hosted: GatewayConfig = { kind: "hosted", baseUrl: "https://api.example/v1", apiKey: "xpl_k" };

type Call = { url: string; body: unknown };

/** A gateway that answers the listing and one media route. */
function fakeGateway(route: (url: string, init: RequestInit) => Response) {
  const calls: Call[] = [];
  const fetch = (async (url: string, init: RequestInit = {}) => {
    if (url.endsWith("/api/v1/models")) return Response.json(LISTING);
    const body = typeof init.body === "string" ? JSON.parse(init.body) : init.body instanceof FormData ? Object.fromEntries([...init.body.entries()].map(([k, v]) => [k, typeof v === "string" ? v : `blob:${(v as Blob).size}`])) : undefined;
    calls.push({ url, body });
    return route(url, init);
  }) as unknown as typeof globalThis.fetch;
  return { fetch, calls };
}

let cwd: string;
beforeEach(async () => {
  cwd = await mkdtemp(join(tmpdir(), "exp-code-media-tools-"));
});
afterEach(async () => {
  await rm(cwd, { recursive: true, force: true });
});

function deps(fetch: typeof globalThis.fetch): MediaToolDeps {
  return { catalog: new MediaCatalog(hosted, { fetch }), gateway: new MediaGateway(hosted, { fetch }), files: localMediaFileOperations, cwd, fetch };
}

const text = (result: { content: { type: string; text?: string }[] }) => result.content.map((part) => part.text ?? "").join("");

const mediaOf = (result: { details: unknown }) => (result.details as MediaToolDetails).media;

describe("generate_image", () => {
  it("calls the default image model, saves the picture and returns its media marker", async () => {
    const gateway = fakeGateway(() => Response.json({ data: [{ b64_json: Buffer.from(PNG).toString("base64") }] }));
    const result = await createGenerateImageTool(deps(gateway.fetch)).execute("t1", { prompt: "A red fox in snow", size: "1536x1024" }, undefined, undefined, undefined as never);
    expect(result.isError).toBeUndefined();
    expect(gateway.calls[0]).toEqual({ url: "https://api.example/v1/images/generations", body: { model: "gpt-image-2", prompt: "A red fox in snow", n: 1, size: "1536x1024" } });
    expect(mediaOf(result)).toEqual([{ kind: "image", path: "generated/red-fox-in-snow.png", mimeType: "image/png", bytes: PNG.length, model: "gpt-image-2", size: "1536x1024" }]);
    expect(new Uint8Array(await readFile(join(cwd, "generated/red-fox-in-snow.png")))).toEqual(PNG);
    expect(text(result)).toMatch(/Saved the image to generated\/red-fox-in-snow.png \(model gpt-image-2\).*Other models for this: gpt-image-1/s);
  });

  it("downloads a URL answer and reports a refusal as an error result", async () => {
    let refuse = false;
    const gateway = fakeGateway((url) => {
      if (url.startsWith("https://cdn.example/")) return new Response(PNG);
      return refuse ? Response.json({ error: { message: "Insufficient credits" } }, { status: 402 }) : Response.json({ data: [{ url: "https://cdn.example/a.png" }] });
    });
    const tool = createGenerateImageTool(deps(gateway.fetch));
    const ok = await tool.execute("t1", { prompt: "fox", model: "grok-imagine-image" }, undefined, undefined, undefined as never);
    expect(mediaOf(ok)[0]?.path).toBe("generated/fox.png");
    expect(mediaOf(ok)[0]?.model).toBe("grok-imagine-image");
    refuse = true;
    const failed = await tool.execute("t2", { prompt: "fox" }, undefined, undefined, undefined as never);
    expect(failed.isError).toBe(true);
    expect(text(failed)).toBe("The gateway refused the request (402): Insufficient credits");
    expect(mediaOf(failed)).toEqual([]);
  });
});

describe("edit_image", () => {
  it("uploads the workspace picture and saves the edit beside the original's name", async () => {
    await writeFile(join(cwd, "logo.png"), PNG);
    const gateway = fakeGateway(() => Response.json({ data: [{ b64_json: Buffer.from(PNG).toString("base64") }] }));
    const result = await createEditImageTool(deps(gateway.fetch)).execute("t", { path: "logo.png", prompt: "make it blue" }, undefined, undefined, undefined as never);
    expect(gateway.calls[0]).toEqual({ url: "https://api.example/v1/images/edits", body: { model: "gpt-image-2", prompt: "make it blue", image: `blob:${PNG.length}` } });
    expect(mediaOf(result)[0]?.path).toBe("generated/logo-edited.png");
  });

  it("refuses a file outside the working directory or not a picture", async () => {
    const tool = createEditImageTool(deps(fakeGateway(() => new Response()).fetch));
    expect(text(await tool.execute("t", { path: "../x.png", prompt: "p" }, undefined, undefined, undefined as never))).toMatch(/outside the working directory/);
    await writeFile(join(cwd, "a.txt"), "hello");
    expect(text(await tool.execute("t", { path: "a.txt", prompt: "p" }, undefined, undefined, undefined as never))).toMatch(/not a PNG, JPEG or WebP/);
  });
});

describe("speak", () => {
  it("synthesizes speech and saves the clip", async () => {
    const gateway = fakeGateway(() => new Response(MP3, { headers: { "content-type": "audio/mpeg" } }));
    const result = await createSpeakTool(deps(gateway.fetch)).execute("t", { text: "Hello there", voice: "nova" }, undefined, undefined, undefined as never);
    expect(gateway.calls[0]).toEqual({ url: "https://api.example/v1/audio/speech", body: { model: "tts-1", input: "Hello there", voice: "nova", response_format: "mp3" } });
    expect(mediaOf(result)).toEqual([{ kind: "audio", path: "generated/hello-there.mp3", mimeType: "audio/mpeg", bytes: MP3.length, model: "tts-1", voice: "nova" }]);
  });

  it("refuses text that is not audio back", async () => {
    const gateway = fakeGateway(() => new Response("{}", { headers: { "content-type": "application/json" } }));
    const result = await createSpeakTool(deps(gateway.fetch)).execute("t", { text: "Hi" }, undefined, undefined, undefined as never);
    expect(result.isError).toBe(true);
  });
});

describe("transcribe", () => {
  it("uploads the audio, saves the transcript and returns its text", async () => {
    await writeFile(join(cwd, "memo.mp3"), MP3);
    const gateway = fakeGateway(() => Response.json({ text: "Buy milk." }));
    const result = await createTranscribeTool(deps(gateway.fetch)).execute("t", { path: "memo.mp3", language: "EN" }, undefined, undefined, undefined as never);
    expect(gateway.calls[0]).toEqual({ url: "https://api.example/v1/audio/transcriptions", body: { model: "whisper-1", file: `blob:${MP3.length}`, response_format: "json", language: "en" } });
    expect(mediaOf(result)).toEqual([{ kind: "transcript", path: "generated/memo-transcript.txt", mimeType: "text/plain", bytes: 10, model: "whisper-1", text: "Buy milk." }]);
    expect(text(result)).toContain("Buy milk.");
    expect(await readFile(join(cwd, "generated/memo-transcript.txt"), "utf8")).toBe("Buy milk.\n");
  });
});
