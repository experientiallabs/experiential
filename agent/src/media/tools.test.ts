import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import type { GatewayConfig } from "../gateway/config.js";
import { LISTING } from "./catalog.test.js";
import { MediaCatalog } from "./catalog.js";
import { MP3, PNG } from "./files.test.js";
import { encodePng, gradient } from "./png.test.js";
import { localMediaFileOperations } from "./files.js";
import { MediaGateway } from "./gateway.js";
import { createEditImageTool, createGenerateImageTool, createSpeakTool, createTranscribeTool, type MediaToolDeps, type MediaToolDetails } from "./tools.js";

const hosted: GatewayConfig = { kind: "hosted", baseUrl: "https://api.example/v1", apiKey: "xpl_k" };

type Call = { url: string; body: unknown };

/** A form's fields (a blob as `blob:<size>`), a repeated field as a list. */
function formFields(form: FormData): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  for (const [key, value] of form.entries()) {
    const shown = typeof value === "string" ? value : `blob:${(value as Blob).size}`;
    out[key] = key in out ? [...[out[key]].flat(), shown] : shown;
  }
  return out;
}

/** A gateway that answers the listing and one media route. */
function fakeGateway(route: (url: string, init: RequestInit) => Response) {
  const calls: Call[] = [];
  const fetch = (async (url: string, init: RequestInit = {}) => {
    if (url.endsWith("/api/v1/models")) return Response.json(LISTING);
    const body = typeof init.body === "string" ? JSON.parse(init.body) : init.body instanceof FormData ? formFields(init.body) : undefined;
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

function deps(fetch: typeof globalThis.fetch, defaults?: MediaToolDeps["defaults"]): MediaToolDeps {
  return { catalog: new MediaCatalog(hosted, { fetch }), gateway: new MediaGateway(hosted, { fetch }), files: localMediaFileOperations, cwd, fetch, defaults };
}

const b64 = (bytes: Uint8Array) => Response.json({ data: [{ b64_json: Buffer.from(bytes).toString("base64") }] });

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

describe("generate_image options", () => {
  it("sends quality and aspect to GPT image models only, with the host's default quality", async () => {
    const gateway = fakeGateway(() => b64(PNG));
    const tool = createGenerateImageTool(deps(gateway.fetch, { imageQuality: "low" }));
    await tool.execute("t", { prompt: "fox", aspect: "9:16" }, undefined, undefined, undefined as never);
    expect(gateway.calls[0]!.body).toEqual({ model: "gpt-image-2", prompt: "fox", n: 1, size: "1024x1536", quality: "low" });
    await tool.execute("t", { prompt: "fox", aspect: "9:16", size: "1024x1024", quality: "auto" }, undefined, undefined, undefined as never);
    expect(gateway.calls[1]!.body).toEqual({ model: "gpt-image-2", prompt: "fox", n: 1, size: "1024x1024" });
    const other = await tool.execute("t", { prompt: "fox", model: "grok-imagine-image", quality: "high" }, undefined, undefined, undefined as never);
    expect(gateway.calls[2]!.body).toEqual({ model: "grok-imagine-image", prompt: "fox", n: 1, size: "1024x1024" });
    expect(text(other)).toMatch(/takes no quality setting/);
  });

  it("sends references as image[] parts to the edits surface, refusing a bad one before any call", async () => {
    await writeFile(join(cwd, "a.png"), PNG);
    await writeFile(join(cwd, "b.png"), PNG);
    await writeFile(join(cwd, "notes.txt"), "hi");
    const gateway = fakeGateway(() => b64(PNG));
    const tool = createGenerateImageTool(deps(gateway.fetch, { image: "grok-imagine-image" }));
    const bad = await tool.execute("t", { prompt: "fox", references: ["a.png", "notes.txt"] }, undefined, undefined, undefined as never);
    expect(text(bad)).toMatch(/notes.txt is not a PNG, JPEG or WebP/);
    expect(text(await tool.execute("t", { prompt: "fox", references: ["../x.png"] }, undefined, undefined, undefined as never))).toMatch(/outside the working directory/);
    expect(text(await tool.execute("t", { prompt: "fox", references: ["a.png", "a.png", "a.png", "a.png", "a.png"] }, undefined, undefined, undefined as never))).toMatch(/1 to 4 pictures/);
    expect(gateway.calls).toEqual([]);
    const ok = await tool.execute("t", { prompt: "fox", references: ["a.png", "b.png"] }, undefined, undefined, undefined as never);
    expect(gateway.calls[0]).toEqual({
      url: "https://api.example/v1/images/edits",
      body: { model: "grok-imagine-image", prompt: "fox", n: "1", size: "1024x1024", "image[]": [`blob:${PNG.length}`, `blob:${PNG.length}`] }
    });
    expect(mediaOf(ok)[0]?.path).toBe("generated/fox.png");
  });

  it("turns one PNG sprite sheet into a looping GIF", async () => {
    const sheet = encodePng(30, 20, gradient(30, 20));
    const gateway = fakeGateway(() => b64(sheet));
    const result = await createGenerateImageTool(deps(gateway.fetch)).execute("t", { prompt: "a bouncing ball", format: "gif", frameDurationMs: 80 }, undefined, undefined, undefined as never);
    expect(result.isError).toBeUndefined();
    const body = gateway.calls[0]!.body as Record<string, unknown>;
    expect(body).toMatchObject({ model: "gpt-image-2", n: 1, size: "1536x1024", output_format: "png" });
    expect(body.prompt).toMatch(/grid of 3 columns by 2 rows.*a bouncing ball/s);
    const [item] = mediaOf(result);
    expect(item).toMatchObject({ kind: "image", path: "generated/bouncing-ball.gif", mimeType: "image/gif", frames: 6, size: "10x10" });
    const gif = new Uint8Array(await readFile(join(cwd, "generated/bouncing-ball.gif")));
    expect(Buffer.from(gif.subarray(0, 6)).toString()).toBe("GIF89a");
    expect(text(result)).toMatch(/the 6-frame GIF/);
    expect(text(await createGenerateImageTool(deps(gateway.fetch)).execute("t", { prompt: "x", format: "gif", frames: 40 }, undefined, undefined, undefined as never))).toMatch(/frames must be from 2 to 16/);
  });

  it("refuses a GIF sheet that is not an 8-bit RGB PNG", async () => {
    const gateway = fakeGateway(() => b64(encodePng(4, 4, gradient(4, 4), { bitDepth: 16 })));
    const result = await createGenerateImageTool(deps(gateway.fetch)).execute("t", { prompt: "x", format: "gif" }, undefined, undefined, undefined as never);
    expect(result.isError).toBe(true);
    expect(text(result)).toMatch(/sprite sheet could not be read.*only 8-bit RGB or RGBA/);
  });

  it("saves a working file where save_as names, refusing a taken name or a wrong extension first", async () => {
    await writeFile(join(cwd, "taken.png"), PNG);
    const gateway = fakeGateway(() => b64(PNG));
    const tool = createGenerateImageTool(deps(gateway.fetch));
    expect(text(await tool.execute("t", { prompt: "x", save_as: "taken.png" }, undefined, undefined, undefined as never))).toMatch(/already exists/);
    expect(text(await tool.execute("t", { prompt: "x", save_as: "x.gif" }, undefined, undefined, undefined as never))).toMatch(/must end in .png, .jpg, .jpeg, .webp/);
    expect(text(await tool.execute("t", { prompt: "x", save_as: "y.png", n: 2 }, undefined, undefined, undefined as never))).toMatch(/save_as names one file/);
    expect(gateway.calls).toEqual([]);
    const result = await tool.execute("t", { prompt: "x", save_as: "steps/base.png" }, undefined, undefined, undefined as never);
    expect(gateway.calls[0]!.body).toMatchObject({ output_format: "png" });
    expect(mediaOf(result)[0]).toMatchObject({ path: "steps/base.png", working: true });
    expect(text(result)).toMatch(/as a working file at steps\/base.png/);
  });

  it("refuses pictures in a run no person started", async () => {
    const gateway = fakeGateway(() => b64(PNG));
    const automated = deps(gateway.fetch, { automated: true });
    expect(text(await createGenerateImageTool(automated).execute("t", { prompt: "x" }, undefined, undefined, undefined as never))).toBe("Images are made only in chats a person started.");
    await writeFile(join(cwd, "a.png"), PNG);
    expect(text(await createEditImageTool(automated).execute("t", { path: "a.png", prompt: "x" }, undefined, undefined, undefined as never))).toBe("Images are made only in chats a person started.");
    expect(gateway.calls).toEqual([]);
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

describe("edit_image markup", () => {
  it("sends a same-size transparent PNG as the mask and refuses others", async () => {
    await writeFile(join(cwd, "photo.png"), encodePng(8, 6, gradient(8, 6)));
    await writeFile(join(cwd, "mask.png"), encodePng(8, 6, gradient(8, 6, 0)));
    await writeFile(join(cwd, "small.png"), encodePng(4, 4, gradient(4, 4, 0)));
    await writeFile(join(cwd, "opaque.png"), encodePng(8, 6, gradient(8, 6), { alpha: false }));
    const gateway = fakeGateway(() => b64(PNG));
    const tool = createEditImageTool(deps(gateway.fetch));
    expect(text(await tool.execute("t", { path: "photo.png", prompt: "p", markup: "small.png" }, undefined, undefined, undefined as never))).toMatch(/must be the picture's size \(8x6\); small.png is 4x4/);
    expect(text(await tool.execute("t", { path: "photo.png", prompt: "p", markup: "opaque.png" }, undefined, undefined, undefined as never))).toMatch(/has no transparency/);
    expect(gateway.calls).toEqual([]);
    const result = await tool.execute("t", { path: "photo.png", prompt: "p", markup: "mask.png", save_as: "photo-2.png" }, undefined, undefined, undefined as never);
    expect(gateway.calls[0]!.body).toMatchObject({ mask: expect.stringMatching(/^blob:/), output_format: "png" });
    expect(mediaOf(result)[0]).toMatchObject({ path: "photo-2.png", working: true });
  });
});

describe("speak", () => {
  it("synthesizes speech and saves the clip", async () => {
    const gateway = fakeGateway(() => new Response(MP3, { headers: { "content-type": "audio/mpeg" } }));
    const result = await createSpeakTool(deps(gateway.fetch)).execute("t", { text: "Hello there", voice: "nova" }, undefined, undefined, undefined as never);
    expect(gateway.calls[0]).toEqual({ url: "https://api.example/v1/audio/speech", body: { model: "tts-1", input: "Hello there", voice: "nova", response_format: "mp3" } });
    expect(mediaOf(result)).toEqual([{ kind: "audio", path: "generated/hello-there.mp3", mimeType: "audio/mpeg", bytes: MP3.length, model: "tts-1", voice: "nova" }]);
  });

  it("saves a WAV working file when save_as names one", async () => {
    const wav = new Uint8Array([...new TextEncoder().encode("RIFF"), 0, 0, 0, 0, ...new TextEncoder().encode("WAVE")]);
    const gateway = fakeGateway(() => new Response(wav));
    const result = await createSpeakTool(deps(gateway.fetch)).execute("t", { text: "Hi", save_as: "voice/hi.wav" }, undefined, undefined, undefined as never);
    expect(gateway.calls[0]!.body).toMatchObject({ response_format: "wav" });
    expect(mediaOf(result)[0]).toMatchObject({ kind: "audio", path: "voice/hi.wav", mimeType: "audio/wav", working: true });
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

describe("per-reply limits", () => {
  it("refuses a picture past the reply's limit before any call, counting edits too", async () => {
    const gateway = fakeGateway(() => b64(PNG));
    const shared = { ...deps(gateway.fetch, { imagesPerReply: 2 }), made: { images: 0, clips: 0 } };
    const generate = createGenerateImageTool(shared), edit = createEditImageTool(shared);
    expect((await generate.execute("1", { prompt: "a red ball" }, undefined, undefined, undefined as never)).isError).toBeUndefined();
    const two = await generate.execute("2", { prompt: "two more", n: 2 }, undefined, undefined, undefined as never);
    expect(two.isError).toBe(true);
    expect(text(two)).toContain("at most 2 pictures");
    await writeFile(join(cwd, "ball.png"), PNG);
    expect((await edit.execute("3", { path: "ball.png", prompt: "make it blue" }, undefined, undefined, undefined as never)).isError).toBeUndefined();
    const third = await generate.execute("4", { prompt: "one more" }, undefined, undefined, undefined as never);
    expect(text(third)).toContain("2 are made already");
    expect(gateway.calls).toHaveLength(2);
  });
});

describe("backup image model", () => {
  it("makes the picture with the backup model when the default fails, but not when the agent named a model", async () => {
    const gateway = fakeGateway((_url, init) => {
      const body = JSON.parse(String(init.body)) as { model: string };
      return body.model === "grok-imagine-image" ? b64(PNG) : Response.json({ error: { message: "upstream down" } }, { status: 502 });
    });
    const tool = createGenerateImageTool(deps(gateway.fetch, { image: "gpt-image-2", imageBackup: "grok-imagine-image" }));
    const made = await tool.execute("1", { prompt: "a lighthouse" }, undefined, undefined, undefined as never);
    expect(made.isError).toBeUndefined();
    expect(text(made)).toContain("gpt-image-2 could not make it, so the backup image model grok-imagine-image did.");
    expect(gateway.calls.map((call) => (call.body as { model: string }).model)).toEqual(["gpt-image-2", "grok-imagine-image"]);
    const named = await tool.execute("2", { prompt: "a lighthouse", model: "gpt-image-2" }, undefined, undefined, undefined as never);
    expect(named.isError).toBe(true);
    expect(gateway.calls).toHaveLength(3);
  });
});
