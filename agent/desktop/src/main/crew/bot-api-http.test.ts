import { mkdtemp, readFile, rm } from "node:fs/promises";
import { createServer, type Server } from "node:http";
import type { AddressInfo } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import type { CrewFeatureContext } from "../crew-features/types.js";
import { BotApiDoor, MAX_BODY_BYTES, parseGet, parsePost, SEND_RATE, type BotApiDoorDeps } from "./bot-api-http.js";
import { BotApiStore, BOT_API_KEY_PREFIX, REFUSED_BURST_MS } from "./bot-api-store.js";

function fileContext(dir: string): CrewFeatureContext {
  return {
    id: "botapi", dataDir: dir,
    readJson: async (name, fallback) => { try { return JSON.parse(await readFile(join(dir, name), "utf8")); } catch { return fallback; } },
    writeJson: async (name, value) => { const { writeFile } = await import("node:fs/promises"); await writeFile(join(dir, name), JSON.stringify(value)); },
  } as CrewFeatureContext;
}

const BOT = "11111111-1111-4111-8111-111111111111";
let dir: string;
let server: Server | undefined;
let base: string;
let store: BotApiStore;
let key: string;
let posted: unknown[];

async function listen(deps: Partial<BotApiDoorDeps> = {}) {
  const door = new BotApiDoor({ store, takesCalls: (id) => id === BOT && store.settings(id)?.enabled === true,
    post: async (_bot, input) => { posted.push(input); return { status: 200, body: { reply: "hi", thread: "t1" }, message: "run-1" }; },
    get: async () => ({ status: 200, body: { messages: [] } }), ...deps });
  server = createServer((request, response) => void door.handle(request, response));
  await new Promise<void>((resolve) => server!.listen(0, "127.0.0.1", resolve));
  base = `http://127.0.0.1:${(server!.address() as AddressInfo).port}/hooks/api/bots/${BOT}/messages`;
}
const call = (init: RequestInit & { url?: string } = {}) => fetch(init.url ?? base, { method: "POST", headers: { authorization: `Bearer ${key}`, "content-type": "application/json" }, body: JSON.stringify({ text: "Hello" }), ...init });

beforeEach(async () => {
  dir = await mkdtemp(join(tmpdir(), "botapi-"));
  store = new BotApiStore(fileContext(dir));
  key = (await store.setEnabled(BOT, true))!;
  posted = [];
});
afterEach(async () => {
  if (server) { server.closeAllConnections(); await new Promise<void>((resolve) => server!.close(() => resolve())); }
  server = undefined;
  await rm(dir, { recursive: true, force: true });
});

describe("BotApiDoor when the API is off (GP-41)", () => {
  it("answers 403 for a bot that exists with its API off, and 404 for one that does not", async () => {
    await listen({ exists: (id) => id === BOT });
    await store.setEnabled(BOT, false);
    const off = await call();
    expect(off.status).toBe(403);
    expect(((await off.json()) as { error: string }).error).toBe("The Bot API is off for this bot.");
    const unknown = await call({ url: base.replace(BOT, "nobody-here") });
    expect(unknown.status).toBe(404);
  });
});

describe("BotApiStore", () => {
  it("keeps only a hash, accepts the current key and refuses old ones", async () => {
    expect(key.startsWith(BOT_API_KEY_PREFIX)).toBe(true);
    const saved = await readFile(join(dir, "botapi.json"), "utf8");
    expect(saved).not.toContain(key);
    expect(store.matches(BOT, key)).toBe(true);
    const next = await store.replaceKey(BOT);
    expect(store.matches(BOT, key)).toBe(false);
    expect(store.matches(BOT, next)).toBe(true);
    await store.setEnabled(BOT, false);
    expect(store.matches(BOT, next)).toBe(false);
  });

  it("a new key turns acts-as-you off", async () => {
    await store.setActsAsYou(BOT, true);
    await store.replaceKey(BOT);
    expect(store.settings(BOT)?.actsAsYou).toBe(false);
  });

  it("rolls refused calls of one status within a burst into one line", () => {
    let now = 1_000;
    const rolled = new BotApiStore(fileContext(dir), () => now);
    rolled.log(BOT, { status: 401, bytes: 10 });
    now += 1000;
    rolled.log(BOT, { status: 401, bytes: 12 });
    now += REFUSED_BURST_MS + 1;
    rolled.log(BOT, { status: 401, bytes: 12 });
    expect(rolled.calls(BOT).map((entry) => entry.repeats ?? 1)).toEqual([2, 1]);
  });
});

describe("parsing", () => {
  it("reads JSON and plain text", () => {
    expect(parsePost("application/json", Buffer.from('{"text":"hi","thread":"abc","wait":2}'))).toEqual({ text: "hi", thread: "abc", waitMs: 2000 });
    expect(parsePost("text/plain", Buffer.from("hello"))).toEqual({ text: "hello", waitMs: 50_000 });
    expect(parsePost("application/json", Buffer.from("{"))).toHaveProperty("error");
    expect(parsePost("application/json", Buffer.from('{"message":"hi"}'))).toHaveProperty("error");
    expect(parsePost("application/json", Buffer.from('{"text":"hi","wait":301}'))).toHaveProperty("error");
    expect(parsePost("text/plain", Buffer.from("x".repeat(20_001)))).toHaveProperty("error");
  });
  it("reads GET ids", () => {
    expect(parseGet(new URLSearchParams("thread=t1"))).toEqual({ thread: "t1" });
    expect(parseGet(new URLSearchParams("thread=t1&message_id=m1&attachment_index=0"))).toEqual({ thread: "t1", message: "m1", attachment: 0 });
    expect(parseGet(new URLSearchParams("thread=../x"))).toHaveProperty("error");
  });
});

describe("BotApiDoor", () => {
  it("answers each refusal with its status and logs calls without bodies", async () => {
    await listen();
    expect((await call()).status).toBe(200);
    expect(posted).toEqual([{ text: "Hello", waitMs: 50_000 }]);
    expect((await call({ headers: { authorization: "Bearer xcb_wrong", "content-type": "application/json" } })).status).toBe(401);
    expect((await call({ url: base.replace(BOT, "22222222-2222-4222-8222-222222222222") })).status).toBe(404);
    expect((await call({ url: base.replace("/messages", "/other") })).status).toBe(404);
    const put = await call({ method: "PUT" });
    expect(put.status).toBe(405);
    expect(put.headers.get("allow")).toBe("POST, GET");
    expect((await call({ headers: { authorization: `Bearer ${key}`, "content-type": "application/xml" } })).status).toBe(415);
    expect((await call({ body: "{nope" })).status).toBe(400);
    expect((await call({ body: JSON.stringify({ text: "x".repeat(MAX_BODY_BYTES) }) })).status).toBe(413);
    expect((await call({ headers: { authorization: `Bearer ${key}`, "content-type": "application/json", origin: "https://example.test" } })).status).toBe(403);
    const lines = store.calls(BOT).filter((entry) => !entry.change);
    expect(lines.map((entry) => entry.status)).toEqual([200, 401, 415, 400, 413]);
    expect(lines[0]).toMatchObject({ message: "run-1", bytes: 16 });
    expect(JSON.stringify(store.calls(BOT))).not.toContain("Hello");
    expect(JSON.stringify(store.calls(BOT))).not.toContain(key);
  });

  it("limits messages per key per minute", async () => {
    await listen();
    for (let index = 0; index < SEND_RATE; index += 1) expect((await call()).status).toBe(200);
    const refused = await call();
    expect(refused.status).toBe(429);
    expect(Number(refused.headers.get("retry-after"))).toBeGreaterThan(0);
  });

  it("serves a file answer with no-store and nosniff", async () => {
    await listen({ get: async () => ({ status: 200, file: Buffer.from("png"), mimeType: "image/png", name: "a.png" }) });
    const response = await fetch(`${base}?thread=t&message_id=m&attachment_index=0`, { headers: { authorization: `Bearer ${key}` } });
    expect(response.status).toBe(200);
    expect(response.headers.get("cache-control")).toBe("no-store");
    expect(response.headers.get("x-content-type-options")).toBe("nosniff");
    expect(await response.text()).toBe("png");
  });
});
