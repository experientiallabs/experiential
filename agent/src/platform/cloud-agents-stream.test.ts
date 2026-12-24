import { readdirSync, readFileSync } from "node:fs";
import { createServer, type IncomingMessage, type Server, type ServerResponse } from "node:http";
import type { AddressInfo } from "node:net";
import { fileURLToPath } from "node:url";
import { afterEach, describe, expect, it } from "vitest";
import { parseSse, streamRunEvents } from "./cloud-agents-stream.js";
import { CloudAgentsError, parseRunEvent, type CloudRunEvent } from "./cloud-agents-types.js";

const FIXTURES = fileURLToPath(new URL("../testing/fixtures/cloud-agents/", import.meta.url));
const sseFiles = readdirSync(FIXTURES).filter((name) => name.endsWith(".sse")).sort();
const fixture = (name: string) => readFileSync(`${FIXTURES}${name}`, "utf8");
const fullTurnEvents = JSON.parse(fixture("full-turn.events.json")) as Record<string, unknown>[];

function parseAll(chunks: string[]) {
  const parser = parseSse();
  const messages = chunks.flatMap((chunk) => parser.push(chunk));
  return { messages, retryMs: parser.retryMs };
}

/** Splits text into chunks at pseudo-random positions (deterministic per seed). */
function randomChunks(text: string, seed: number): string[] {
  const chunks: string[] = [];
  let state = seed;
  let at = 0;
  while (at < text.length) {
    state = (state * 1103515245 + 12345) % 2147483648;
    const size = 1 + (state % 23);
    chunks.push(text.slice(at, at + size));
    at += size;
  }
  return chunks;
}

describe("parseSse", () => {
  it.each(sseFiles)("parses %s into id-tagged frames and reads retry", (name) => {
    const text = fixture(name);
    const { messages, retryMs } = parseAll([text]);
    const ids = text.split("\n").filter((line) => line.startsWith("id: ")).map((line) => line.slice(4));
    expect(retryMs).toBe(1000);
    expect(messages.map((message) => message.id)).toEqual(ids);
    expect(messages.every((message) => message.event === null)).toBe(true);
    // The leading `:` comment line never becomes data.
    expect(messages.every((message) => !message.data.startsWith(" "))).toBe(true);
    for (const [index, message] of messages.entries()) expect(JSON.parse(message.data).seq).toBe(index + 1);
  });

  it.each(sseFiles)("gives the same frames for %s whatever the chunk boundaries and line endings", (name) => {
    const text = fixture(name);
    const whole = parseAll([text]).messages;
    for (const variant of [text, text.replace(/\n/g, "\r\n"), text.replace(/\n/g, "\r")]) {
      expect(parseAll([...variant]).messages).toEqual(whole);
      for (const seed of [1, 7, 42, 1234]) expect(parseAll(randomChunks(variant, seed)).messages).toEqual(whole);
      // Every two-chunk split, including inside a CRLF pair and mid-line.
      for (let at = 0; at <= variant.length; at += 1) expect(parseAll([variant.slice(0, at), variant.slice(at)]).messages).toEqual(whole);
    }
  });

  it("joins multi-line data and keeps a CRLF split across chunks as one line break", () => {
    const text = "data: a\r\ndata: b\r\n\r\n";
    for (let at = 0; at <= text.length; at += 1) {
      expect(parseAll([text.slice(0, at), text.slice(at)]).messages).toEqual([{ id: null, event: null, data: "a\nb" }]);
    }
  });

  it("ignores ping comments, keeps the last id, and reads the event field", () => {
    const { messages } = parseAll([": ping\n\nid: 4\nevent: x\ndata: {}\n\n: ping\n\ndata: {}\n\n"]);
    expect(messages).toEqual([{ id: "4", event: "x", data: "{}" }, { id: "4", event: null, data: "{}" }]);
  });

  it("leaves a partial frame for the next chunk", () => {
    const parser = parseSse();
    expect(parser.push("id: 1\ndata: {\"a\"")).toEqual([]);
    expect(parser.push(":1}\n\n")).toEqual([{ id: "1", event: null, data: "{\"a\":1}" }]);
  });
});

describe("parseRunEvent on the recorded fixtures", () => {
  it.each(sseFiles)("%s holds only known kinds", (name) => {
    const events = parseAll([fixture(name)]).messages.map((message) => parseRunEvent(JSON.parse(message.data)));
    expect(events.length).toBeGreaterThan(0);
    for (const event of events) {
      expect(event).not.toBeNull();
      expect(event?.type).not.toBe("unsupported");
    }
    expect(events.at(-1)?.type).toBe("run_end");
  });

  it("full-turn.sse equals full-turn.events.json", () => {
    const fromSse = parseAll([fixture("full-turn.sse")]).messages.map((message) => parseRunEvent(JSON.parse(message.data)));
    expect(fromSse).toEqual(fullTurnEvents.map(parseRunEvent));
    expect(fromSse).toEqual(fullTurnEvents);
  });

  it("turns an unknown kind or a known kind with wrong fields into unsupported", () => {
    expect(parseRunEvent({ seq: 1, ts: 2, type: "hologram", beam: true })).toEqual({ seq: 1, ts: 2, type: "unsupported", kind: "hologram" });
    expect(parseRunEvent({ seq: 3, ts: 4, type: "text", delta: 5 })).toEqual({ seq: 3, ts: 4, type: "unsupported", kind: "text" });
    expect(parseRunEvent({ seq: 5, ts: 6, type: "run_end", status: "exploded", turns: 1, durationMs: 1 })).toEqual({ seq: 5, ts: 6, type: "unsupported", kind: "run_end" });
    expect(parseRunEvent({ seq: 7, ts: 8, type: "tool_start", id: "t", name: "bash", args: "echo" })?.type).toBe("unsupported");
  });

  it("is null for something that is not an event", () => {
    expect(parseRunEvent({ type: "text", delta: "x" })).toBeNull();
    expect(parseRunEvent("ping")).toBeNull();
    expect(parseRunEvent({ seq: "1", ts: 1, type: "text", delta: "x" })).toBeNull();
  });
});

type Handler = (request: IncomingMessage, response: ServerResponse, url: URL) => void;
let server: Server | undefined;

async function serve(handler: Handler): Promise<string> {
  server = createServer((request, response) => handler(request, response, new URL(request.url ?? "/", "http://local")));
  await new Promise<void>((resolve) => server!.listen(0, "127.0.0.1", resolve));
  return `http://127.0.0.1:${(server.address() as AddressInfo).port}/events`;
}

afterEach(async () => {
  server?.closeAllConnections();
  await new Promise<void>((resolve) => (server ? server.close(() => resolve()) : resolve()));
  server = undefined;
});

const fullTurnFrames = fixture("full-turn.sse").split("\n\n").filter((block) => block.startsWith("id: "));
const sseHead = (response: ServerResponse) => {
  response.writeHead(200, { "content-type": "text/event-stream" });
  response.write("retry: 1000\n\n");
};

describe("streamRunEvents", () => {
  it("resumes a mid-turn disconnect with ?after and Last-Event-ID, losing and repeating nothing", async () => {
    const seen: { after: string | null; lastEventId: string | undefined }[] = [];
    const url = await serve((request, response, url) => {
      const after = Number(url.searchParams.get("after") ?? request.headers["last-event-id"] ?? 0);
      seen.push({ after: url.searchParams.get("after"), lastEventId: request.headers["last-event-id"] as string | undefined });
      sseHead(response);
      // The first connection sends 1..3 and closes without run_end; a reconnect replays from `after`.
      const frames = fullTurnFrames.filter((_, index) => index + 1 > after && (seen.length > 1 || index < 3));
      response.end(frames.map((frame) => `${frame}\n\n`).join(""));
    });
    const events: CloudRunEvent[] = [];
    const reconnects: [number, number][] = [];
    await streamRunEvents({ url, headers: {}, onEvent: (event) => events.push(event), onReconnect: (after, attempt) => reconnects.push([after, attempt]), backoffMs: 1 });
    expect(events.map((event) => event.seq)).toEqual([1, 2, 3, 4, 5, 6, 7]);
    expect(events).toEqual(fullTurnEvents);
    expect(seen).toEqual([{ after: null, lastEventId: undefined }, { after: "3", lastEventId: "3" }]);
    expect(reconnects).toEqual([[3, 1]]);
  });

  it("drops a replayed event at or below the last seq", async () => {
    let connections = 0;
    const url = await serve((_request, response) => {
      connections += 1;
      sseHead(response);
      // The second connection ignores `after` and replays everything.
      response.end(fullTurnFrames.slice(0, connections === 1 ? 2 : 7).map((frame) => `${frame}\n\n`).join(""));
    });
    const events: CloudRunEvent[] = [];
    await streamRunEvents({ url, headers: {}, onEvent: (event) => events.push(event), backoffMs: 1 });
    expect(events.map((event) => event.seq)).toEqual([1, 2, 3, 4, 5, 6, 7]);
  });

  it("rejects a 404 run_not_found at once, without retrying", async () => {
    let connections = 0;
    const url = await serve((_request, response) => {
      connections += 1;
      response.writeHead(404, { "content-type": "application/json" });
      response.end(JSON.stringify({ error: "No such run.", code: "run_not_found" }));
    });
    const refusal = (status: number, raw: string) => new CloudAgentsError((JSON.parse(raw) as { error: string }).error, status, (JSON.parse(raw) as { code: string }).code);
    const error = await streamRunEvents({ url, headers: {}, onEvent: () => {}, refusal, backoffMs: 1 }).catch((caught: unknown) => caught);
    expect(error).toBeInstanceOf(CloudAgentsError);
    expect(error).toMatchObject({ status: 404, code: "run_not_found" });
    expect(connections).toBe(1);
  });

  it("retries a 503 with backoff and then streams", async () => {
    const times: number[] = [];
    const url = await serve((_request, response) => {
      times.push(Date.now());
      if (times.length <= 2) { response.writeHead(503); response.end("busy"); return; }
      sseHead(response);
      response.end(fullTurnFrames.map((frame) => `${frame}\n\n`).join(""));
    });
    const events: CloudRunEvent[] = [];
    const reconnects: number[] = [];
    await streamRunEvents({ url, headers: {}, onEvent: (event) => events.push(event), onReconnect: (_after, attempt) => reconnects.push(attempt), backoffMs: 20 });
    expect(events.map((event) => event.seq)).toEqual([1, 2, 3, 4, 5, 6, 7]);
    expect(times).toHaveLength(3);
    expect(reconnects).toEqual([1, 2]);
    // Backoff doubles: about 20 ms, then about 40 ms.
    expect(times[1]! - times[0]!).toBeGreaterThanOrEqual(15);
    expect(times[2]! - times[1]!).toBeGreaterThanOrEqual(35);
  });

  it("gives up after maxFailures consecutive 503s", async () => {
    const url = await serve((_request, response) => { response.writeHead(503); response.end(); });
    const error = await streamRunEvents({ url, headers: {}, onEvent: () => {}, backoffMs: 1, maxFailures: 3 }).catch((caught: unknown) => caught);
    expect(error).toMatchObject({ status: 503 });
  });

  it("rejects with code cancelled when aborted mid-stream", async () => {
    const url = await serve((_request, response) => {
      sseHead(response);
      response.write(`${fullTurnFrames[0]}\n\n`);
    });
    const controller = new AbortController();
    const events: CloudRunEvent[] = [];
    const done = streamRunEvents({ url, headers: {}, signal: controller.signal, onEvent: (event) => { events.push(event); controller.abort(); } });
    await expect(done).rejects.toMatchObject({ code: "cancelled", status: 0 });
    expect(events.map((event) => event.seq)).toEqual([1]);
  });

  it("rejects with code cancelled when aborted before connecting", async () => {
    const url = await serve((_request, response) => { response.end(); });
    const controller = new AbortController();
    controller.abort();
    await expect(streamRunEvents({ url, headers: {}, signal: controller.signal, onEvent: () => {} })).rejects.toMatchObject({ code: "cancelled" });
  });
});
