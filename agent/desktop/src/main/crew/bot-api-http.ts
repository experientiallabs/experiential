import type { IncomingMessage, ServerResponse } from "node:http";
import type { BotApiStore } from "./bot-api-store.js";

/** What the door answers: a JSON body, or a file's bytes. */
export type DoorAnswer = JsonAnswer | { status: 200; file: Buffer; mimeType: string; name: string };
/** A JSON answer. `message` and `asYou` go to the call log, not to the caller. */
export interface JsonAnswer { status: number; body: Record<string, unknown>; headers?: Record<string, string>; message?: string; asYou?: boolean }

export interface PostInput { text: string; thread?: string; waitMs: number }
export interface GetInput { thread?: string; message?: string; attachment?: number }

/** The parts of the Bot API behind the door: sending, reading and the bots that take calls. */
export interface BotApiDoorDeps {
  store: BotApiStore;
  /** A bot exists and has its API on. */
  takesCalls(botId: string): boolean;
  /** GP-41: a bot exists here (its API may be off); absent, every unknown bot reads as not found. */
  exists?(botId: string): boolean;
  post(botId: string, input: PostInput, signal: AbortSignal): Promise<DoorAnswer>;
  get(botId: string, input: GetInput): Promise<DoorAnswer>;
  now?: () => number;
}

export const PATH = /^\/hooks\/api\/bots\/([A-Za-z0-9-]{1,64})\/messages$/;
/** Largest request body: the message plus JSON around it. */
export const MAX_BODY_BYTES = 256 * 1024;
export const MAX_TEXT = 20_000;
export const DEFAULT_WAIT_S = 50;
export const MAX_WAIT_S = 300;
/** Messages a key may send per minute, and reads (polls, attachments). */
export const SEND_RATE = 10;
export const READ_RATE = 120;
const MINUTE = 60_000;

const json = (status: number, body: Record<string, unknown>, headers?: Record<string, string>): DoorAnswer => ({ status, body, ...(headers ? { headers } : {}) });
const problem = (status: number, error: string, headers?: Record<string, string>) => json(status, { error }, headers);

/** Reads a body of at most `limit` bytes; `null` when it is larger. */
async function readBody(request: IncomingMessage, limit: number): Promise<Buffer | null> {
  const declared = Number(request.headers["content-length"]);
  if (Number.isFinite(declared) && declared > limit) return null;
  const chunks: Buffer[] = [];
  let size = 0;
  for await (const chunk of request) {
    size += (chunk as Buffer).length;
    if (size > limit) return null;
    chunks.push(chunk as Buffer);
  }
  return Buffer.concat(chunks);
}

/** The message a POST carries: JSON `{text, thread?, wait?}` or the plain text itself. */
export function parsePost(type: string, body: Buffer): PostInput | { error: string } {
  let text: unknown;
  let thread: unknown;
  let wait: unknown;
  if (type === "text/plain") text = body.toString("utf8");
  else {
    let value: unknown;
    try { value = JSON.parse(body.toString("utf8")); } catch { return { error: "The body is not valid JSON. Send {\"text\": \"...\"}." }; }
    if (!value || typeof value !== "object" || Array.isArray(value)) return { error: "Send a JSON object: {\"text\": \"...\"}." };
    const fields = value as Record<string, unknown>;
    const unknown = Object.keys(fields).filter((name) => !["text", "thread", "wait"].includes(name));
    if (unknown.length) return { error: `Unknown field ${unknown[0]}. The fields are text, thread and wait.` };
    ({ text, thread, wait } = fields);
  }
  if (typeof text !== "string" || !text.trim()) return { error: "Write a message: {\"text\": \"...\"}." };
  if (text.length > MAX_TEXT) return { error: `A message is at most ${MAX_TEXT.toLocaleString("en-US")} characters.` };
  if (thread !== undefined && (typeof thread !== "string" || !/^[A-Za-z0-9-]{1,64}$/.test(thread))) return { error: "thread is the id a previous reply gave." };
  if (wait !== undefined && (typeof wait !== "number" || !Number.isFinite(wait) || wait < 0 || wait > MAX_WAIT_S)) return { error: `wait is seconds from 0 to ${MAX_WAIT_S}.` };
  return { text, ...(typeof thread === "string" ? { thread } : {}), waitMs: Math.round((wait as number | undefined ?? DEFAULT_WAIT_S) * 1000) };
}

/** The ids a GET names: `thread`, and for an attachment `message_id` and `attachment_index`. */
export function parseGet(query: URLSearchParams): GetInput | { error: string } {
  const id = (name: string) => {
    const value = query.get(name);
    return value === null ? undefined : /^[A-Za-z0-9-]{1,64}$/.test(value) ? value : null;
  };
  const thread = id("thread");
  const message = id("message_id");
  const index = query.get("attachment_index");
  if (thread === null || message === null) return { error: "thread and message_id are ids a reply gave." };
  if (index === null) return message === undefined ? { ...(thread ? { thread } : {}) } : { error: "message_id goes with attachment_index." };
  const attachment = /^\d{1,3}$/.test(index) ? Number(index) : NaN;
  if (!thread || !message || !Number.isInteger(attachment)) return { error: "An attachment needs thread, message_id and attachment_index (a number)." };
  return { thread, message, attachment };
}

/**
 * The Bot API's HTTP door: checks method, bot, key, rate and body, hands the call on, and writes one
 * call-log line for every call that names a bot taking calls. Never logs the message or the key.
 */
export class BotApiDoor {
  private readonly windows = new Map<string, number[]>();
  private readonly now: () => number;
  constructor(private readonly deps: BotApiDoorDeps) { this.now = deps.now ?? Date.now; }

  /** Calls in the last minute; `0` when one more is allowed, else seconds until it is. */
  private throttle(key: string, limit: number): number {
    const now = this.now();
    const recent = (this.windows.get(key) ?? []).filter((at) => now - at < MINUTE);
    if (recent.length >= limit) { this.windows.set(key, recent); return Math.max(1, Math.ceil((recent[0]! + MINUTE - now) / 1000)); }
    recent.push(now);
    this.windows.set(key, recent);
    return 0;
  }

  async handle(request: IncomingMessage, response: ServerResponse): Promise<void> {
    let answer: DoorAnswer;
    let bytes = 0;
    let botId: string | null = null;
    try {
      ({ answer, bytes, botId } = await this.route(request, response));
    } catch (error) {
      answer = problem(500, (error as Error).message || "The Bot API failed.");
    }
    if (botId) this.deps.store.log(botId, { status: answer.status, bytes, ...("message" in answer && answer.message ? { message: answer.message } : {}), ...("asYou" in answer && answer.asYou ? { asYou: true as const } : {}) });
    if (response.destroyed || response.writableEnded) return;
    if ("file" in answer) {
      response.writeHead(200, { "content-type": answer.mimeType, "content-length": answer.file.length, "cache-control": "no-store", "x-content-type-options": "nosniff",
        "content-disposition": `attachment; filename="${answer.name.replace(/[^A-Za-z0-9._-]/g, "_")}"` });
      response.end(answer.file);
      return;
    }
    const text = JSON.stringify(answer.body);
    response.writeHead(answer.status, { "content-type": "application/json; charset=utf-8", "cache-control": "no-store", "x-content-type-options": "nosniff", ...answer.headers });
    response.end(text);
  }

  private async route(request: IncomingMessage, response: ServerResponse): Promise<{ answer: DoorAnswer; bytes: number; botId: string | null }> {
    const none = (answer: DoorAnswer) => ({ answer, bytes: 0, botId: null });
    // Browsers send Origin; a web page must never reach a bot through this computer.
    if (request.headers.origin !== undefined) return none(problem(403, "The Bot API takes calls from apps on this computer, not from web pages."));
    const host = request.headers.host ?? "";
    if (!/^(?:127\.0\.0\.1|localhost)(?::\d+)?$/.test(host)) return none(problem(403, "Call the Bot API at 127.0.0.1."));
    const url = new URL(request.url ?? "/", "http://127.0.0.1");
    const match = PATH.exec(url.pathname);
    if (!match) return none(problem(404, "Not found. The Bot API is at /hooks/api/bots/<bot id>/messages."));
    const method = request.method ?? "GET";
    if (method !== "POST" && method !== "GET") return none(problem(405, "The Bot API takes POST and GET.", { allow: "POST, GET" }));
    const botId = match[1]!;
    // GP-41: a bot whose API was turned off says so, so an old key's caller knows to ask for it back.
    if (!this.deps.takesCalls(botId)) return none(this.deps.exists?.(botId) ? problem(403, "The Bot API is off for this bot.") : problem(404, "No bot here takes API calls at this address."));
    const logged = (answer: DoorAnswer, bytes = 0) => ({ answer, bytes, botId });
    const auth = request.headers.authorization ?? "";
    const key = /^Bearer\s+(\S+)$/i.exec(auth)?.[1] ?? "";
    if (!this.deps.store.matches(botId, key)) return logged(problem(401, "Invalid key."));
    if (method === "GET") {
      const wait = this.throttle(`${botId}:read`, READ_RATE);
      if (wait) return logged(problem(429, `Too many calls: this key takes ${READ_RATE} reads a minute.`, { "retry-after": String(wait) }));
      const input = parseGet(url.searchParams);
      return logged("error" in input ? problem(400, input.error) : await this.deps.get(botId, input));
    }
    const wait = this.throttle(`${botId}:send`, SEND_RATE);
    if (wait) return logged(problem(429, `Too many calls: this key takes ${SEND_RATE} messages a minute.`, { "retry-after": String(wait) }));
    const type = (request.headers["content-type"] ?? "").split(";")[0]!.trim().toLowerCase();
    if (type !== "application/json" && type !== "text/plain") return logged(problem(415, "Send JSON (Content-Type: application/json) or plain text."));
    const body = await readBody(request, MAX_BODY_BYTES);
    if (body === null) {
      // Stop reading an oversized upload; answer, then close.
      response.setHeader("connection", "close");
      return logged(problem(413, `The body is larger than ${MAX_BODY_BYTES / 1024} KB.`), Number(request.headers["content-length"]) || MAX_BODY_BYTES + 1);
    }
    const input = parsePost(type, body);
    if ("error" in input) return logged(problem(400, input.error), body.length);
    const abort = new AbortController();
    response.once("close", () => { if (!response.writableEnded) abort.abort(); });
    return logged(await this.deps.post(botId, input, abort.signal), body.length);
  }
}
