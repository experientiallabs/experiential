/**
 * The media tools' calls to the gateway's OpenAI media surfaces (`/v1/images/*`, `/v1/audio/*`,
 * `/v1/videos`), with the run's own key and trace headers, and refusals turned into messages the
 * model can act on. The key never appears in a message.
 */

import { type GatewayConfig, trimTrailingSlashes } from "../gateway/config.js";
import { expCodeUserAgent } from "../user-agent.js";

/** How long one media call may take (a large image can take a minute). */
export const MEDIA_CALL_TIMEOUT_MS = 180_000;
/** The most bytes one media answer is read to (a long video clip). */
export const MAX_MEDIA_ANSWER_BYTES = 100 * 1024 * 1024;

/** What else a failed call says beyond its status. */
export interface MediaCallErrorFacts {
  /** The wait the gateway asked for (a 429 or 503 `Retry-After`), in milliseconds. */
  retryAfterMs?: number;
  /** The request may have reached the gateway but its answer was lost (a timeout or a dropped connection). */
  answerLost?: boolean;
}

/** A refused or failed media call, with a message safe to show the model. */
export class MediaCallError extends Error {
  constructor(
    message: string,
    readonly status: number,
    readonly facts: MediaCallErrorFacts = {}
  ) {
    super(message);
    this.name = "MediaCallError";
  }
}

/** A `Retry-After` header (seconds or an HTTP date) in milliseconds, or undefined. */
export function retryAfterMs(value: string | null, now = Date.now()): number | undefined {
  if (value === null || value.trim() === "") return undefined;
  const seconds = Number(value);
  if (Number.isFinite(seconds)) return Math.max(0, seconds * 1000);
  const date = Date.parse(value);
  return Number.isNaN(date) ? undefined : Math.max(0, date - now);
}

/** Replace anything shaped like an Experiential key, so a message can never echo one. */
export const redact = (text: string) => text.replace(/\bxpl[a-z]*_[A-Za-z0-9_-]+/g, "[redacted key]");

/** The gateway's own error text from a body, or its first characters. */
export function errorText(raw: string): string {
  try {
    const body = JSON.parse(raw) as { error?: { message?: unknown } | string; message?: unknown };
    if (typeof body.error === "string") return redact(body.error);
    if (typeof body.error?.message === "string") return redact(body.error.message);
    if (typeof body.message === "string") return redact(body.message);
  } catch {
    // Not JSON.
  }
  return redact(raw.trim().slice(0, 400));
}

/**
 * The run's trace headers a media surface accepts. The gateway takes `X-Explabs-Tags` on the
 * chat, Responses and Messages routes only and refuses it (400) everywhere else, so a media call
 * carries the conversation's `X-Explabs-Session-Id` without the tags.
 */
export function mediaHeaders(headers: Readonly<Record<string, string>> | undefined): Record<string, string> {
  return Object.fromEntries(Object.entries(headers ?? {}).filter(([name]) => name.toLowerCase() !== "x-explabs-tags"));
}

export interface MediaGatewayOptions {
  fetch?: typeof globalThis.fetch;
  timeoutMs?: number;
}

export class MediaGateway {
  constructor(
    private readonly gateway: GatewayConfig,
    private readonly options: MediaGatewayOptions = {}
  ) {}

  private async send(path: string, init: { method: string; body?: FormData; json?: unknown; accept: string }, signal?: AbortSignal): Promise<Response> {
    const timeout = AbortSignal.timeout(this.options.timeoutMs ?? MEDIA_CALL_TIMEOUT_MS);
    const combined = signal === undefined ? timeout : AbortSignal.any([signal, timeout]);
    const headers: Record<string, string> = {
      ...mediaHeaders(this.gateway.headers),
      accept: init.accept,
      authorization: `Bearer ${this.gateway.apiKey}`,
      "user-agent": expCodeUserAgent()
    };
    if (init.json !== undefined) headers["content-type"] = "application/json";
    let response: Response;
    try {
      response = await (this.options.fetch ?? globalThis.fetch)(`${trimTrailingSlashes(this.gateway.baseUrl)}${path}`, {
        method: init.method,
        headers,
        body: init.json !== undefined ? JSON.stringify(init.json) : init.body,
        signal: combined
      });
    } catch (error) {
      if (signal?.aborted === true) throw new MediaCallError("The request was cancelled.", 0);
      if (timeout.aborted) {
        throw new MediaCallError(`The gateway did not answer within ${Math.round((this.options.timeoutMs ?? MEDIA_CALL_TIMEOUT_MS) / 1000)} s.`, 0, { answerLost: true });
      }
      throw new MediaCallError(`Could not reach the gateway: ${redact((error as Error).message)}`, 0, { answerLost: true });
    }
    if (!response.ok) {
      const said = errorText(await response.text().catch(() => ""));
      const wait = retryAfterMs(response.headers.get("retry-after"));
      throw new MediaCallError(`The gateway refused the request (${response.status})${said === "" ? "" : `: ${said}`}`, response.status, wait === undefined ? {} : { retryAfterMs: wait });
    }
    return response;
  }

  async postJson<T>(path: string, body: unknown, signal?: AbortSignal): Promise<T> {
    const response = await this.send(path, { method: "POST", json: body, accept: "application/json" }, signal);
    return (await response.json()) as T;
  }

  async postForm<T>(path: string, form: FormData, signal?: AbortSignal): Promise<T> {
    const response = await this.send(path, { method: "POST", body: form, accept: "application/json" }, signal);
    return (await response.json()) as T;
  }

  async getJson<T>(path: string, signal?: AbortSignal): Promise<T> {
    const response = await this.send(path, { method: "GET", accept: "application/json" }, signal);
    return (await response.json()) as T;
  }

  /** POST JSON or GET, answering the body's bytes (speech, a video's content). */
  async bytes(path: string, body: unknown | undefined, signal?: AbortSignal): Promise<{ bytes: Uint8Array; contentType: string }> {
    const response = await this.send(path, body === undefined ? { method: "GET", accept: "*/*" } : { method: "POST", json: body, accept: "*/*" }, signal);
    return { bytes: await readBounded(response), contentType: response.headers.get("content-type") ?? "" };
  }
}

/** A response body, read incrementally and abandoned as soon as it passes the size cap. */
export async function readBounded(response: Response, limit = MAX_MEDIA_ANSWER_BYTES): Promise<Uint8Array> {
  const tooLarge = () => new MediaCallError(`The answer is larger than ${Math.round(limit / 1024 / 1024)} MB.`, response.status);
  const declared = Number(response.headers.get("content-length"));
  if (Number.isFinite(declared) && declared > limit) {
    await response.body?.cancel().catch(() => undefined);
    throw tooLarge();
  }
  if (response.body === null) return new Uint8Array();
  const reader = response.body.getReader();
  const chunks: Uint8Array[] = [];
  let total = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    total += value.byteLength;
    if (total > limit) {
      await reader.cancel().catch(() => undefined);
      throw tooLarge();
    }
    chunks.push(value);
  }
  const out = new Uint8Array(total);
  let offset = 0;
  for (const chunk of chunks) {
    out.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return out;
}
