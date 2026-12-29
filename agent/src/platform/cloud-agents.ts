/**
 * A client for the cloud agents API (`/api/cloud-agents` on the platform origin; contract in the
 * platform repo's docs/cloud-agents-api.md). Key-authenticated (`Bearer xpl_...`), shared by the
 * desktop app and, later, the CLI. Every answer is parsed at the boundary (cloud-agents-types.ts);
 * every refusal becomes a `CloudAgentsError` carrying the server's machine code. A run's events
 * stream over SSE with resume (cloud-agents-stream.ts).
 */

import { createHash } from "node:crypto";
import { trimTrailingSlashes } from "../gateway/config.js";
import { expCodeUserAgent } from "../user-agent.js";
import { redactKeys, withQuery, type QueryValue } from "./client.js";
import {
  CloudAgentsError, parseAgent, parseCapabilities, parseFileContent, parseFileList, parseHistory, agentModels, parseRun, parseUsage, unreadable,
  type CloudAgent, type CloudCapabilities, type CloudFileContent, type CloudFileList, type CloudHistory, type CloudModel, type CloudRun, type CloudUsage, type CloudUsageWindow,
  type CreateCloudAgent, type UpdateCloudAgent
} from "./cloud-agents-types.js";
import { readModelListing } from "./model-listing.js";
import { streamRunEvents, type StreamRunOptions } from "./cloud-agents-stream.js";

export * from "./cloud-agents-types.js";
export { parseSse, streamRunEvents, type SseMessage, type StreamRunOptions } from "./cloud-agents-stream.js";

/** How long one call may take (the stream has no overall limit; it reconnects). */
export const CLOUD_AGENTS_TIMEOUT_MS = 30_000;
export const CLOUD_AGENTS_PATH = "/api/cloud-agents";

export interface CloudAgentsClientOptions {
  /** The platform origin, `https://api.experientiallabs.ai`. */
  origin: string;
  apiKey: string;
  fetch?: typeof globalThis.fetch;
  timeoutMs?: number;
}

/** The largest file the machine uploads (the contract's 25 MiB). */
export const CLOUD_FILE_MAX_BYTES = 25 * 1024 * 1024;

/**
 * Fetches a file's signed `url` (no key: the link is the grant) and checks it against the answer's
 * size and sha256. A copy that does not match is refused (`checksum_mismatch`), never shown.
 */
export async function downloadCloudFile(content: CloudFileContent, options: { fetch?: typeof globalThis.fetch; signal?: AbortSignal; timeoutMs?: number } = {}): Promise<Uint8Array> {
  const timeout = AbortSignal.timeout(options.timeoutMs ?? 60_000);
  const signal = options.signal ? AbortSignal.any([options.signal, timeout]) : timeout;
  let response: Response;
  try { response = await (options.fetch ?? globalThis.fetch)(content.url, { signal }); }
  catch (error) {
    if (options.signal?.aborted) throw new CloudAgentsError("The download was cancelled.", 0, "cancelled");
    throw new CloudAgentsError(`Could not download ${content.name}: ${redactKeys((error as Error).message)}`, 0, timeout.aborted ? "timeout" : "offline");
  }
  // An expired link (past `expiresAt`) answers 400 or 403 from storage: ask for the file again.
  if (!response.ok) throw new CloudAgentsError(`The download link for ${content.name} did not work (${response.status}).`, response.status, "link_expired");
  const bytes = new Uint8Array(await response.arrayBuffer());
  if (bytes.byteLength > CLOUD_FILE_MAX_BYTES) throw new CloudAgentsError(`${content.name} is larger than a cloud file can be.`, 413, "too_large");
  const digest = createHash("sha256").update(bytes).digest("hex");
  if (bytes.byteLength !== content.size || digest !== content.sha256) throw new CloudAgentsError(`The copy of ${content.name} did not match its checksum.`, 0, "checksum_mismatch");
  return bytes;
}

/** The server's `{error, code}` (or FastAPI's `{detail: [{msg}]}`) as a sentence and a code. */
function refusal(status: number, raw: string): CloudAgentsError {
  let message = "";
  let code: string | undefined;
  try {
    const body = JSON.parse(raw) as { error?: unknown; code?: unknown; detail?: unknown };
    if (typeof body.code === "string") code = body.code;
    if (typeof body.error === "string") message = body.error;
    else if (Array.isArray(body.detail)) message = body.detail.map((entry) => (entry as { msg?: unknown }).msg).filter((msg) => typeof msg === "string").join("; ");
    else if (typeof body.detail === "string") message = body.detail;
  } catch {
    message = raw.trim().slice(0, 300);
  }
  if (status === 422 && code === undefined) code = "invalid_body";
  if (status === 401 && code === undefined) code = "key_required";
  if (status === 402 && code === undefined) code = "payment_required";
  // A bare 404 is the early-access gate (or an older server), never a file the machine could not find (`not_found` carries its code).
  if (status === 404 && code === undefined) code = "unavailable";
  return new CloudAgentsError(redactKeys(message || `The cloud agents API answered ${status}.`).slice(0, 500), status, code);
}

export class CloudAgentsClient {
  readonly origin: string;
  private readonly apiKey: string;
  private readonly fetchImpl: typeof globalThis.fetch;
  private readonly timeoutMs: number;

  constructor(options: CloudAgentsClientOptions) {
    this.origin = trimTrailingSlashes(options.origin);
    this.apiKey = options.apiKey;
    this.fetchImpl = options.fetch ?? globalThis.fetch;
    this.timeoutMs = options.timeoutMs ?? CLOUD_AGENTS_TIMEOUT_MS;
  }

  /** One JSON call; null for a 204. Throws `CloudAgentsError` on a refusal, timeout or unreachable host. */
  async request(method: string, path: string, options: { query?: Record<string, QueryValue>; body?: unknown; signal?: AbortSignal } = {}): Promise<unknown> {
    const timeout = AbortSignal.timeout(this.timeoutMs);
    const signal = options.signal === undefined ? timeout : AbortSignal.any([options.signal, timeout]);
    let response: Response;
    try {
      response = await this.fetchImpl(`${this.origin}${withQuery(path, options.query)}`, {
        method, signal,
        headers: { accept: "application/json", authorization: `Bearer ${this.apiKey}`, "user-agent": expCodeUserAgent(),
          ...options.body === undefined ? {} : { "content-type": "application/json" } },
        ...options.body === undefined ? {} : { body: JSON.stringify(options.body) },
      });
    } catch (error) {
      if (options.signal?.aborted === true) throw new CloudAgentsError("The request was cancelled.", 0, "cancelled");
      if (timeout.aborted) throw new CloudAgentsError(`The cloud agents API did not answer within ${Math.round(this.timeoutMs / 1000)} s.`, 0, "timeout");
      throw new CloudAgentsError(`Could not reach ${this.origin}: ${redactKeys((error as Error).message)}`, 0, "offline");
    }
    const raw = await response.text();
    if (!response.ok) throw refusal(response.status, raw);
    if (response.status === 204 || raw.trim() === "") return null;
    try { return JSON.parse(raw) as unknown; } catch { throw unreadable("answer"); }
  }

  private agentPath(agentId: string, suffix = ""): string {
    return `${CLOUD_AGENTS_PATH}/${encodeURIComponent(agentId)}${suffix}`;
  }

  /** Whether this key's organization has cloud agents. A 404 (an older server) reads as disabled. */
  async capabilities(signal?: AbortSignal): Promise<CloudCapabilities> {
    try {
      return parseCapabilities(await this.request("GET", `${CLOUD_AGENTS_PATH}/capabilities`, { signal }));
    } catch (error) {
      if (error instanceof CloudAgentsError && error.status === 404) {
        return { enabled: false, canCreate: false, createBlockedReason: null, verificationRequired: false, pricePerMinuteCredits: null, idleStopSeconds: null, limits: null };
      }
      throw error;
    }
  }

  async list(scope: "mine" | "org" = "mine", signal?: AbortSignal): Promise<CloudAgent[]> {
    const body = await this.request("GET", CLOUD_AGENTS_PATH, { query: { scope }, signal }) as { agents?: unknown } | null;
    if (!body || !Array.isArray(body.agents)) throw unreadable("agent list");
    return body.agents.map(parseAgent);
  }

  async get(agentId: string, signal?: AbortSignal): Promise<CloudAgent> {
    return parseAgent((await this.request("GET", this.agentPath(agentId), { signal }) as { agent?: unknown } | null)?.agent);
  }

  async create(body: CreateCloudAgent, signal?: AbortSignal): Promise<CloudAgent> {
    return parseAgent((await this.request("POST", CLOUD_AGENTS_PATH, { body, signal }) as { agent?: unknown } | null)?.agent);
  }

  async update(agentId: string, patch: UpdateCloudAgent, signal?: AbortSignal): Promise<CloudAgent> {
    return parseAgent((await this.request("PATCH", this.agentPath(agentId), { body: patch, signal }) as { agent?: unknown } | null)?.agent);
  }

  async remove(agentId: string, signal?: AbortSignal): Promise<void> {
    await this.request("DELETE", this.agentPath(agentId), { signal });
  }

  async startRun(agentId: string, prompt: string, signal?: AbortSignal): Promise<CloudRun> {
    return parseRun((await this.request("POST", this.agentPath(agentId, "/runs"), { body: { prompt }, signal }) as { run?: unknown } | null)?.run);
  }

  async steer(agentId: string, runId: string, text: string, signal?: AbortSignal): Promise<void> {
    await this.request("POST", this.agentPath(agentId, `/runs/${encodeURIComponent(runId)}/steer`), { body: { text }, signal });
  }

  async stop(agentId: string, runId: string, signal?: AbortSignal): Promise<void> {
    await this.request("POST", this.agentPath(agentId, `/runs/${encodeURIComponent(runId)}/stop`), { body: {}, signal });
  }

  async history(agentId: string, options: { limit?: number; before?: string | null; signal?: AbortSignal } = {}): Promise<CloudHistory> {
    return parseHistory(await this.request("GET", this.agentPath(agentId, "/history"), { query: { limit: options.limit, before: options.before }, signal: options.signal }));
  }

  async usage(agentId: string, window: CloudUsageWindow = "30d", signal?: AbortSignal): Promise<CloudUsage> {
    return parseUsage(await this.request("GET", this.agentPath(agentId, "/usage"), { query: { window }, signal }));
  }

  /**
   * A directory of the agent's workspace (default: the workspace itself), or with `recursive` the files
   * below it. Asks the agent's machine, which WAKES a sleeping container (billed): call it only when the
   * person opens a Files view.
   */
  async files(agentId: string, options: { dir?: string; recursive?: boolean; signal?: AbortSignal } = {}): Promise<CloudFileList> {
    return parseFileList(await this.request("GET", this.agentPath(agentId, "/files"), { query: { dir: options.dir, recursive: options.recursive ? "true" : undefined }, signal: options.signal }));
  }

  /** Uploads one file for download (signed `url`, five minutes); also wakes the container. */
  async fileContent(agentId: string, path: string, signal?: AbortSignal): Promise<CloudFileContent> {
    return parseFileContent(await this.request("GET", this.agentPath(agentId, "/files/content"), { query: { path }, signal }));
  }

  /** The catalog's models an agent may run on (every page; see `agentModels`). */
  async models(signal?: AbortSignal): Promise<CloudModel[]> {
    try {
      const { entries } = await readModelListing((path, query) => this.request("GET", path, { query, signal }));
      return agentModels(entries.values());
    } catch (error) {
      if (error instanceof CloudAgentsError) throw error;
      throw unreadable("model list");
    }
  }

  /** Streams one run's events from `after`, reconnecting until its `run_end` (see `streamRunEvents`). */
  streamRun(agentId: string, runId: string, options: Omit<StreamRunOptions, "url" | "headers" | "fetch">): Promise<void> {
    return streamRunEvents({
      ...options, fetch: this.fetchImpl,
      url: `${this.origin}${this.agentPath(agentId, `/runs/${encodeURIComponent(runId)}/events`)}`,
      headers: { authorization: `Bearer ${this.apiKey}`, "user-agent": expCodeUserAgent() },
      refusal,
    });
  }
}
