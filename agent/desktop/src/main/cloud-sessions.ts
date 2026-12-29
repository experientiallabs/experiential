/**
 * Cloud sessions in the host: the one place the app talks to the cloud agents API. It holds the
 * signed-in key (never handed to the renderer), streams the runs the window watches, and polls the
 * agent list so container states (sleeping, waking, running, kept on) and scheduled turns show up.
 *
 * Every renderer call answers a `CloudResult`: a refusal keeps the server's machine code
 * (`key_has_no_owner`, `run_active`, ...) so the window can say what to do in one line.
 */
import type { GatewayConfig } from "../../../src/gateway/config.js";
import { platformOrigin } from "../../../src/platform/client.js";
import {
  CloudAgentsClient, CloudAgentsError, downloadCloudFile, type CloudAgent, type CloudCapabilities, type CloudRunEvent
} from "../../../src/platform/cloud-agents.js";
import type { CloudApi, CloudEvent, CloudFailure, CloudResult } from "../cloud-types.js";

/** Overrides the platform origin the cloud agents API is read from (tests, a staff preview). */
export const CLOUD_ORIGIN_ENV = "EXP_CODE_DESKTOP_CLOUD_ORIGIN";
/** The platform page that opens the card verification step straight away, on a platform origin. */
export const cardVerificationUrl = (platform: string): string => `${platform.replace(/\/+$/, "")}/credits?add-card=1`;
/** How often the list is read while nothing is changing, and while something is waking or working. */
const IDLE_POLL_MS = 30_000;
const BUSY_POLL_MS = 2_000;
/** How long the list is read every few seconds after Keep on (the machine reports its state about once a minute). */
export const KEEP_ON_SETTLE_MS = 90_000;

export interface CloudSessionsOptions {
  /** The signed-in gateway; throws when signed out. */
  gateway(): Promise<GatewayConfig>;
  emit(event: CloudEvent): void;
  env: NodeJS.ProcessEnv;
  fetch?: typeof globalThis.fetch;
  /** Asks where to save a downloaded file (a save dialog); null when cancelled. */
  saveTo?(name: string): Promise<string | null>;
  writeFile?(path: string, bytes: Uint8Array): Promise<void>;
  /** Opens a URL in the browser (the platform's card verification). */
  openExternal?(url: string): Promise<void>;
  /** Shows a saved file in the system's file manager. */
  reveal?(path: string): void | Promise<void>;
  /** The platform origin the app signs in with (`EXP_PLATFORM_URL`), where the card verification lives. */
  platformUrl: string;
  /** Stream reconnect backoff (tests shorten it). */
  backoffMs?: number;
  log?(message: string): void;
}

export function failureOf(error: unknown): CloudFailure {
  if (error instanceof CloudAgentsError) return { code: error.code ?? `http_${error.status}`, status: error.status, message: error.message };
  return { code: "failed", status: 0, message: (error as Error)?.message ?? String(error) };
}

async function result<T>(action: () => Promise<T>): Promise<CloudResult<T>> {
  try { return { ok: true, value: await action() }; }
  catch (error) { return { ok: false, error: failureOf(error) }; }
}

/** The largest file shown as text, and as a picture, in the app; anything else is only saved. */
const TEXT_PREVIEW_BYTES = 1024 * 1024;
const IMAGE_PREVIEW_BYTES = 10 * 1024 * 1024;
const IMAGE_TYPES = new Set(["image/png", "image/jpeg", "image/gif", "image/webp"]);
const textual = (type: string) => type.startsWith("text/") || /^application\/(json|xml|javascript|x-yaml|yaml|toml)/.test(type);

/** Waking, starting or working: worth reading again soon. */
export function transitional(agent: CloudAgent): boolean {
  return agent.activeRunId !== null || agent.container === "starting" || agent.container === "stopping" || agent.process === "starting";
}

export class CloudSessions {
  /** After a change whose effect the machine reports late (Keep on), the list is read every few seconds until then. */
  private settleUntil = 0;
  /** Files saved in this session: the only paths `revealSaved` shows. */
  private readonly saved = new Set<string>();
  private cached?: { key: string; origin: string; client: CloudAgentsClient };
  private capability?: { key: string; value: CloudCapabilities };
  private readonly streams = new Map<string, { runId: string; controller: AbortController; reply: Promise<string> }>();
  private agents: CloudAgent[] = [];
  private timer: ReturnType<typeof setTimeout> | null = null;
  private disposed = false;

  constructor(private readonly options: CloudSessionsOptions) {}

  private async client(): Promise<CloudAgentsClient> {
    let gateway: GatewayConfig;
    try { gateway = await this.options.gateway(); }
    catch (error) { throw new CloudAgentsError((error as Error).message, 0, "not_signed_in"); }
    const origin = this.options.env[CLOUD_ORIGIN_ENV]?.trim() || platformOrigin(gateway);
    if (!origin) throw new CloudAgentsError("Cloud sessions need the hosted Experiential gateway.", 0, "not_available");
    const key = `${origin}\n${gateway.apiKey}`;
    if (this.cached?.key !== key) {
      this.stopStreams();
      this.capability = undefined;
      this.cached = { key, origin, client: new CloudAgentsClient({ origin, apiKey: gateway.apiKey, fetch: this.options.fetch }) };
    }
    return this.cached.client;
  }

  /** Forgets the client and every stream (signed out, or another key). */
  reset(): void {
    this.stopStreams();
    this.cached = undefined;
    this.capability = undefined;
    this.agents = [];
    if (this.timer) clearTimeout(this.timer);
    this.timer = null;
  }

  dispose(): void { this.disposed = true; this.reset(); }

  private stopStreams(): void {
    for (const stream of this.streams.values()) stream.controller.abort();
    this.streams.clear();
  }

  async capabilities(refresh = false): Promise<CloudCapabilities> {
    const client = await this.client();
    const key = this.cached!.key;
    if (!refresh && this.capability?.key === key) return this.capability.value;
    const value = await client.capabilities();
    this.capability = { key, value };
    if (value.enabled) this.schedulePoll(0);
    return value;
  }

  private async list(): Promise<CloudAgent[]> {
    const agents = await (await this.client()).list();
    this.agents = agents;
    this.options.emit({ type: "cloud-agents", agents });
    this.schedulePoll();
    return agents;
  }

  private changed(agent: CloudAgent): CloudAgent {
    this.agents = [agent, ...this.agents.filter((entry) => entry.agentId !== agent.agentId)];
    this.options.emit({ type: "cloud-agents", agents: this.agents });
    this.schedulePoll();
    return agent;
  }

  private schedulePoll(delay?: number): void {
    if (this.disposed || this.capability?.value.enabled !== true) return;
    if (this.timer) clearTimeout(this.timer);
    const wait = delay ?? (this.agents.some(transitional) || this.streams.size > 0 || Date.now() < this.settleUntil ? BUSY_POLL_MS : IDLE_POLL_MS);
    this.timer = setTimeout(() => {
      this.timer = null;
      void this.list().catch((error) => { this.options.log?.(`Cloud sessions: the list could not be read: ${failureOf(error).message}`); this.schedulePoll(IDLE_POLL_MS); });
    }, wait);
    this.timer.unref?.();
  }

  /**
   * Streams a run's events to the window from after `after`, once per agent; a newer run replaces an
   * older stream. Resolves with the run's reply text once it ends (rejects when the stream gives up).
   */
  private follow(agentId: string, runId: string, after: number): Promise<string> {
    const current = this.streams.get(agentId);
    if (current?.runId === runId) return current.reply;
    current?.controller.abort();
    const controller = new AbortController();
    const parts: string[] = [];
    const done = (state: "ended" | "failed", error?: unknown) => {
      if (this.streams.get(agentId)?.controller !== controller) return;
      this.streams.delete(agentId);
      this.options.emit({ type: "cloud-stream", agentId, runId, state, ...error === undefined ? {} : { error: failureOf(error) } });
      void this.list().catch(() => {});
    };
    const reply = this.client().then((client) => client.streamRun(agentId, runId, {
      after, signal: controller.signal, backoffMs: this.options.backoffMs,
      onEvent: (event) => {
        if (event.type === "unsupported") this.options.log?.(`Cloud sessions: an event of kind "${event.kind}" was shown as an unsupported step.`);
        if (event.type === "text") parts.push(event.delta);
        this.options.emit({ type: "cloud-events", agentId, runId, events: [event] });
      },
    })).then(() => { done("ended"); return parts.join(""); }, (error: unknown) => {
      if (!controller.signal.aborted) done("failed", error);
      throw error;
    });
    reply.catch(() => {});
    this.streams.set(agentId, { runId, controller, reply });
    this.schedulePoll(BUSY_POLL_MS);
    return reply;
  }

  /**
   * One turn on a cloud agent from another bot (Crew's teammates): starts it, streams it to the
   * window like any turn, and resolves with its reply. A turn already working there is refused
   * by the API (`run_active`).
   */
  async ask(agentId: string, prompt: string): Promise<string> {
    const run = await (await this.client()).startRun(agentId, prompt);
    return this.follow(agentId, run.runId, 0);
  }

  /** The agents as last read (Crew's host checks links and names against them). */
  known(): CloudAgent[] { return this.agents; }

  /** The API the window reaches (`window.desktop.cloud`). */
  api(): CloudApi {
    return {
      capabilities: (refresh) => result(() => this.capabilities(refresh === true)),
      list: () => result(() => this.list()),
      get: (agentId) => result(async () => this.changed(await (await this.client()).get(text(agentId, "agent")))),
      models: () => result(async () => (await this.client()).models()),
      create: (body, firstMessage) => result(async () => {
        const client = await this.client();
        const agent = this.changed(await client.create(body));
        let runId: string | null = null;
        if (typeof firstMessage === "string" && firstMessage.trim() !== "") {
          const run = await client.startRun(agent.agentId, firstMessage);
          runId = run.runId;
          void this.follow(agent.agentId, run.runId, 0);
        }
        return { agent, runId };
      }),
      update: (agentId, patch) => result(async () => {
        const agent = await (await this.client()).update(text(agentId, "agent"), patch);
        // The machine's own report follows a Keep on by up to a minute: read again promptly until it has.
        if ((patch as { keepOn?: unknown } | null)?.keepOn === true) this.settleUntil = Date.now() + KEEP_ON_SETTLE_MS;
        return this.changed(agent);
      }),
      remove: (agentId) => result(async () => {
        const id = text(agentId, "agent");
        this.streams.get(id)?.controller.abort();
        this.streams.delete(id);
        await (await this.client()).remove(id);
        this.agents = this.agents.filter((entry) => entry.agentId !== id);
        this.options.emit({ type: "cloud-agents", agents: this.agents });
        return null;
      }),
      send: (agentId, prompt) => result(async () => {
        const id = text(agentId, "agent");
        const run = await (await this.client()).startRun(id, text(prompt, "message"));
        void this.follow(id, run.runId, 0);
        return run;
      }),
      steer: (agentId, runId, value) => result(async () => { await (await this.client()).steer(text(agentId, "agent"), text(runId, "run"), text(value, "message")); return null; }),
      stop: (agentId, runId) => result(async () => { await (await this.client()).stop(text(agentId, "agent"), text(runId, "run")); return null; }),
      history: (agentId, before) => result(async () => (await this.client()).history(text(agentId, "agent"), { limit: 10, before: typeof before === "string" ? before : null })),
      usage: (agentId, window) => result(async () => (await this.client()).usage(text(agentId, "agent"), window === "24h" || window === "7d" ? window : "30d")),
      files: (agentId, dir, recursive) => result(async () => (await this.client()).files(text(agentId, "agent"), {
        dir: typeof dir === "string" && dir !== "" ? dir : undefined, recursive: recursive === true })),
      openFile: (agentId, path) => result(async () => {
        const client = await this.client();
        const content = await client.fileContent(text(agentId, "agent"), text(path, "file"));
        const base = { path: content.path, name: content.name, size: content.size, contentType: content.contentType };
        const type = content.contentType.split(";")[0]!.trim().toLowerCase();
        const shown = (textual(type) && content.size <= TEXT_PREVIEW_BYTES) || (IMAGE_TYPES.has(type) && content.size <= IMAGE_PREVIEW_BYTES);
        if (!shown) return base;
        const bytes = await downloadCloudFile(content, { fetch: this.options.fetch });
        return IMAGE_TYPES.has(type) ? { ...base, image: `data:${type};base64,${Buffer.from(bytes).toString("base64")}` }
          : { ...base, text: new TextDecoder().decode(bytes) };
      }),
      saveFile: (agentId, path) => result(async () => {
        const client = await this.client();
        const content = await client.fileContent(text(agentId, "agent"), text(path, "file"));
        const target = await this.options.saveTo?.(content.name) ?? null;
        if (!target) return null;
        // Read right away: the link lasts five minutes. The checksum is checked before anything is written.
        const bytes = await downloadCloudFile(content, { fetch: this.options.fetch });
        await this.options.writeFile!(target, bytes);
        this.saved.add(target);
        return target;
      }),
      revealSaved: (path) => result(async () => {
        if (typeof path !== "string" || !this.saved.has(path)) throw new CloudAgentsError("That file was not saved here.", 0, "invalid_argument");
        await this.options.reveal?.(path);
        return null;
      }),
      openVerification: () => result(async () => {
        await this.options.openExternal?.(cardVerificationUrl(this.options.platformUrl));
        return null;
      }),
      watch: (agentId, runId, after) => result(async () => {
        void this.follow(text(agentId, "agent"), text(runId, "run"), typeof after === "number" && Number.isInteger(after) && after >= 0 ? after : 0);
        return null;
      }),
    };
  }
}

function text(value: unknown, what: string): string {
  if (typeof value !== "string" || value === "") throw new CloudAgentsError(`Choose a ${what} first.`, 0, "invalid_argument");
  return value;
}

let current: CloudSessions | null = null;
/** The app's one cloud sessions host, for Crew's cloud feature (null before the app is up). */
export function cloudSessionsNow(): CloudSessions | null { return current; }
export function setCloudSessions(sessions: CloudSessions | null): void { current = sessions; }
