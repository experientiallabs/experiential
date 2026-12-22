import { createHmac, randomUUID, timingSafeEqual } from "node:crypto";
import { createServer, type IncomingMessage, type Server, type ServerResponse } from "node:http";
import type { AddressInfo } from "node:net";
import type { AutomationEngine } from "./engine.js";
import type { EventBus } from "./events.js";
import type { AutomationStore } from "./store.js";
import type { Automation, PayloadFilter, WebhookCall } from "./types.js";

const MAX_BODY = 256 * 1024;
const PREVIEW = 600;
const EVENT_TEXT = 16_000;
/** GP-19: at most this many calls per webhook in a minute; later ones are turned away (429). */
export const CALLS_PER_MINUTE = 10;

const equal = (a: string, b: string) => {
  const left = Buffer.from(a), right = Buffer.from(b);
  return left.length === right.length && timingSafeEqual(left, right);
};
const header = (request: IncomingMessage, name: string) => {
  const value = request.headers[name];
  return Array.isArray(value) ? value[0] : value;
};

/** The value at a dotted path of a parsed body, as text. */
export function valueAt(body: unknown, path: string): string | undefined {
  let current: unknown = body;
  for (const key of path.split(".")) {
    if (!current || typeof current !== "object") return undefined;
    current = (current as Record<string, unknown>)[key];
  }
  return current === undefined || current === null ? undefined : typeof current === "string" ? current : JSON.stringify(current);
}
export function passesFilter(body: unknown, filter: PayloadFilter | undefined): boolean {
  return !filter || valueAt(body, filter.path) === filter.equals;
}
/** A body passes when it matches every field of the filter (none: every body passes). */
export function passesFilters(body: unknown, filters: readonly PayloadFilter[] | undefined): boolean {
  return (filters ?? []).every((filter) => passesFilter(body, filter));
}
/** The event type a sender names: GitHub's header, a generic header, or the body's `type`/`event`. */
export function eventType(request: IncomingMessage, body: unknown): string | undefined {
  const fromHeader = header(request, "x-github-event") ?? header(request, "x-event-type");
  if (fromHeader) {
    const action = valueAt(body, "action");
    return action && /^[\w-]{1,40}$/.test(action) ? `${fromHeader}.${action}` : fromHeader;
  }
  const fromBody = valueAt(body, "type") ?? valueAt(body, "event");
  return fromBody && fromBody.length <= 80 ? fromBody : undefined;
}
function typeAllowed(allowed: string[], type: string | undefined): boolean {
  if (!allowed.length) return true;
  if (!type) return false;
  // "issues" admits "issues.opened"; "issues.opened" admits only itself.
  return allowed.some((entry) => entry === type || type.startsWith(`${entry}.`));
}

/**
 * A local HTTP receiver for webhooks, bound to 127.0.0.1. `POST /hooks/<token>` with the secret
 * (`Authorization: Bearer <secret>`, `X-Webhook-Secret: <secret>`, or a GitHub
 * `X-Hub-Signature-256` signed with it) starts a run carrying the body.
 */
export class WebhookListener {
  private server: Server | null = null;
  problem: string | null = null;

  /**
   * `answers` says whether the automation's bot or channel is in the roster now: a bot in its
   * delete-undo window is out of it, so its webhooks answer as gone until Undo brings it back (B14).
   */
  /** When each webhook was called in the last minute, for the rate limit. */
  private readonly recentCalls = new Map<string, number[]>();
  constructor(private readonly store: AutomationStore, private readonly engine: AutomationEngine, private readonly now: () => number, private readonly changed: () => void,
    private readonly answers: (automation: Automation) => boolean = () => true, private readonly events?: EventBus) {}

  /** GP-20: POST /events/<name> with the events secret: every event automation of that name runs; an `id` is taken once in seven days. */
  private async event(request: IncomingMessage, response: ServerResponse, name: string): Promise<void> {
    if (request.method !== "POST") return this.answer(response, 405, { error: "Send a POST request." });
    const raw = await this.read(request);
    if (!raw) return this.answer(response, 413, { error: "The body is larger than 256 KB." });
    const bearer = header(request, "authorization")?.replace(/^Bearer\s+/i, "") ?? "";
    if (!bearer || !equal(bearer, await this.store.eventsSecret())) return this.answer(response, 401, { error: "Send the events secret." });
    let body: unknown = raw.toString("utf8");
    try { body = JSON.parse(body as string); } catch { /* a plain text event */ }
    const id = header(request, "idempotency-key") ?? (typeof body === "object" && body !== null && typeof (body as { id?: unknown }).id === "string" ? (body as { id: string }).id : undefined);
    const result = await this.events!.emit(name, { ...(id ? { id } : {}), data: body });
    if (result.duplicate) return this.answer(response, 200, { accepted: false, reason: "This event was already received." });
    if (!result.started && result.full) return this.answer(response, 429, { error: "Too many runs are waiting for this event. Try again later." });
    return this.answer(response, 202, { accepted: true, started: result.started });
  }

  get base(): string | null {
    const address = this.server?.address() as AddressInfo | null | undefined;
    return address ? `http://127.0.0.1:${address.port}` : null;
  }

  /** Listens on the saved port (or a free one, which is then saved, so addresses stay stable). */
  async start(): Promise<void> {
    if (this.server) return;
    const server = createServer((request, response) => void this.handle(request, response).catch(() => {
      if (!response.headersSent) this.answer(response, 500, { error: "The app could not take this call." });
    }));
    server.requestTimeout = 15_000;
    try {
      await new Promise<void>((resolve, reject) => {
        server.once("error", reject);
        server.listen(this.store.settings.webhookPort, "127.0.0.1", () => { server.off("error", reject); resolve(); });
      });
    } catch (error) {
      this.problem = (error as NodeJS.ErrnoException).code === "EADDRINUSE" ? `Port ${this.store.settings.webhookPort} is in use. Choose another in the Automations settings.` : (error as Error).message;
      return;
    }
    this.server = server;
    this.problem = null;
    const port = (server.address() as AddressInfo).port;
    if (this.store.settings.webhookPort !== port) {
      this.store.settings.webhookPort = port;
      await this.store.saveAutomations().catch(() => {});
    }
  }
  async close(): Promise<void> {
    const server = this.server;
    this.server = null;
    if (server) await new Promise<void>((resolve) => { server.close(() => resolve()); server.closeAllConnections(); });
  }
  async restart(): Promise<void> { await this.close(); await this.start(); }

  private answer(response: ServerResponse, status: number, body: unknown): void {
    response.writeHead(status, { "content-type": "application/json", "cache-control": "no-store" });
    response.end(JSON.stringify(body));
  }

  private async log(automation: Automation, call: Omit<WebhookCall, "id" | "automationId" | "at">): Promise<WebhookCall> {
    const entry: WebhookCall = { id: randomUUID(), automationId: automation.id, at: this.now(), ...call };
    this.store.calls.push(entry);
    await this.store.saveCalls();
    this.changed();
    return entry;
  }

  private async read(request: IncomingMessage): Promise<Buffer | null> {
    const chunks: Buffer[] = [];
    let size = 0;
    for await (const chunk of request) {
      size += (chunk as Buffer).length;
      if (size > MAX_BODY) return null;
      chunks.push(chunk as Buffer);
    }
    return Buffer.concat(chunks);
  }

  private async handle(request: IncomingMessage, response: ServerResponse): Promise<void> {
    const url = new URL(request.url ?? "/", "http://127.0.0.1");
    const match = /^\/hooks\/([a-f0-9]{32})$/.exec(url.pathname);
    // Browsers on this machine must not be able to post into a bot from a web page.
    if (header(request, "origin") || header(request, "sec-fetch-site")) return this.answer(response, 403, { error: "Webhooks do not accept calls from web pages." });
    const named = /^\/events\/([A-Za-z0-9][A-Za-z0-9._-]{0,63})$/.exec(url.pathname);
    if (named && this.events) return this.event(request, response, named[1]!);
    const automation = match ? this.store.automations.find((entry) => entry.kind === "webhook" && entry.webhook?.token === match[1]) : undefined;
    if (!automation?.webhook || !this.answers(automation)) return this.answer(response, 404, { error: "No webhook has this address." });
    if (request.method !== "POST") return this.answer(response, 405, { error: "Send a POST request." });
    const raw = await this.read(request);
    if (!raw) { await this.log(automation, { outcome: "too-large", status: 413 }); return this.answer(response, 413, { error: "The body is larger than 256 KB." }); }
    const secret = this.store.secret(automation.id);
    const signature = header(request, "x-hub-signature-256");
    const bearer = header(request, "authorization")?.replace(/^Bearer\s+/i, "") ?? header(request, "x-webhook-secret");
    if (signature) {
      const expected = `sha256=${createHmac("sha256", secret).update(raw).digest("hex")}`;
      if (!equal(signature, expected)) { await this.log(automation, { outcome: "bad-signature", status: 401 }); return this.answer(response, 401, { error: "The signature does not match." }); }
    } else if (!bearer || !equal(bearer, secret)) {
      await this.log(automation, { outcome: "bad-secret", status: 401 });
      return this.answer(response, 401, { error: "Send the webhook's secret." });
    }
    // Counted once the caller proved the secret, so a stranger cannot use up the minute.
    const now = this.now();
    const recent = (this.recentCalls.get(automation.id) ?? []).filter((at) => now - at < 60_000);
    if (recent.length >= CALLS_PER_MINUTE) {
      this.recentCalls.set(automation.id, recent);
      await this.log(automation, { outcome: "too-many", status: 429 });
      return this.answer(response, 429, { error: `At most ${CALLS_PER_MINUTE} calls a minute. Try again later.` });
    }
    this.recentCalls.set(automation.id, [...recent, now]);
    const text = raw.toString("utf8");
    let body: unknown = text;
    if (/json/i.test(header(request, "content-type") ?? "") || /^\s*[[{]/.test(text)) {
      try { body = JSON.parse(text); } catch { await this.log(automation, { outcome: "bad-request", status: 400 }); return this.answer(response, 400, { error: "The body is not valid JSON." }); }
    }
    const type = eventType(request, body);
    const preview = text.slice(0, PREVIEW);
    const delivery = header(request, "x-github-delivery") ?? header(request, "idempotency-key");
    if (delivery && this.store.deliveries.includes(`${automation.id}:${delivery}`)) {
      await this.log(automation, { outcome: "duplicate", status: 200, ...(type ? { eventType: type } : {}), preview });
      return this.answer(response, 200, { accepted: false, reason: "This delivery was already received." });
    }
    if (!automation.enabled) { await this.log(automation, { outcome: "paused", status: 409, ...(type ? { eventType: type } : {}), preview }); return this.answer(response, 409, { error: "This webhook is paused." }); }
    if (!typeAllowed(automation.webhook.eventTypes, type) || !passesFilters(body, automation.webhook.payloadFilters)) {
      await this.log(automation, { outcome: "filtered", status: 202, ...(type ? { eventType: type } : {}), preview });
      return this.answer(response, 202, { accepted: false, reason: "Filtered out by the webhook's settings." });
    }
    let run;
    try {
      const event = [type ? `Event type: ${type}` : null, typeof body === "string" ? body : JSON.stringify(body, null, 2)].filter(Boolean).join("\n").slice(0, EVENT_TEXT);
      run = await this.engine.fire(automation, "webhook", this.now(), event);
    } catch (error) {
      if ((error as { code?: string }).code !== "too-many") throw error;
      await this.log(automation, { outcome: "too-many", status: 429, ...(type ? { eventType: type } : {}), preview });
      return this.answer(response, 429, { error: "Too many runs are waiting for this bot. Try again later." });
    }
    if (delivery) this.store.deliveries.push(`${automation.id}:${delivery}`);
    automation.webhook.lastBody = preview;
    automation.webhook.lastReceivedAt = this.now();
    await this.store.saveAutomations();
    await this.log(automation, { outcome: "accepted", status: 202, ...(type ? { eventType: type } : {}), preview, runId: run.id });
    this.answer(response, 202, { accepted: true, run: run.id });
  }

  /** Sends a sample call through the listener, the same way an outside sender would. */
  async test(automation: Automation): Promise<WebhookCall> {
    if (!this.base || !automation.webhook) throw new Error(this.problem ?? "The webhook listener is not running.");
    const before = this.store.calls.length;
    await fetch(`${this.base}/hooks/${automation.webhook.token}`, {
      method: "POST", headers: { "content-type": "application/json", authorization: `Bearer ${this.store.secret(automation.id)}`, "x-event-type": automation.webhook.eventTypes[0] ?? "test" },
      body: JSON.stringify({ type: automation.webhook.eventTypes[0] ?? "test", test: true, message: "A test call from the Automations page." }),
    });
    const call = this.store.calls.slice(before).find((entry) => entry.automationId === automation.id);
    if (!call) throw new Error("The test call did not arrive.");
    return call;
  }
}
