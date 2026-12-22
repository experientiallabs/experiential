import { readFile } from "node:fs/promises";
import { browserAction } from "../../../src/runner/host-browser-protocol.js";
import { BrowserNotice, type HostBrowserSession } from "./host-browser-driver.js";
import { writeJson } from "./storage.js";

type Approval = (chatTitle: string, signal: AbortSignal) => Promise<boolean>;
type Connect = (onClose: () => void, signal: AbortSignal, title: string) => Promise<HostBrowserSession>;
interface Grant {
  controller: AbortController;
  turn: AbortSignal;
  browser?: HostBrowserSession;
  busy: boolean;
  /** The person allowed this chat; an idle detach keeps the permission, only the connection goes. */
  approved?: boolean;
  idle?: ReturnType<typeof setTimeout>;
}
/** A chat's Chrome connection detaches after this long without a browser action (Chrome shows it is controlled meanwhile). */
export const IDLE_DETACH_MS = 30_000;

export class HostBrowserAccess {
  enabled = false;
  private readonly grants = new Map<string, Grant>();
  private readonly denied = new WeakSet<AbortSignal>();
  private readonly pending = new Set<Promise<unknown>>();
  private saving: Promise<void> = Promise.resolve();
  private settingRevision = 0;
  private closed = false;

  constructor(private path: string, private approve: Approval, private connect: Connect, private changed: () => void, private idleMs = IDLE_DETACH_MS) {}

  /** The tabs a chat holds in the user's Chrome now (empty when it holds none). */
  async tabs(chat: string): Promise<{ site: string; title: string }[]> {
    return await this.grants.get(chat)?.browser?.tabs?.().catch(() => []) ?? [];
  }
  /** Lets go of Chrome after a quiet spell; the chat keeps its permission and reconnects on its next action. */
  private detachLater(chat: string, grant: Grant): void {
    if (grant.idle) clearTimeout(grant.idle);
    grant.idle = setTimeout(() => {
      if (this.grants.get(chat) !== grant || grant.busy || !grant.browser) return;
      const browser = grant.browser;
      grant.browser = undefined;
      void this.track(browser.disconnect().catch(() => {}));
      this.changed();
    }, this.idleMs);
    grant.idle.unref?.();
  }

  async initialize(): Promise<void> {
    try { this.enabled = JSON.parse(await readFile(this.path, "utf8")) === true; }
    catch { this.enabled = false; }
  }
  async setting(value?: unknown): Promise<boolean> {
    if (value === undefined) { await this.saving; return this.enabled; }
    if (typeof value !== "boolean") throw new Error("Choose whether to enable browser access.");
    const revision = ++this.settingRevision;
    if (!value) {
      this.enabled = false;
      this.endAll();
    }
    const write = this.saving.then(() => writeJson(this.path, value));
    this.saving = write.catch(() => {});
    await write;
    if (revision === this.settingRevision) this.enabled = value;
    return this.enabled;
  }
  get activeChats(): string[] {
    return [...this.grants].filter(([, grant]) => grant.browser).map(([id]) => id);
  }
  private track<T>(promise: Promise<T>): Promise<T> {
    this.pending.add(promise);
    void promise.then(() => this.pending.delete(promise), () => this.pending.delete(promise));
    return promise;
  }
  end(chat: string): void {
    const grant = this.grants.get(chat);
    if (!grant) return;
    this.grants.delete(chat);
    if (grant.idle) clearTimeout(grant.idle);
    this.denied.add(grant.turn);
    grant.controller.abort();
    if (grant.browser) void this.track(grant.browser.disconnect().catch(() => {}));
    this.changed();
  }
  endAll(): void { for (const chat of this.grants.keys()) this.end(chat); }

  request(chat: string, title: string, raw: unknown, turn: AbortSignal): Promise<string> {
    return this.track(this.perform(chat, title, raw, turn));
  }
  private async perform(chat: string, title: string, raw: unknown, turn: AbortSignal): Promise<string> {
    if (!this.enabled || this.closed) throw new Error("Browser access is off in Settings.");
    if (this.denied.has(turn)) throw new Error("Browser access ended for this request.");
    turn.throwIfAborted();
    const action = browserAction(raw);
    let grant = this.grants.get(chat);
    if (grant?.busy) throw new Error("A browser action is in progress. Wait for its result.");
    if (!grant) {
      if (action.action !== "list_tabs" && action.action !== "new_tab") throw new Error("Start with list_tabs or new_tab to request Chrome access.");
      grant = { controller: new AbortController(), turn, busy: false };
      this.grants.set(chat, grant);
    }
    const lease = grant;
    lease.turn = turn;
    lease.busy = true;
    const signal = AbortSignal.any([lease.controller.signal, turn]);
    try {
      if (!lease.browser) {
        const allowed = lease.approved === true || await this.approve(title, signal);
        signal.throwIfAborted();
        if (!allowed) throw new BrowserNotice("The user declined browser access for this chat.");
        lease.approved = true;
        const opened = await this.connect(() => {
          if (this.grants.get(chat) === lease) this.end(chat);
        }, signal, title);
        if (signal.aborted) { await opened.disconnect(); signal.throwIfAborted(); }
        lease.browser = opened;
        this.changed();
      }
      const text = await lease.browser.act(action, signal);
      signal.throwIfAborted();
      this.detachLater(chat, lease);
      return text;
    } catch (error) {
      if (signal.aborted) throw new Error("Browser action stopped.");
      if (error instanceof BrowserNotice) throw error;
      // Driver errors can echo form inputs, navigation URLs, and matching DOM elements.
      throw new Error(lease.browser ? "The browser action could not finish. Read the page again." : "Could not connect to Chrome. Check Browser access in Settings.");
    } finally {
      lease.busy = false;
      if (!lease.browser && !lease.approved && this.grants.get(chat) === lease) this.end(chat);
    }
  }
  async close(): Promise<void> {
    this.closed = true;
    this.endAll();
    await Promise.allSettled([this.saving, ...this.pending]);
  }
}
