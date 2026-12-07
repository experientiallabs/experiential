import { createHash } from "node:crypto";
import { isHostedKey, verifyKey } from "../../../src/auth/login.js";
import { PLATFORM_DEFAULT_URL } from "../../../src/auth/loopback.js";
import { HOSTED_GATEWAY_BASE_URL } from "../../../src/gateway/config.js";
import { clearModelCache } from "../../../src/gateway/models.js";
import type { PlatformAccount } from "../shared.js";
import { desktopEnvironment } from "./connection.js";
import { DesktopCredentials, type DesktopLogin } from "./credentials.js";

/** Platform cookies belong to one isolated Chromium session. Only main calls this endpoint. */
export function trustedEndpoint(value: string): URL {
  const url = new URL(value);
  const loopback = ["127.0.0.1", "[::1]", "localhost"].includes(url.hostname);
  if (url.username || url.password || url.search || url.hash || (url.protocol !== "https:" && !(loopback && url.protocol === "http:"))) {
    throw new Error("Use HTTPS or a loopback development server.");
  }
  return url;
}

function accountData(value: unknown): PlatformAccount {
  if (!value || typeof value !== "object") throw new Error("Invalid platform session.");
  const a = value as PlatformAccount;
  if (!a.userId || typeof a.userId !== "string" || !a.sessionId || typeof a.sessionId !== "string" ||
      (a.email !== null && typeof a.email !== "string") ||
      (a.organization !== null && (!a.organization || !a.organization.id || typeof a.organization.id !== "string" ||
        typeof a.organization.name !== "string"))) throw new Error("Invalid platform session.");
  return { userId: a.userId, sessionId: a.sessionId, email: a.email,
    organization: a.organization && { id: a.organization.id, name: a.organization.name } };
}

function sameSession(a: PlatformAccount | null, b: PlatformAccount | null): boolean {
  return a?.userId === b?.userId && a?.sessionId === b?.sessionId && a?.organization?.id === b?.organization?.id;
}

export class PlatformAccountSession {
  readonly origin: string;
  private gateway: string;
  current: PlatformAccount | null = null;
  private queue: Promise<unknown> = Promise.resolve();

  constructor(env: NodeJS.ProcessEnv, private store: DesktopCredentials,
    private fetch: (url: string, options: RequestInit) => Promise<Response>,
    private changed: (identityChanged: boolean) => void, private endBrowserSession: () => Promise<void>) {
    const config = desktopEnvironment(env);
    this.origin = trustedEndpoint(config.EXP_PLATFORM_URL!).origin;
    this.gateway = trustedEndpoint(config.EXP_CODE_BASE_URL!).href.replace(/\/$/, "");
    if (this.origin === new URL(PLATFORM_DEFAULT_URL).origin && this.gateway !== HOSTED_GATEWAY_BASE_URL) {
      throw new Error("The hosted platform requires the Experiential gateway. Configure both endpoints for a development deployment.");
    }
  }

  get owner(): string | null {
    const a = this.current;
    if (!a?.organization) return null;
    return createHash("sha256").update(JSON.stringify([this.origin, a.userId, a.organization.id])).digest("hex");
  }

  private serialized<T>(fn: () => Promise<T>): Promise<T> {
    const work = this.queue.then(fn, fn);
    this.queue = work.catch(() => {});
    return work;
  }

  private request(path: string, options: RequestInit = {}) {
    return this.fetch(this.origin + path, { ...options, credentials: "include", redirect: "error", cache: "no-store",
      signal: AbortSignal.timeout(12_000), headers: { "x-exp-code-desktop": "1", "content-type": "application/json" } });
  }

  private async observe(): Promise<PlatformAccount | null> {
    const response = await this.request("/api/desktop/session").catch(() => {
      throw new Error("Could not reach the Experiential platform. Check your connection and try again.");
    });
    if (!response.ok && response.status !== 401 && response.status !== 403) {
      throw new Error(`Could not check the platform session (HTTP ${response.status}).`);
    }
    const account = response.ok ? accountData(await response.json()) : null;
    const previous = this.current;
    const changed = !sameSession(previous, account);
    this.current = account;
    if (changed || previous?.email !== account?.email || previous?.organization?.name !== account?.organization?.name) {
      if (changed) clearModelCache();
      this.changed(changed);
      if (changed && previous) {
        // An organization switch can still revoke this installation's old grant using
        // the same member session. Never attempt that operation under a different user.
        if (account?.userId === previous.userId && account.sessionId === previous.sessionId) {
          const old = await this.store.read().catch(() => null);
          if (old?.binding && this.matches(old, previous)) await this.revoke(old.binding.keyId).catch(() => {});
        }
        await this.store.clear();
      }
    }
    return account;
  }

  refresh() { return this.serialized(() => this.observe()); }

  private matches(login: DesktopLogin | null, account: PlatformAccount | null): boolean {
    const b = login?.binding;
    return !!(account?.organization && b && b.origin === this.origin && b.userId === account.userId &&
      b.orgId === account.organization.id && b.sessionId === account.sessionId);
  }

  credentials(): Promise<DesktopLogin | null> {
    return this.serialized(async () => {
      const account = await this.observe();
      if (!account?.organization) return null;
      const saved = await this.store.read();
      return this.matches(saved, account) ? saved : null;
    });
  }

  authorize(expected: PlatformAccount): Promise<void> {
    return this.serialized(async () => {
      const account = await this.observe();
      if (!account?.organization || !sameSession(account, expected)) throw new Error("The platform account changed. Check the account and try again.");
      await this.store.requireEncryption();
      const old = await this.store.read().catch(() => null);
      const { sessionId, userId, organization: { id: orgId } } = account;
      const mint = await this.request("/api/desktop/session", { method: "POST", body: JSON.stringify({ userId, orgId, sessionId }) });
      if (!mint.ok) throw new Error(`Could not connect this organization to Chat (HTTP ${mint.status}).`);
      const key = await mint.json() as { secret?: unknown; apiKey?: { id?: unknown } };
      if (typeof key.secret !== "string" || !isHostedKey(key.secret) || typeof key.apiKey?.id !== "string" || !key.apiKey.id) {
        throw new Error("The platform did not return a desktop credential.");
      }
      const binding = { origin: this.origin, userId, orgId, sessionId, keyId: key.apiKey.id };
      const login = { hostedKey: key.secret, keyName: "EXP Code Desktop", baseUrl: this.gateway, savedAt: new Date().toISOString(), binding };
      try {
        await verifyKey(this.gateway, key.secret);
        if (!sameSession(await this.observe(), account)) throw new Error("The platform account changed during sign-in.");
        await this.store.save(login);
      } catch (error) {
        await this.revoke(binding.keyId).catch(() => {});
        throw error;
      }
      if (old?.binding && this.matches(old, account) && old.binding.keyId !== binding.keyId) await this.revoke(old.binding.keyId).catch(() => {});
    });
  }

  private async revoke(keyId: string): Promise<void> {
    const result = await this.request(`/api/keys/${encodeURIComponent(keyId)}`, { method: "DELETE" });
    if (!result.ok && ![404, 409].includes(result.status)) throw new Error("Could not revoke the desktop key.");
  }

  /** The sidebar starts a normal website sign-out. Revoke the local grant while its session still exists. */
  beforeWebsiteSignOut(): Promise<void> {
    return this.serialized(async () => {
      const account = await this.observe();
      const saved = await this.store.read();
      if (saved?.binding && this.matches(saved, account)) {
        await this.revoke(saved.binding.keyId);
        await this.store.clear();
        clearModelCache();
      }
    });
  }

  logout(): Promise<string | null> {
    return this.serialized(async () => {
      let warning: string | null = null;
      const saved = await this.store.read().catch(() => null);
      try {
        const account = await this.observe();
        if (saved?.binding && this.matches(saved, account)) {
          await this.revoke(saved.binding.keyId).catch(() => { warning = "Signed out on this computer. Check the desktop key in your platform API keys."; });
        }
        if (account && !(await this.request("/api/desktop/session", { method: "DELETE" })).ok) throw new Error();
      } catch {
        warning = "Signed out on this computer. The platform could not confirm revocation. Check the desktop key in your platform API keys.";
      }
      try { await this.endBrowserSession(); }
      finally {
        this.current = null;
        clearModelCache();
        this.changed(true);
        await this.store.clear();
      }
      return warning;
    });
  }
}
