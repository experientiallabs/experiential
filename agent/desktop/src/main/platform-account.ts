import { createHash } from "node:crypto";
import { isHostedKey, verifyKey } from "../../../src/auth/login.js";
import { PLATFORM_DEFAULT_URL } from "../../../src/auth/loopback.js";
import { HOSTED_GATEWAY_BASE_URL } from "../../../src/gateway/config.js";
import { clearModelCache } from "../../../src/gateway/models.js";
import type { PlatformAccount } from "../shared.js";
import { desktopEnvironment } from "./connection.js";
import { DesktopCredentials, type AccountBinding, type DesktopLogin } from "./credentials.js";

const REVOCATION_WARNING = "The platform could not confirm revocation of the EXP Code Desktop key. Open API Keys in the original organization and revoke it.";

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
  private checkedBinding = false;
  private queue: Promise<unknown> = Promise.resolve();

  constructor(env: NodeJS.ProcessEnv, private store: DesktopCredentials,
    private fetch: (url: string, options: RequestInit) => Promise<Response>,
    private changed: (identityChanged: boolean) => void, private endBrowserSession: () => Promise<void>,
    private warn: (message: string) => void) {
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

  private async observe(warn = this.warn): Promise<PlatformAccount | null> {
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
    }
    if (changed || !this.checkedBinding) {
      let saved: DesktopLogin | null;
      try { saved = await this.store.read(); }
      catch {
        // A locked store on startup can be unlocked later. A confirmed identity
        // change must still disconnect the previous user on this device.
        if (changed && previous) { warn(REVOCATION_WARNING); await this.store.clear(); }
        return account;
      }
      this.checkedBinding = true;
      if (saved?.binding && !this.matches(saved, account)) {
        const warning = await this.retire(saved.binding, account);
        await this.store.clear();
        if (warning) warn(warning);
      } else if (changed && previous && !saved?.binding) { await this.store.clear(); }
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
      const old = await this.store.read().catch(() => {
        this.warn(REVOCATION_WARNING);
        return null;
      });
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
        const warning = await this.retire(binding, this.current);
        if (warning) this.warn(warning);
        throw error;
      }
      if (old?.binding && old.binding.keyId !== binding.keyId) {
        const warning = await this.retire(old.binding, account);
        if (warning) this.warn(warning);
      }
    });
  }

  /** A lost session or membership can leave the remote key active after the local copy is cleared. */
  private async retire(binding: AccountBinding, account: PlatformAccount | null): Promise<string | null> {
    if (binding.origin !== this.origin || binding.userId !== account?.userId || binding.sessionId !== account.sessionId) {
      return REVOCATION_WARNING;
    }
    try {
      const response = await this.request(`/api/keys/${encodeURIComponent(binding.keyId)}`, { method: "DELETE" });
      // The key endpoint returns 409 for an already-revoked key. Its 404 also
      // covers keys hidden from the current member, so revocation is unconfirmed.
      return response.ok || response.status === 409 ? null : REVOCATION_WARNING;
    } catch { return REVOCATION_WARNING; }
  }

  /** The sidebar starts a normal website sign-out. Revoke the local grant while its session still exists. */
  beforeWebsiteSignOut(): Promise<void> {
    return this.serialized(async () => {
      const account = await this.observe();
      const saved = await this.store.read();
      if (saved?.binding) {
        const warning = await this.retire(saved.binding, account);
        await this.store.clear();
        clearModelCache();
        if (warning) this.warn(warning);
      }
    });
  }

  logout(): Promise<string | null> {
    return this.serialized(async () => {
      let warning: string | null = null;
      try {
        const account = await this.observe((message) => { warning = message; });
        const saved = await this.store.read();
        if (saved?.binding) warning = await this.retire(saved.binding, account) ?? warning;
        if (account && !(await this.request("/api/desktop/session", { method: "DELETE" })).ok) throw new Error();
      } catch {
        warning = "Signed out on this computer. " + REVOCATION_WARNING;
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
