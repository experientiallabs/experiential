import { randomBytes } from "node:crypto";
import { setTimeout as delay } from "node:timers/promises";
import { OAuthCallbackServer, startAuthorization } from "@earendil-works/pi-mcp/oauth";
import slackApp from "../../slack-app-manifest.json";
import type { BuiltinConnectorId as ConnectorId } from "../shared.js";

const slackScopes = slackApp.oauth_config.scopes;
const slackRequiredScopes = slackScopes.user.filter(scope => !slackScopes.user_optional.includes(scope));
export const slackPrivateSearchScopes = slackScopes.user_optional.filter(scope => scope.startsWith("search:read."));
const slackRedirect = new URL(slackApp.oauth_config.redirect_urls[0]!);
const slackAuthorize = "https://slack.com/oauth/v2_user/authorize";
const slackToken = "https://slack.com/api/oauth.v2.user.access";
const githubToken = "https://github.com/login/oauth/access_token";

interface SlackAccount { teamId: string; userId: string }
export interface Grant {
  clientId: string;
  accessToken: string;
  refreshToken?: string;
  expiresAt?: number;
  label: string;
  scopes?: string[];
  slackAccount?: SlackAccount;
}
type Fields = Record<string, unknown>;
export type OpenSignIn = (url: string) => Promise<void>;

export function isSlackAccount(value: unknown): value is SlackAccount {
  if (!value || typeof value !== "object") return false;
  const { teamId, userId } = value as Partial<SlackAccount>;
  return typeof teamId === "string" && /^T[A-Z0-9]+$/.test(teamId)
    && typeof userId === "string" && /^[UW][A-Z0-9]+$/.test(userId);
}

export class SlackIdentityError extends Error {}

function verifiedSlackAccount(value: unknown): SlackAccount {
  if (!isSlackAccount(value)) throw new SlackIdentityError("Slack could not verify your account and workspace. Reconnect in Settings.");
  return value;
}

function checkSlackTokenIdentity(fields: Fields, account: SlackAccount): void {
  const team = fields.team as { id?: unknown } | null | undefined;
  if ((team !== undefined && team?.id !== account.teamId) || (fields.user_id !== undefined && fields.user_id !== account.userId)) {
    throw new SlackIdentityError("The Slack account or workspace changed. Reconnect in Settings.");
  }
}

async function request(url: string, signal: AbortSignal, fetcher: typeof fetch, init: RequestInit): Promise<Fields> {
  const response = await fetcher(url, { ...init, redirect: "error", signal: AbortSignal.any([signal, AbortSignal.timeout(15_000)]) });
  if (!response.ok) throw new Error("The provider could not complete the request (HTTP " + response.status + ").");
  return await response.json() as Fields;
}
function post(url: string, fields: Record<string, string>, signal: AbortSignal, fetcher: typeof fetch) {
  return request(url, signal, fetcher, { method: "POST", headers: { Accept: "application/json" }, body: new URLSearchParams(fields) });
}
function readGrant(fields: Fields, clientId: string, label: string): Grant {
  if (typeof fields.access_token !== "string" || !fields.access_token || fields.ok === false) {
    throw new Error("The provider declined authorization. Check the app settings and reconnect.");
  }
  return { clientId, label, accessToken: fields.access_token,
    ...(typeof fields.scope === "string" ? { scopes: fields.scope.split(/[\s,]+/).filter(Boolean) } : {}),
    ...(typeof fields.refresh_token === "string" ? { refreshToken: fields.refresh_token } : {}),
    ...(typeof fields.expires_in === "number" ? { expiresAt: Date.now() + fields.expires_in * 1000 } : {}) };
}
async function githubLogin(clientId: string, open: OpenSignIn, showCode: (code: string) => void, signal: AbortSignal, fetcher: typeof fetch) {
  const challenge = await post("https://github.com/login/device/code", { client_id: clientId }, signal, fetcher);
  if (typeof challenge.device_code !== "string" || typeof challenge.user_code !== "string" || challenge.verification_uri !== "https://github.com/login/device") {
    throw new Error("GitHub could not start device sign-in. Check the client ID and enable device flow for the GitHub App.");
  }
  const expires = Date.now() + Math.min(900, Number(challenge.expires_in) || 900) * 1000;
  let interval = Math.max(1, Number(challenge.interval) || 5);
  showCode(challenge.user_code);
  await open("https://github.com/login/device");
  while (Date.now() < expires) {
    await delay(interval * 1000, undefined, { signal });
    const fields = await post(githubToken, { client_id: clientId, device_code: challenge.device_code, grant_type: "urn:ietf:params:oauth:grant-type:device_code" }, signal, fetcher);
    if (fields.error === "authorization_pending") continue;
    if (fields.error === "slow_down") { interval += 5; continue; }
    return readGrant(fields, clientId, "GitHub");
  }
  throw new Error("The GitHub device code expired. Connect again for a new code.");
}
async function slackLogin(clientId: string, open: OpenSignIn, signal: AbortSignal, fetcher: typeof fetch) {
  const callback = await OAuthCallbackServer.listen({ host: "127.0.0.1", redirectHost: slackRedirect.hostname, port: Number(slackRedirect.port), path: slackRedirect.pathname, timeoutMs: 300_000 });
  const state = randomBytes(32).toString("base64url");
  const close = () => { void callback.close().catch(() => {}); };
  signal.addEventListener("abort", close, { once: true });
  try {
    signal.throwIfAborted();
    const auth = await startAuthorization("https://slack.com", {
      metadata: { issuer: "https://slack.com", authorization_endpoint: slackAuthorize, token_endpoint: slackToken, response_types_supported: ["code"], code_challenge_methods_supported: ["S256"] },
      clientInformation: { client_id: clientId }, redirectUrl: callback.redirectUrl, scope: slackScopes.user.join(","), state
    });
    const pending = callback.waitForCallback(state, slackRedirect.pathname);
    void pending.catch(() => {});
    signal.throwIfAborted();
    await open(auth.authorizationUrl.href);
    const { code } = await pending;
    const fields = await post(slackToken, { client_id: clientId, code, grant_type: "authorization_code", code_verifier: auth.codeVerifier, redirect_uri: callback.redirectUrl }, signal, fetcher);
    const grant = readGrant(fields, clientId, "Slack");
    if (grant.scopes) {
      const approved = new Set(grant.scopes);
      const missing = slackRequiredScopes.filter(scope => !approved.has(scope));
      if (missing.length) throw new Error("Slack did not grant these user scopes: " + missing.join(", ") + ".");
    }
    const headers = { Accept: "application/json", Authorization: "Bearer " + grant.accessToken };
    const profile = await request("https://slack.com/api/auth.test", signal, fetcher, { method: "POST", headers });
    if (profile.ok !== true || typeof profile.team !== "string" || typeof profile.user !== "string") {
      throw new Error("Slack could not verify your account and workspace. Reconnect in Settings.");
    }
    const slackAccount = verifiedSlackAccount({ teamId: profile.team_id, userId: profile.user_id });
    checkSlackTokenIdentity(fields, slackAccount);
    return { ...grant, slackAccount, label: profile.team + " · " + profile.user };
  } finally {
    signal.removeEventListener("abort", close);
    await callback.close().catch(() => {});
  }
}

export async function authorizeConnector(id: ConnectorId, clientId: string, open: OpenSignIn, showCode: (code: string) => void, signal: AbortSignal, fetcher = fetch): Promise<Grant> {
  if (id === "slack") return slackLogin(clientId, open, signal, fetcher);
  const grant = await githubLogin(clientId, open, showCode, signal, fetcher);
  const headers = { Accept: "application/json", Authorization: "Bearer " + grant.accessToken };
  const profile = await request("https://api.github.com/user", signal, fetcher, { method: "GET", headers });
  if (typeof profile.login === "string") return { ...grant, label: "@" + profile.login };
  throw new Error("GitHub could not verify which account was connected.");
}

export async function refreshGrant(id: ConnectorId, grant: Grant, signal: AbortSignal, fetcher = fetch): Promise<Grant> {
  if (!grant.refreshToken) throw new Error("Your connector session expired. Reconnect in Settings.");
  const slackAccount = id === "slack" ? verifiedSlackAccount(grant.slackAccount) : undefined;
  const fields = await post(id === "github" ? githubToken : slackToken, { client_id: grant.clientId, grant_type: "refresh_token", refresh_token: grant.refreshToken }, signal, fetcher);
  const renewed = readGrant(fields, grant.clientId, grant.label);
  if (slackAccount) {
    // Slack can omit identity fields when rotating the same user's refresh token.
    checkSlackTokenIdentity(fields, slackAccount);
    renewed.slackAccount = slackAccount;
  }
  return { ...renewed, scopes: renewed.scopes ?? grant.scopes, refreshToken: renewed.refreshToken ?? grant.refreshToken };
}
