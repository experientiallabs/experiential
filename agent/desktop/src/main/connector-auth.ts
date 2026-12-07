import { randomBytes } from "node:crypto";
import { setTimeout as delay } from "node:timers/promises";
import { OAuthCallbackServer, startAuthorization } from "@earendil-works/pi-mcp/oauth";
import type { ConnectorId } from "../shared.js";

export const slackScopes = ["search:read.public", "channels:history", "channels:read", "chat:write"];
const slackAuthorize = "https://slack.com/oauth/v2_user/authorize";
const slackToken = "https://slack.com/api/oauth.v2.user.access";
const githubToken = "https://github.com/login/oauth/access_token";

export interface Grant {
  clientId: string;
  accessToken: string;
  refreshToken?: string;
  expiresAt?: number;
  label: string;
}
type Fields = Record<string, unknown>;
export type OpenSignIn = (url: string) => Promise<void>;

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
  const callback = await OAuthCallbackServer.listen({ host: "127.0.0.1", redirectHost: "localhost", port: 43829, path: "/slack/callback", timeoutMs: 300_000 });
  const state = randomBytes(32).toString("base64url");
  const close = () => { void callback.close().catch(() => {}); };
  signal.addEventListener("abort", close, { once: true });
  try {
    signal.throwIfAborted();
    const auth = await startAuthorization("https://slack.com", {
      metadata: { issuer: "https://slack.com", authorization_endpoint: slackAuthorize, token_endpoint: slackToken, response_types_supported: ["code"], code_challenge_methods_supported: ["S256"] },
      clientInformation: { client_id: clientId }, redirectUrl: callback.redirectUrl, scope: slackScopes.join(" "), state
    });
    const pending = callback.waitForCallback(state, "/slack/callback");
    void pending.catch(() => {});
    signal.throwIfAborted();
    await open(auth.authorizationUrl.href);
    const { code } = await pending;
    const fields = await post(slackToken, { client_id: clientId, code, grant_type: "authorization_code", code_verifier: auth.codeVerifier, redirect_uri: callback.redirectUrl }, signal, fetcher);
    if (typeof fields.scope === "string") {
      const approved = new Set(fields.scope.split(/[\s,]+/));
      const missing = slackScopes.filter(scope => !approved.has(scope));
      if (missing.length) throw new Error("Slack did not grant these user scopes: " + missing.join(", ") + ".");
    }
    return readGrant(fields, clientId, "Slack");
  } finally {
    signal.removeEventListener("abort", close);
    await callback.close().catch(() => {});
  }
}

export async function authorizeConnector(id: ConnectorId, clientId: string, open: OpenSignIn, showCode: (code: string) => void, signal: AbortSignal, fetcher = fetch): Promise<Grant> {
  const grant = id === "github" ? await githubLogin(clientId, open, showCode, signal, fetcher) : await slackLogin(clientId, open, signal, fetcher);
  const headers = { Accept: "application/json", Authorization: "Bearer " + grant.accessToken };
  const profile = await request(id === "github" ? "https://api.github.com/user" : "https://slack.com/api/auth.test", signal, fetcher, { method: id === "github" ? "GET" : "POST", headers });
  if (id === "github" && typeof profile.login === "string") return { ...grant, label: "@" + profile.login };
  if (id === "slack" && profile.ok === true && typeof profile.team === "string" && typeof profile.user === "string") return { ...grant, label: profile.team + " · " + profile.user };
  throw new Error("The provider could not verify which account was connected.");
}

export async function refreshGrant(id: ConnectorId, grant: Grant, signal: AbortSignal, fetcher = fetch): Promise<Grant> {
  if (!grant.refreshToken) throw new Error("Your connector session expired. Reconnect in Settings.");
  const fields = await post(id === "github" ? githubToken : slackToken, { client_id: grant.clientId, grant_type: "refresh_token", refresh_token: grant.refreshToken }, signal, fetcher);
  const renewed = readGrant(fields, grant.clientId, grant.label);
  return { ...renewed, refreshToken: renewed.refreshToken ?? grant.refreshToken };
}
