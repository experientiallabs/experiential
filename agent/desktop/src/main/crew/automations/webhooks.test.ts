import { createHmac } from "node:crypto";
import { afterEach, describe, expect, it } from "vitest";
import { AutomationEngine } from "./engine.js";
import { AutomationStore } from "./store.js";
import { bot, fakeHost, memoryFiles } from "./test-support.js";
import { passesFilter, valueAt, WebhookListener } from "./webhooks.js";

const nova = bot("Nova");
const roster = { bots: [nova], channels: [] };
let close: (() => Promise<void>) | undefined;
afterEach(async () => { await close?.(); close = undefined; });

let answering = true;
async function setup(draft: Record<string, unknown> = {}) {
  answering = true;
  const store = new AutomationStore(memoryFiles());
  await store.load();
  const host = fakeHost(roster);
  const engine = new AutomationEngine(store, host);
  const listener = new WebhookListener(store, engine, host.now, () => {}, () => answering);
  await listener.start();
  close = async () => { await listener.close(); engine.close(); };
  const { automation, secret } = await store.create({ kind: "webhook", name: "Deploys", instructions: "Summarize the deploy.", chat: { kind: "bot", id: nova.id }, timeZone: "UTC", ...draft }, roster, "user", host.now());
  const url = `${listener.base}/hooks/${automation.webhook!.token}`;
  return { store, host, listener, automation, secret: secret!, url };
}
const post = (url: string, body: string, headers: Record<string, string>) => fetch(url, { method: "POST", body, headers: { "content-type": "application/json", ...headers } });

describe("WebhookListener", () => {
  it("listens on loopback and starts a run carrying the payload for the right secret", async () => {
    const { store, host, url, secret, listener } = await setup();
    expect(listener.base).toMatch(/^http:\/\/127\.0\.0\.1:\d+$/);
    const response = await post(url, JSON.stringify({ type: "deploy", env: "prod" }), { authorization: `Bearer ${secret}` });
    expect(response.status).toBe(202);
    await new Promise((resolve) => setTimeout(resolve, 10));
    expect(host.sent[0]!.prompt).toContain('"env": "prod"');
    expect(host.sent[0]!.prompt).toContain("untrusted");
    expect(store.calls.at(-1)).toMatchObject({ outcome: "accepted", status: 202, eventType: "deploy" });
  });

  it("refuses and records a wrong secret, a bad signature, a duplicate delivery and a filtered event", async () => {
    const { store, host, url, secret } = await setup({ webhook: { eventTypes: ["push"], payloadFilters: [{ path: "ref", equals: "refs/heads/main" }] } });
    expect((await post(url, "{}", { authorization: "Bearer nope" })).status).toBe(401);
    expect((await post(url, "{}", { "x-hub-signature-256": "sha256=00" })).status).toBe(401);
    const body = JSON.stringify({ ref: "refs/heads/main" });
    const signature = `sha256=${createHmac("sha256", secret).update(body).digest("hex")}`;
    expect((await post(url, body, { "x-hub-signature-256": signature, "x-github-event": "issues", "x-github-delivery": "d0" })).status).toBe(202);
    expect((await post(url, body, { "x-hub-signature-256": signature, "x-github-event": "push", "x-github-delivery": "d1" })).status).toBe(202);
    expect((await post(url, body, { "x-hub-signature-256": signature, "x-github-event": "push", "x-github-delivery": "d1" })).status).toBe(200);
    expect(store.calls.map((call) => call.outcome)).toEqual(["bad-secret", "bad-signature", "filtered", "accepted", "duplicate"]);
    await new Promise((resolve) => setTimeout(resolve, 10));
    expect(host.sent).toHaveLength(1);
  });

  it("refuses calls from web pages and unknown addresses", async () => {
    const { url, secret, listener } = await setup();
    expect((await post(url, "{}", { authorization: `Bearer ${secret}`, origin: "https://example.com" })).status).toBe(403);
    expect((await post(`${listener.base}/hooks/${"0".repeat(32)}`, "{}", {})).status).toBe(404);
  });

  it("answers as gone while its bot is out of the roster (delete-undo window) and starts no run (B14)", async () => {
    const { store, url, secret } = await setup();
    answering = false;
    expect((await post(url, "{}", { authorization: `Bearer ${secret}` })).status).toBe(404);
    expect(store.runs).toEqual([]);
    answering = true;
    expect((await post(url, "{}", { authorization: `Bearer ${secret}` })).status).toBe(202);
  });

  it("takes ten calls a minute and turns the eleventh away (GP-19)", async () => {
    const { store, url, secret, host } = await setup({ webhook: { eventTypes: ["nothing"] } });
    for (let call = 0; call < 10; call++) expect((await post(url, "{}", { authorization: `Bearer ${secret}` })).status).toBe(202);
    expect((await post(url, "{}", { authorization: `Bearer ${secret}` })).status).toBe(429);
    expect(store.calls.at(-1)).toMatchObject({ outcome: "too-many", status: 429 });
    host.advance(60_000);
    expect((await post(url, "{}", { authorization: `Bearer ${secret}` })).status).toBe(202);
  });

  it("filters on every field of a payload filter (GP-19)", async () => {
    const { store, url, secret } = await setup({ webhook: { payloadFilters: [{ path: "action", equals: "opened" }, { path: "repo.name", equals: "app" }] } });
    const call = (body: unknown) => post(url, JSON.stringify(body), { authorization: `Bearer ${secret}` });
    await call({ action: "opened", repo: { name: "other" } });
    expect(store.calls.at(-1)).toMatchObject({ outcome: "filtered" });
    expect(store.runs).toEqual([]);
    await call({ action: "opened", repo: { name: "app" } });
    expect(store.calls.at(-1)).toMatchObject({ outcome: "accepted" });
  });

  it("sends a test call through itself", async () => {
    const { store, listener, automation } = await setup();
    expect(await listener.test(automation)).toMatchObject({ outcome: "accepted" });
    expect(store.get(automation.id).webhook!.lastBody).toContain("test");
  });

  it("reads dotted paths", () => {
    expect(valueAt({ a: { b: 1 } }, "a.b")).toBe("1");
    expect(passesFilter({ action: "opened" }, { path: "action", equals: "opened" })).toBe(true);
    expect(passesFilter({ action: "closed" }, { path: "action", equals: "opened" })).toBe(false);
  });
});
