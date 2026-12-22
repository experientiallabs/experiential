import { afterEach, expect, it } from "vitest";
import { AutomationEngine } from "./engine.js";
import { EventBus } from "./events.js";
import { AutomationStore } from "./store.js";
import { bot, fakeHost, memoryFiles } from "./test-support.js";
import { WebhookListener } from "./webhooks.js";

const nova = bot("Nova");
const roster = { bots: [nova], channels: [] };
let close: (() => Promise<void>) | undefined;
afterEach(async () => { await close?.(); close = undefined; });

it("runs the automations of an event's name once per id, and takes loopback POSTs with the events secret (GP-20)", async () => {
  const store = new AutomationStore(memoryFiles());
  await store.load();
  const host = fakeHost(roster);
  const engine = new AutomationEngine(store, host);
  const events = new EventBus(store, engine, host.now, () => {});
  const listener = new WebhookListener(store, engine, host.now, () => {}, () => true, events);
  await listener.start();
  close = async () => { await listener.close(); engine.close(); };
  await store.create({ kind: "event", name: "Deploys", instructions: "Report it.", chat: { kind: "bot", id: nova.id }, timeZone: "UTC", eventName: "Deploy.Done" }, roster, "user", host.now());
  expect(await events.emit("deploy.done", { id: "d1", data: { sha: "abc" } })).toEqual({ started: 1, duplicate: false, full: 0 });
  expect(host.sent[0]!.prompt).toContain('"sha": "abc"');
  expect(await events.emit("deploy.done", { id: "d1" })).toMatchObject({ duplicate: true });
  host.advance(8 * 86_400_000);
  host.busy.clear();
  expect(await events.emit("deploy.done", { id: "d1" })).toMatchObject({ started: 1 });
  const post = (secret: string, key: string) => fetch(`${listener.base}/events/deploy.done`, { method: "POST", headers: { authorization: `Bearer ${secret}`, "idempotency-key": key, "content-type": "application/json" }, body: "{}" });
  expect((await post("wrong", "k1")).status).toBe(401);
  const secret = await store.eventsSecret();
  expect((await post(secret, "k1")).status).toBe(202);
  expect((await post(secret, "k1")).status).toBe(200);
});
