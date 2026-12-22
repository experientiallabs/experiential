import { expect, it } from "vitest";
import { ArrivalWatcher } from "./arrival.js";
import { AutomationEngine } from "./engine.js";
import { AutomationStore } from "./store.js";
import { bot, fakeHost, memoryFiles } from "./test-support.js";

it("runs an arrival routine on the first return after its idle hours, once a day (GP-58)", async () => {
  const nova = bot("Nova");
  const roster = { bots: [nova], channels: [] };
  const store = new AutomationStore(memoryFiles());
  await store.load();
  const host = fakeHost(roster, Date.parse("2026-12-17T08:00:00Z"));
  const engine = new AutomationEngine(store, host);
  await store.create({ kind: "arrival", name: "Morning brief", instructions: "Brief me.", chat: { kind: "bot", id: nova.id }, timeZone: "UTC", arrival: { idleHours: 4 } }, roster, "user", host.now());
  const arrival = new ArrivalWatcher(store, engine, host.now);
  arrival.left();
  host.advance(2 * 3_600_000);
  expect(await arrival.arrived()).toBe(0);
  arrival.left();
  host.advance(5 * 3_600_000);
  expect(await arrival.arrived()).toBe(1);
  expect(host.sent[0]!.prompt).toContain("when the user came back to the app");
  host.busy.clear();
  arrival.left();
  host.advance(5 * 3_600_000);
  expect(await arrival.arrived()).toBe(0);
  engine.close();
});
