import { randomUUID } from "node:crypto";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import type { Conversation } from "../../shared.js";
import type { DesktopStatus } from "../crew/computer/desktop-api.js";
import { StubDesktopHost } from "../crew/computer/desktop-stub.js";
import { CliDesktopHost } from "../crew/computer/desktop-host.js";
import { setSandboxIsolation } from "../crew/computer/sandbox.js";
import { CrewRosterStore, type CrewHost } from "../crew.js";
import { CrewFeatureHost } from "./host.js";
import { createSandboxDesktopFeature, desktopHostFor, type DesktopElectron } from "./sandbox-desktop.js";

let root: string;
let roster: CrewRosterStore;
let handlers: Map<string, (...args: unknown[]) => unknown>;
const conversations = new Map<string, Conversation>();
beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), "crew-desktop-"));
  handlers = new Map();
  const host: CrewHost = {
    store: {
      newConversation: async () => {
        const conversation: Conversation = { id: randomUUID(), title: "New conversation", workspace: root, updatedAt: 0, runs: [], connectors: [] };
        conversations.set(conversation.id, conversation);
        return conversation;
      },
      get: (id) => conversations.get(id)!, save: async () => {}, setConnectors: async (id) => conversations.get(id)!,
    },
    send: async (id) => conversations.get(id)!, deleteConversation: async (id) => { conversations.delete(id); },
    connectedAccounts: async () => [], confirm: async () => true,
  };
  roster = new CrewRosterStore(join(root, "crew"), host);
  await roster.load();
});
afterEach(async () => { setSandboxIsolation("per-bot"); await rm(root, { recursive: true, force: true }); });

async function start() {
  const host = new StubDesktopHost("127.0.0.1:1", 0);
  const electron = vi.fn(async (): Promise<DesktopElectron> => ({ BrowserWindow: class {} as never, session: { fromPartition: () => ({}) as never }, pickFolder: async () => "/Users/me/Notes", openPath: vi.fn(async () => {}) }));
  const created = createSandboxDesktopFeature({ host, electron, pageDir: root, idleCheckMs: 60_000_000 });
  const app = new CrewFeatureHost([created.feature], {
    root: join(root, "crew"), roster, emit: () => {}, listen: () => {}, handle: (channel, action) => { handlers.set(channel, action); },
    send: vi.fn(async () => conversations.values().next().value!), stop: vi.fn(async () => {}),
  });
  await app.start();
  const call = (name: string, ...args: unknown[]) => handlers.get(`desktop:crew-sandbox-desktop:${name}`)!(...args);
  const bot = await roster.saveBot(null, { name: "Nova", role: "Engineer", personality: "", model: "m", color: "green" });
  return { app, call, bot, host, created };
}

it("creates the bot's desktop in the computer feature's folder for it, and checks its arguments", async () => {
  const { call, bot, host } = await start();
  const status = await call("act", bot.id, "create") as DesktopStatus;
  expect(status.state).toBe("running");
  expect(status.folder).toBe(join(root, "crew", "computer", "sandbox", bot.id));
  expect(host.containers.size).toBe(1);
  await expect(Promise.resolve().then(() => call("act", bot.id, "explode"))).rejects.toThrow(/Unknown desktop action/);
  await expect(Promise.resolve().then(() => call("status", "nobody"))).rejects.toThrow(/no longer exists/);
  await expect(Promise.resolve().then(() => call("removeContainer", "../../etc"))).rejects.toThrow(/Choose a desktop/);
  expect(((await call("addFolder", bot.id, true)) as DesktopStatus).folders).toEqual([{ path: "/Users/me/Notes", readOnly: true }]);
  expect(((await call("setSettings", { idleMinutes: 15 })) as { settings: { idleMinutes: number } }).settings.idleMinutes).toBe(15);
});

it("gives the computer tools a driver for the bot's desktop, and removes the desktop with the bot", async () => {
  const { call, bot, host, created } = await start();
  await call("act", bot.id, "create");
  const driver = created.driverFor(bot.id);
  expect((await driver.permissions()).screen).toBe("granted");
  await created.feature.onRemoved?.("bot", bot, undefined as never);
  expect(host.containers.size).toBe(0);
});

it("simulates the runtime for tests, and otherwise uses Docker or Podman", () => {
  expect(desktopHostFor({ EXP_CODE_DESKTOP_SANDBOX: "stub" })).toBeInstanceOf(StubDesktopHost);
  expect(desktopHostFor({})).toBeInstanceOf(CliDesktopHost);
});
