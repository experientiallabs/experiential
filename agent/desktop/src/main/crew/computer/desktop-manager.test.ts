import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import type { DesktopSettings } from "./desktop-api.js";
import { DesktopManager, homeVolume, IDLE_NOTE, MAX_DESKTOPS, SHARED_KEY, type DesktopManagerDeps } from "./desktop-manager.js";
import { StubDesktopHost } from "./desktop-stub.js";
import { containerFor, sandboxIsolation, setSandboxIsolation } from "./sandbox.js";

let root: string;
beforeEach(async () => { root = await mkdtemp(join(tmpdir(), "desktops-")); });
afterEach(async () => { setSandboxIsolation("per-bot"); await rm(root, { recursive: true, force: true }); });

function setup(options: { available?: boolean; picked?: string | null } = {}) {
  const host = new StubDesktopHost("127.0.0.1:1", 0, options.available ?? true);
  const removeVolume = vi.spyOn(host, "removeVolume");
  let clock = 1_000_000;
  const saved: DesktopSettings[] = [];
  const open = new Set<string>();
  const events: string[] = [];
  const deps: DesktopManagerDeps = {
    host, folderFor: (key) => join(root, key), save: async (settings) => { saved.push(settings); }, emit: (name) => events.push(name),
    botName: (id) => ({ nova: "Nova", ash: "Ash" } as Record<string, string>)[id] ?? null,
    viewers: {
      open: vi.fn(async (panes, _title, closed) => { for (const pane of panes) open.add(pane.key); viewerClosed = () => { for (const pane of panes) open.delete(pane.key); closed(); }; return true; }),
      close: (key) => { if (open.has(key)) viewerClosed?.(); }, isOpen: (key) => open.has(key),
    },
    relay: { start: async () => 4000, grant: vi.fn(() => "token-123456789012345"), revoke: vi.fn(), revokeTarget: vi.fn() },
    pickFolder: async () => options.picked ?? null, openPath: vi.fn(async () => {}),
    now: () => clock, readyWaitMs: 1000, pollMs: 1,
  };
  let viewerClosed: (() => void) | null = null;
  const manager = new DesktopManager(deps);
  manager.load({});
  return { manager, host, deps, saved, events, removeVolume, advance: (ms: number) => { clock += ms; } };
}

it("builds the image on first use, then creates the bot's desktop with its folder, a home volume, limits and a password", async () => {
  const { manager, host } = setup();
  expect(await manager.status("nova")).toMatchObject({ state: "not-created", imageBuilt: false, runtime: { name: "docker" } });
  const status = await manager.act("nova", "create");
  expect(status).toMatchObject({ state: "running", ready: true, imageBuilt: true, problems: [], folder: join(root, "nova") });
  const facts = (await host.inspect("exp-crew-nova"))!;
  expect(facts.labels).toEqual({ "exp-code.crew": "1", "exp-code.crew.desktop": manager.image, "exp-code.crew.key": "nova" });
  expect(facts.mounts.map((mount) => mount.destination)).toEqual(["/work", "/home/desk"]);
  expect(facts.mounts[1]!.name).toBe(homeVolume("nova"));
  expect(facts.env.EXP_VNC_PASSWORD).toMatch(/^[A-Za-z0-9_-]{8}$/);
  expect(facts.published).toEqual([]);
  await expect(manager.act("nova", "create")).rejects.toThrow(/already exists/);
});

it("replace keeps the folder and sign-ins (the home volume); delete removes the sign-ins", async () => {
  const { manager, host, removeVolume } = setup();
  await manager.act("nova", "create");
  const before = (await host.inspect("exp-crew-nova"))!.env.EXP_VNC_PASSWORD;
  expect((await manager.act("nova", "replace")).state).toBe("running");
  expect(removeVolume).not.toHaveBeenCalled();
  expect((await host.inspect("exp-crew-nova"))!.env.EXP_VNC_PASSWORD).not.toBe(before);
  expect((await manager.act("nova", "stop")).state).toBe("stopped");
  expect((await manager.act("nova", "start")).state).toBe("running");
  expect((await manager.act("nova", "remove")).state).toBe("not-created");
  expect(removeVolume).toHaveBeenCalledWith(homeVolume("nova"));
});

it("names problems: no desktop in an old sandbox, an out of date image, missing limits, a port open to the network, a failed start", async () => {
  const { manager, host } = setup();
  await manager.act("nova", "create");
  const facts = host.containers.get("exp-crew-nova")!;
  facts.labels["exp-code.crew.desktop"] = "exp-crew-desktop:old";
  facts.memory = 0;
  facts.published = ["0.0.0.0"];
  const status = await manager.status("nova");
  expect(status.problems).toEqual(expect.arrayContaining([expect.stringMatching(/Out of date image/), expect.stringMatching(/safety limits/), expect.stringMatching(/open to the network/)]));
  facts.running = false; facts.status = "exited"; facts.exitCode = 1; facts.error = "port is busy";
  expect((await manager.status("nova"))).toMatchObject({ state: "needs-attention" });
  expect((await manager.status("nova")).problems).toContain("Didn't start: port is busy.");
  delete facts.labels["exp-code.crew.desktop"];
  expect((await manager.status("nova")).problems[0]).toMatch(/no desktop yet/);
  host.containers.set("exp-crew-ash", { ...facts, name: "exp-crew-ash", labels: {} });
  expect(await manager.status("ash")).toMatchObject({ state: "not-managed" });
  await expect(manager.act("ash", "remove")).rejects.toThrow(/not made by this app/);
  await expect(manager.removeContainer("exp-crew-ash")).rejects.toThrow(/not made by this app/);
});

it("asks for a container app when none is running", async () => {
  const { manager } = setup({ available: false });
  expect(await manager.status("nova")).toMatchObject({ runtime: null, state: "not-created" });
  await expect(manager.act("nova", "create")).rejects.toThrow(/Open Docker, Podman or Apple's container/);
});

it("keeps at most four per-bot desktops and lists them by bot", async () => {
  const { manager } = setup();
  for (let index = 0; index < MAX_DESKTOPS; index++) await manager.act(`bot${index}`, "create");
  await expect(manager.act("one-more", "create")).rejects.toThrow(/Delete one first/);
  const overview = await manager.overview();
  expect(overview.rows).toHaveLength(MAX_DESKTOPS);
  expect(overview).toMatchObject({ max: MAX_DESKTOPS, imageBuilt: true });
  expect((await manager.removeContainer("exp-crew-bot0")).rows).toHaveLength(MAX_DESKTOPS - 1);
});

it("shares one desktop between every bot when isolation is shared, and the sandbox tool follows", async () => {
  const { manager, saved } = setup();
  await manager.setSettings({ isolation: "shared" });
  expect(sandboxIsolation()).toBe("shared");
  expect(containerFor("nova")).toBe("exp-crew-shared");
  expect(saved.at(-1)!.isolation).toBe("shared");
  const status = await manager.act("nova", "create");
  expect(status).toMatchObject({ key: SHARED_KEY, container: "exp-crew-shared", folder: join(root, SHARED_KEY) });
  expect((await manager.status("ash")).state).toBe("running");
  expect((await manager.overview()).rows[0]).toMatchObject({ owner: "Every bot" });
  await expect(manager.setSettings({ idleMinutes: 2 })).rejects.toThrow(/5 to 1,440/);
});

it("stops a desktop after the idle window, never while a bot works in it or a viewer is open", async () => {
  const { manager, advance } = setup();
  await manager.setSettings({ idleMinutes: 5 });
  await manager.act("nova", "create");
  manager.runStarted(["nova"]);
  advance(10 * 60_000);
  expect(await manager.idleTick()).toEqual([]);
  manager.runEnded(["nova"]);
  advance(4 * 60_000);
  expect(await manager.idleTick()).toEqual([]);
  await manager.openViewer("nova");
  advance(10 * 60_000);
  expect(await manager.idleTick()).toEqual([]);
  manager.closeViewer("nova");
  advance(6 * 60_000);
  expect(await manager.idleTick()).toEqual(["nova"]);
  expect(await manager.status("nova")).toMatchObject({ state: "stopped", note: IDLE_NOTE });
});

it("opens the viewer with a relay token and the desktop's password, starting a stopped desktop first", async () => {
  const { manager, deps, host } = setup();
  await manager.act("nova", "create");
  await manager.act("nova", "stop");
  await manager.openViewer("nova", true);
  expect((await host.inspect("exp-crew-nova"))!.running).toBe(true);
  const [panes, title] = (deps.viewers.open as ReturnType<typeof vi.fn>).mock.calls[0]!;
  expect(title).toBe("Nova's private desktop");
  expect(panes).toEqual([{ key: "nova", name: "Nova's private desktop", token: "token-123456789012345", password: (await host.inspect("exp-crew-nova"))!.env.EXP_VNC_PASSWORD, viewOnly: true }]);
  expect((await manager.status("nova"))).toMatchObject({ viewerOpen: true, inUse: true });
  await expect(manager.openViewer("ash")).rejects.toThrow(/no private desktop yet/);
});

it("drives the desktop for the computer tools and pictures it for the panel", async () => {
  const { manager, host } = setup();
  const driver = manager.driverFor("nova");
  await expect(driver.permissions()).rejects.toThrow(/no private desktop yet/);
  await manager.act("nova", "create");
  expect((await driver.permissions()).screen).toBe("granted");
  await driver.click({ x: 10, y: 20 }, "left", 1, new AbortController().signal);
  expect(host.input.at(-1)).toEqual(["xdotool", "mousemove", "10", "20", "click", "--repeat", "1", "--delay", "80", "1"]);
  const first = (await manager.thumbnail("nova", null))!;
  expect(first.dataUrl).toMatch(/^data:image\/jpeg;base64,/);
  expect(await manager.thumbnail("nova", first.hash)).toBeNull();
});

it("shares extra folders read only by default and says when a replace is needed to apply them", async () => {
  const { manager, host } = setup({ picked: "/Users/me/Documents" });
  await manager.act("nova", "create");
  const added = (await manager.addFolder("nova", true))!;
  expect(added).toMatchObject({ folders: [{ path: "/Users/me/Documents", readOnly: true }], foldersApplied: false });
  const replaced = await manager.act("nova", "replace");
  expect(replaced.foldersApplied).toBe(true);
  expect(host.containers.get("exp-crew-nova")!.mounts.at(-1)).toMatchObject({ source: "/Users/me/Documents", destination: "/shared/Documents", rw: false });
  expect((await manager.setFolderAccess("nova", "/Users/me/Documents", false)).foldersApplied).toBe(false);
  expect((await manager.removeFolder("nova", "/Users/me/Documents")).folders).toEqual([]);
});

it("a removal cut short is finished at the next start from its saved receipt", async () => {
  const { manager, host, deps, saved, removeVolume } = setup();
  await manager.act("ash", "create");
  // The app quit after saving the receipt and before the container went away.
  const lifecycle = vi.spyOn(host, "lifecycle").mockRejectedValueOnce(new Error("quit"));
  await expect(manager.botRemoved("ash")).rejects.toThrow("quit");
  expect(saved.at(-1)!.pendingRemovals).toEqual(["ash"]);
  lifecycle.mockRestore();
  // Next start: the saved settings come back, and Ash is gone from the roster.
  const restarted = new DesktopManager({ ...deps, botName: (id) => id === "nova" ? "Nova" : null });
  restarted.load(saved.at(-1)!);
  expect(await restarted.resumeRemovals()).toEqual(["ash"]);
  expect(await host.inspect("exp-crew-ash")).toBeNull();
  expect(removeVolume).toHaveBeenCalledWith(homeVolume("ash"));
  expect(saved.at(-1)!.pendingRemovals).toBeUndefined();
  expect(restarted.current.pendingRemovals).toBeUndefined();
});

it("a pending removal of a bot that still exists is left alone", async () => {
  const { manager } = setup();
  manager.load({ pendingRemovals: ["nova"] });
  expect(await manager.resumeRemovals()).toEqual([]);
});
