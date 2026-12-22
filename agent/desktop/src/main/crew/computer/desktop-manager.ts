import { createHash, randomBytes } from "node:crypto";
import { access, mkdir } from "node:fs/promises";
import { basename } from "node:path";
import type { DesktopAction, DesktopInventoryRow, DesktopOverview, DesktopProgress, DesktopSettings, DesktopState, DesktopStatus, DesktopThumbnail, SharedFolder } from "./desktop-api.js";
import { SandboxDesktopDriver } from "./desktop-driver.js";
import { DESKTOP_HOME, DESKTOP_BASE_IMAGE, DESKTOP_DOCKERFILE, DESKTOP_READY_CHECK, desktopImageTag } from "./desktop-image.js";
import type { ContainerFacts, DesktopHost, DesktopRunSpec } from "./desktop-host.js";
import { SHARED_SANDBOX, sandboxName, setSandboxIsolation, type SandboxIsolation } from "./sandbox.js";
import type { ViewerPane } from "./viewer-window.js";

export const SHARED_KEY = "shared";
/** Per-bot desktops at once: each may use 4 GB and 2 CPUs. */
export const MAX_DESKTOPS = 4;
export const DESKTOP_MEMORY = "4g";
export const DESKTOP_CPUS = "2";
export const DEFAULT_DESKTOP_SETTINGS: DesktopSettings = { isolation: "per-bot", idleMinutes: 30, folders: {} };
export const IDLE_NOTE = "Stopped after inactivity to save resources.";
const READY_WAIT_MS = 60_000;
const NORMAL_EXIT = new Set([0, 130, 137, 143]);

/** What the manager needs around it; the feature module supplies Electron and the roster. */
export interface DesktopManagerDeps {
  host: DesktopHost;
  /** The durable host folder of a desktop key (mounted at /work). */
  folderFor(key: string): string;
  save(settings: DesktopSettings): Promise<void>;
  emit(name: string, payload?: unknown): void;
  /** A bot's name by id, or null when it no longer exists. */
  botName(id: string): string | null;
  viewers: { open(panes: ViewerPane[], title: string, closed: () => void): Promise<boolean>; close(key: string): void; isOpen(key: string): boolean };
  relay: { start(): Promise<number>; grant(target: string): string; revoke(token: string): void; revokeTarget(target: string): void };
  pickFolder(): Promise<string | null>;
  openPath(path: string): Promise<void>;
  now?: () => number;
  /** One minute of the idle setting, in ms (tests shorten it). */
  minuteMs?: number;
  dockerfile?: string;
  readyWaitMs?: number;
  pollMs?: number;
}

const pause = (ms: number, signal?: AbortSignal) => new Promise<void>((resolve, reject) => {
  if (signal?.aborted) { reject(new Error("Stopped.")); return; }
  const timer = setTimeout(resolve, ms);
  signal?.addEventListener("abort", () => { clearTimeout(timer); reject(new Error("Stopped.")); }, { once: true });
});
/** VNC passwords are eight characters. */
const vncPassword = () => randomBytes(6).toString("base64url").slice(0, 8);
export const homeVolume = (key: string) => `exp-crew-home-${key.replace(/[^a-z0-9]/gi, "").slice(0, 24).toLowerCase()}`;

/**
 * The private desktops: one Linux desktop per bot (or one for every bot), built from a local image,
 * started, stopped, replaced and deleted on request, stopped when idle, and shown in viewer windows.
 */
export class DesktopManager {
  private settings: DesktopSettings = structuredClone(DEFAULT_DESKTOP_SETTINGS);
  private readonly busy = new Map<string, { state: DesktopState; progress: DesktopProgress | null }>();
  private building: Promise<void> | null = null;
  private buildProgress: DesktopProgress | null = null;
  private readonly lastUse = new Map<string, number>();
  private readonly running = new Map<string, number>();
  private readonly notes = new Map<string, string>();
  readonly image: string;
  constructor(private readonly deps: DesktopManagerDeps) { this.image = desktopImageTag(deps.dockerfile ?? DESKTOP_DOCKERFILE); }

  private now(): number { return (this.deps.now ?? Date.now)(); }
  load(settings: Partial<DesktopSettings>): void {
    this.settings = { ...DEFAULT_DESKTOP_SETTINGS, ...settings, folders: { ...(settings.folders ?? {}) } };
    if (this.settings.isolation !== "shared") this.settings.isolation = "per-bot";
    setSandboxIsolation(this.settings.isolation);
  }
  get current(): DesktopSettings { return structuredClone(this.settings); }

  keyFor(botId: string): string { return this.settings.isolation === "shared" ? SHARED_KEY : botId; }
  containerOf(key: string): string { return key === SHARED_KEY ? SHARED_SANDBOX : sandboxName(key); }
  private owner(key: string | null): string | null { return key === SHARED_KEY ? "Every bot" : key ? this.deps.botName(key) : null; }
  private inUse(key: string): boolean { return (this.running.get(key) ?? 0) > 0 || this.deps.viewers.isOpen(key); }
  touch(key: string): void { this.lastUse.set(key, this.now()); }
  private changed(key: string): void { this.deps.emit("status", { key }); }
  private setBusy(key: string, state: DesktopState | null, progress: DesktopProgress | null = null): void {
    if (state) this.busy.set(key, { state, progress }); else this.busy.delete(key);
    this.deps.emit("progress", { key, state, progress });
    this.changed(key);
  }

  // Runs: a bot working in a desktop keeps it in use; the idle stop never stops it.
  runStarted(keys: string[]): void { for (const key of keys) { this.running.set(key, (this.running.get(key) ?? 0) + 1); this.touch(key); } }
  runEnded(keys: string[]): void {
    for (const key of keys) { const count = (this.running.get(key) ?? 1) - 1; if (count > 0) this.running.set(key, count); else this.running.delete(key); this.touch(key); }
  }

  private async ready(container: string): Promise<boolean> {
    const result = await this.deps.host.exec(container, ["sh", "-c", DESKTOP_READY_CHECK], { timeoutMs: 10_000 }).catch(() => null);
    return result?.code === 0;
  }
  private async waitReady(container: string, signal?: AbortSignal): Promise<boolean> {
    const until = this.now() + (this.deps.readyWaitMs ?? READY_WAIT_MS);
    while (this.now() < until) {
      if (await this.ready(container)) return true;
      await pause(this.deps.pollMs ?? 500, signal);
    }
    return this.ready(container);
  }

  /** Problems that a Replace (or a person) must fix, in plain words. */
  problems(facts: ContainerFacts, key: string, folderExists: boolean): string[] {
    const problems: string[] = [];
    if (!facts.labels["exp-code.crew.desktop"]) problems.push("This sandbox has no desktop yet. Replace it to add one; your files stay.");
    else if (facts.labels["exp-code.crew.desktop"] !== this.image) problems.push("Out of date image. Replace it to update; your files stay.");
    if (facts.published.some((address) => address !== "127.0.0.1" && address !== "::1")) problems.push("The viewer is open to the network. Replace it to close it.");
    if (!facts.memory) problems.push("Missing safety limits. Replace it to add them.");
    if (!folderExists || !facts.mounts.some((mount) => mount.destination === "/work" && mount.source)) problems.push("Missing durable folder. Replace it to restore it.");
    if (!facts.running && facts.status === "exited" && !NORMAL_EXIT.has(facts.exitCode) && !this.notes.has(key)) {
      problems.push(`Didn't start: ${facts.error || `exit code ${facts.exitCode}`}.`);
    }
    return problems;
  }

  private sharedMounts(key: string): { source: string; destination: string; readOnly: boolean }[] {
    const used = new Set<string>();
    return (this.settings.folders[key] ?? []).map((folder) => {
      const base = basename(folder.path).replace(/[^A-Za-z0-9._-]/g, "-") || "folder";
      let name = base;
      for (let index = 2; used.has(name); index++) name = `${base}-${index}`;
      used.add(name);
      return { source: folder.path, destination: `/shared/${name}`, readOnly: folder.readOnly };
    });
  }

  async status(botId: string): Promise<DesktopStatus> {
    const key = this.keyFor(botId);
    const container = this.containerOf(key);
    const runtime = await this.deps.host.detect();
    const folder = this.deps.folderFor(key);
    const folders = this.settings.folders[key] ?? [];
    const base: DesktopStatus = {
      key, container, isolation: this.settings.isolation, runtime: runtime && { name: runtime.name, version: runtime.version }, imageBuilt: false,
      image: this.image, baseImage: DESKTOP_BASE_IMAGE, state: "not-created", ready: false, inUse: this.inUse(key), viewerOpen: this.deps.viewers.isOpen(key),
      problems: [], folder, folders, foldersApplied: true, note: this.notes.get(key) ?? null, keepRunning: this.settings.keepRunning?.includes(key) === true, progress: this.busy.get(key)?.progress ?? null,
    };
    if (!runtime) return base;
    base.imageBuilt = await this.deps.host.imageExists(this.image);
    const busy = this.busy.get(key);
    const facts = await this.deps.host.inspect(container);
    if (busy) return { ...base, state: busy.state };
    if (!facts) return base;
    if (facts.labels["exp-code.crew"] !== "1") return { ...base, state: "not-managed", problems: [`A container named ${container} was not made by this app; it is left alone.`] };
    const folderExists = await access(folder).then(() => true, () => false);
    const problems = this.problems(facts, key, folderExists);
    const ready = facts.running && await this.ready(container);
    if (facts.running && !ready && !problems.length) problems.push("The desktop is not answering yet. Stop and start it, or replace it if this stays.");
    const mounted = facts.mounts.filter((mount) => mount.destination.startsWith("/shared/")).map((mount) => `${mount.source}:${mount.rw ? "rw" : "ro"}`).sort();
    const wanted = this.sharedMounts(key).map((mount) => `${mount.source}:${mount.readOnly ? "ro" : "rw"}`).sort();
    const state: DesktopState = facts.status === "paused" ? "paused" : facts.status === "restarting" ? "restarting" : facts.status === "removing" ? "removing"
      : facts.running ? "running" : problems.length ? "needs-attention" : "stopped";
    return { ...base, state, ready, problems, foldersApplied: mounted.join() === wanted.join() };
  }

  async overview(): Promise<DesktopOverview> {
    const runtime = await this.deps.host.detect();
    const rows: DesktopInventoryRow[] = [];
    if (runtime) {
      for (const container of await this.deps.host.list().catch(() => [])) {
        const facts = await this.deps.host.inspect(container);
        if (!facts) continue;
        const managed = facts.labels["exp-code.crew"] === "1";
        const key = managed ? facts.labels["exp-code.crew.key"] ?? null : null;
        const busy = key ? this.busy.get(key) : undefined;
        rows.push({ container, key, owner: this.owner(key), managed, inUse: key ? this.inUse(key) : false,
          state: busy?.state ?? (!managed ? "not-managed" : facts.status === "paused" ? "paused" : facts.running ? "running" : "stopped") });
      }
    }
    return { settings: this.current, runtime: runtime && { name: runtime.name, version: runtime.version }, host: this.deps.host.kind, image: this.image,
      baseImage: DESKTOP_BASE_IMAGE, imageBuilt: runtime ? await this.deps.host.imageExists(this.image) : false, building: this.buildProgress, rows, max: MAX_DESKTOPS };
  }

  async checkAgain(): Promise<DesktopOverview> { await this.deps.host.detect(true); this.deps.emit("overview"); return this.overview(); }

  buildCommand(runtime = "docker"): string { return `${runtime} build --tag ${this.image} <folder with the desktop recipe>`; }

  /** Builds the image once; concurrent callers share the build. */
  prepareImage(onProgress?: (progress: DesktopProgress) => void): Promise<void> {
    return this.building ??= (async () => {
      try {
        if (!await this.deps.host.detect()) throw new Error("No container app is running. Open Docker, Podman or Apple's container, then check again.");
        if (await this.deps.host.imageExists(this.image)) return;
        const report = (progress: DesktopProgress) => { this.buildProgress = progress; onProgress?.(progress); this.deps.emit("progress", { key: "image", progress }); };
        report({ label: "Downloading the base image", step: 0 });
        await this.deps.host.buildImage(this.image, this.deps.dockerfile ?? DESKTOP_DOCKERFILE, (step) => report(step));
      } finally {
        this.building = null;
        this.buildProgress = null;
        this.deps.emit("overview");
      }
    })();
  }

  private async createContainer(key: string): Promise<void> {
    const folder = this.deps.folderFor(key);
    await mkdir(folder, { recursive: true, mode: 0o700 });
    const spec: DesktopRunSpec = {
      name: this.containerOf(key), image: this.image, memory: DESKTOP_MEMORY, cpus: DESKTOP_CPUS,
      labels: { "exp-code.crew": "1", "exp-code.crew.desktop": this.image, "exp-code.crew.key": key },
      env: { EXP_VNC_PASSWORD: vncPassword() },
      mounts: [{ source: folder, destination: "/work" }, { source: homeVolume(key), destination: DESKTOP_HOME }, ...this.sharedMounts(key)],
    };
    await this.deps.host.run(spec);
  }

  async act(botId: string, action: DesktopAction): Promise<DesktopStatus> {
    const key = this.keyFor(botId);
    const container = this.containerOf(key);
    if (this.busy.has(key)) throw new Error("This desktop is busy; wait a moment.");
    if (!await this.deps.host.detect()) throw new Error("No container app is running. Open Docker, Podman or Apple's container, then check again.");
    const facts = await this.deps.host.inspect(container);
    if (facts && facts.labels["exp-code.crew"] !== "1") throw new Error(`A container named ${container} was not made by this app; it is left alone.`);
    if ((action === "remove" || action === "replace" || action === "stop") && this.inUse(key) && (this.running.get(key) ?? 0) > 0) {
      throw new Error("A bot is working in this desktop. Stop its turn first.");
    }
    this.notes.delete(key);
    try {
      switch (action) {
        case "create": case "replace": {
          if (action === "create" && facts) throw new Error("This desktop already exists.");
          if (action === "create" && key !== SHARED_KEY) {
            const rows = (await this.overview()).rows.filter((row) => row.managed && row.key !== SHARED_KEY);
            if (rows.length >= MAX_DESKTOPS) throw new Error(`You have ${MAX_DESKTOPS} private desktops. Delete one first.`);
          }
          if (!await this.deps.host.imageExists(this.image)) {
            this.setBusy(key, "building", { label: "Preparing the desktop image" });
            await this.prepareImage((progress) => this.setBusy(key, "building", progress));
          }
          if (facts) {
            this.setBusy(key, "restarting", { label: "Replacing; your files and sign-ins stay" });
            this.deps.viewers.close(key);
            this.deps.relay.revokeTarget(container);
            await this.deps.host.lifecycle(container, "rm");
          }
          this.setBusy(key, facts ? "restarting" : "creating", { label: "Creating the desktop" });
          await this.createContainer(key);
          this.setBusy(key, "starting", { label: "Starting the desktop" });
          await this.waitReady(container);
          break;
        }
        case "start":
          if (!facts) throw new Error("Create the desktop first.");
          this.setBusy(key, "starting", { label: "Starting the desktop" });
          await this.deps.host.lifecycle(container, "start");
          await this.waitReady(container);
          break;
        case "stop":
          this.setBusy(key, "stopping");
          this.deps.viewers.close(key);
          this.deps.relay.revokeTarget(container);
          await this.deps.host.lifecycle(container, "stop");
          break;
        case "remove":
          this.setBusy(key, "removing");
          this.deps.viewers.close(key);
          this.deps.relay.revokeTarget(container);
          await this.deps.host.lifecycle(container, "rm");
          await this.deps.host.removeVolume(homeVolume(key));
          this.lastUse.delete(key);
          break;
        default: throw new Error("Unknown desktop action.");
      }
    } finally {
      this.setBusy(key, null);
      this.deps.emit("overview");
    }
    if (action !== "remove" && action !== "stop") this.touch(key);
    return this.status(botId);
  }

  /** Deletes a desktop from the list. Desktops this app did not make are never touched. */
  async removeContainer(container: string): Promise<DesktopOverview> {
    const facts = await this.deps.host.inspect(container);
    if (!facts) return this.overview();
    if (facts.labels["exp-code.crew"] !== "1") throw new Error("This container was not made by this app; delete it in Docker or Podman.");
    const key = facts.labels["exp-code.crew.key"];
    if (key && (this.running.get(key) ?? 0) > 0) throw new Error("A bot is working in this desktop. Stop its turn first.");
    if (key) { this.deps.viewers.close(key); this.lastUse.delete(key); this.notes.delete(key); }
    this.deps.relay.revokeTarget(container);
    await this.deps.host.lifecycle(container, "rm");
    if (key) { await this.deps.host.removeVolume(homeVolume(key)); this.changed(key); }
    this.deps.emit("overview");
    return this.overview();
  }

  /** Starts a stopped desktop and waits for it; throws a message a bot can act on. */
  async ensureReady(key: string, signal?: AbortSignal): Promise<ContainerFacts> {
    const container = this.containerOf(key);
    const facts = await this.deps.host.inspect(container);
    if (!facts) throw new Error("There is no private desktop yet. Ask the user to create one in the bot's Screen tab.");
    if (facts.labels["exp-code.crew"] !== "1" || !facts.labels["exp-code.crew.desktop"]) throw new Error("This sandbox has no desktop. Ask the user to replace it in the bot's Screen tab.");
    this.touch(key);
    if (!facts.running) {
      if (this.busy.has(key)) throw new Error("The private desktop is busy; try again in a moment.");
      this.notes.delete(key);
      this.setBusy(key, "starting", { label: "Starting the desktop" });
      try { await this.deps.host.lifecycle(container, "start"); } finally { this.setBusy(key, null); }
    }
    if (!await this.waitReady(container, signal)) throw new Error("The private desktop is not answering. Ask the user to replace it in the bot's Screen tab.");
    return facts;
  }

  private async openPanes(keys: string[], viewOnly: boolean, title: string): Promise<void> {
    await this.deps.relay.start();
    const panes: ViewerPane[] = [];
    for (const key of keys) {
      const facts = await this.ensureReady(key);
      const password = facts.env.EXP_VNC_PASSWORD;
      if (!password) throw new Error("This desktop has no viewer password. Replace it.");
      panes.push({ key, name: `${this.owner(key) ?? "Bot"}'s private desktop`, token: this.deps.relay.grant(this.containerOf(key)), password, viewOnly });
    }
    const revoke = () => { for (const pane of panes) this.deps.relay.revoke(pane.token); };
    const opened = await this.deps.viewers.open(panes, title, () => { revoke(); for (const key of keys) { this.touch(key); this.changed(key); } }).catch((error: Error) => { revoke(); throw error; });
    if (!opened) revoke();
    for (const key of keys) this.changed(key);
  }
  async openViewer(botId: string, watchOnly = false): Promise<void> {
    const key = this.keyFor(botId);
    await this.openPanes([key], watchOnly, `${this.owner(key) ?? "Bot"}'s private desktop`);
  }
  async openTwo(first: string, second: string): Promise<void> {
    const keys = [...new Set([this.keyFor(first), this.keyFor(second)])];
    if (keys.length < 2) throw new Error("Choose two different desktops.");
    await this.openPanes(keys, true, "Two private desktops");
  }
  closeViewer(botId: string): void { this.deps.viewers.close(this.keyFor(botId)); }

  driverFor(botId: string): SandboxDesktopDriver {
    return new SandboxDesktopDriver({ host: this.deps.host, container: () => this.containerOf(this.keyFor(botId)),
      ensureReady: async (signal) => { await this.ensureReady(this.keyFor(botId), signal); }, touch: () => this.touch(this.keyFor(botId)) });
  }

  async thumbnail(botId: string, since: string | null): Promise<DesktopThumbnail | null> {
    const container = this.containerOf(this.keyFor(botId));
    const facts = await this.deps.host.inspect(container);
    if (!facts?.running || !facts.labels["exp-code.crew.desktop"]) return null;
    const driver = new SandboxDesktopDriver({ host: this.deps.host, container: () => container, ensureReady: async () => {} });
    const frame = await driver.capture(480, "jpeg", AbortSignal.timeout(10_000));
    const hash = createHash("sha256").update(frame.data).digest("hex").slice(0, 24);
    if (hash === since) return null;
    return { dataUrl: `data:${frame.mimeType};base64,${frame.data.toString("base64")}`, width: frame.width, height: frame.height, hash };
  }

  async setKeepRunning(botId: string, on: boolean): Promise<DesktopStatus> {
    const key = this.keyFor(botId);
    const next = this.current;
    const kept = new Set(next.keepRunning ?? []);
    if (on) kept.add(key); else kept.delete(key);
    next.keepRunning = [...kept];
    await this.deps.save(next);
    this.settings = next;
    this.changed(key);
    return this.status(botId);
  }

  async setSettings(change: { isolation?: unknown; idleMinutes?: unknown }): Promise<DesktopOverview> {
    const next = this.current;
    if (change.isolation !== undefined) {
      if (change.isolation !== "per-bot" && change.isolation !== "shared") throw new Error("Choose per bot or shared.");
      next.isolation = change.isolation as SandboxIsolation;
    }
    if (change.idleMinutes !== undefined) {
      const minutes = change.idleMinutes;
      if (typeof minutes !== "number" || !Number.isInteger(minutes) || minutes < 5 || minutes > 1440) throw new Error("Stop idle desktops after 5 to 1,440 minutes.");
      next.idleMinutes = minutes;
    }
    await this.deps.save(next);
    this.load(next);
    this.deps.emit("overview");
    return this.overview();
  }

  private async saveFolders(key: string, folders: SharedFolder[]): Promise<void> {
    const next = this.current;
    if (folders.length) next.folders[key] = folders; else delete next.folders[key];
    await this.deps.save(next);
    this.settings = next;
    this.changed(key);
  }
  async addFolder(botId: string, readOnly: boolean): Promise<DesktopStatus | null> {
    const path = await this.deps.pickFolder();
    if (!path) return null;
    if (path === "/") throw new Error("Share a folder, not the whole disk.");
    const key = this.keyFor(botId);
    const folders = (this.settings.folders[key] ?? []).filter((folder) => folder.path !== path);
    if (folders.length >= 8) throw new Error("Share at most eight folders.");
    await this.saveFolders(key, [...folders, { path, readOnly }]);
    return this.status(botId);
  }
  async setFolderAccess(botId: string, path: string, readOnly: boolean): Promise<DesktopStatus> {
    const key = this.keyFor(botId);
    await this.saveFolders(key, (this.settings.folders[key] ?? []).map((folder) => folder.path === path ? { path, readOnly } : folder));
    return this.status(botId);
  }
  async removeFolder(botId: string, path: string): Promise<DesktopStatus> {
    const key = this.keyFor(botId);
    await this.saveFolders(key, (this.settings.folders[key] ?? []).filter((folder) => folder.path !== path));
    return this.status(botId);
  }
  async openFolder(botId: string): Promise<void> {
    const folder = this.deps.folderFor(this.keyFor(botId));
    await mkdir(folder, { recursive: true, mode: 0o700 });
    await this.deps.openPath(folder);
  }

  /**
   * A bot was removed: its own desktop and saved data go with it. A receipt is saved first, so a
   * removal cut short (the app quit or crashed) is finished by `resumeRemovals` at the next start.
   */
  async botRemoved(botId: string): Promise<void> {
    const pending = new Set(this.settings.pendingRemovals ?? []);
    if (!pending.has(botId)) await this.commit({ ...this.current, pendingRemovals: [...pending, botId] });
    const container = sandboxName(botId);
    const facts = await this.deps.host.inspect(container).catch(() => null);
    if (facts?.labels["exp-code.crew"] === "1") {
      this.deps.viewers.close(botId);
      this.deps.relay.revokeTarget(container);
      await this.deps.host.lifecycle(container, "rm");
      await this.deps.host.removeVolume(homeVolume(botId));
    } else if (!facts) {
      // The container is gone; an interrupted removal may have left its home volume.
      await this.deps.host.removeVolume(homeVolume(botId)).catch(() => {});
    }
    const next = this.current;
    delete next.folders[botId];
    if (next.keepRunning) next.keepRunning = next.keepRunning.filter((key) => key !== botId);
    next.pendingRemovals = (next.pendingRemovals ?? []).filter((id) => id !== botId);
    if (next.pendingRemovals.length === 0) delete next.pendingRemovals;
    await this.commit(next);
  }

  /** Finishes removals an earlier run started and did not finish. Returns the bots whose removal finished. */
  async resumeRemovals(): Promise<string[]> {
    const done: string[] = [];
    for (const botId of this.settings.pendingRemovals ?? []) {
      if (this.deps.botName(botId)) continue;
      try { await this.botRemoved(botId); done.push(botId); } catch { /* the receipt stays for the next start */ }
    }
    return done;
  }

  private async commit(next: DesktopSettings): Promise<void> {
    await this.deps.save(next);
    this.settings = next;
  }

  /** Stops desktops unused for the idle window: none with a bot working in it or a viewer open. Returns the keys stopped. */
  async idleTick(): Promise<string[]> {
    if (!await this.deps.host.detect()) return [];
    const stopped: string[] = [];
    const window = this.settings.idleMinutes * (this.deps.minuteMs ?? 60_000);
    for (const container of await this.deps.host.list().catch(() => [])) {
      const facts = await this.deps.host.inspect(container).catch(() => null);
      const key = facts?.labels["exp-code.crew.key"];
      if (!facts?.running || facts.labels["exp-code.crew"] !== "1" || !key) continue;
      if (this.inUse(key) || this.busy.has(key)) { this.touch(key); continue; }
      const last = this.lastUse.get(key);
      if (last === undefined) { this.touch(key); continue; }
      if (this.now() - last < window || this.settings.keepRunning?.includes(key)) continue;
      try {
        await this.deps.host.lifecycle(container, "stop");
        this.notes.set(key, IDLE_NOTE);
        stopped.push(key);
        this.changed(key);
      } catch { /* Tried again on the next tick. */ }
    }
    if (stopped.length) this.deps.emit("overview");
    return stopped;
  }
}
