import { chmod, copyFile, mkdir, open, readdir, rename, rm, stat } from "node:fs/promises";
import { basename, dirname, join } from "node:path";
import { assetFor, ChecksumError, compareVersions, idleDecision, parseChecksum, installKindFor, parseFeed, pickUpdate, RELEASES_URL, verifyFile, whatsNewDue, type FeedAsset, type FeedRelease } from "./core.js";
import type { UpdatesPlatform } from "./platform.js";
import type { InstallKind, ReleaseNote, UpdatePhase, UpdatePrefs, UpdateProblem, UpdateStage, UpdateStatus } from "./types.js";

export const FIRST_CHECK_MS = 10_000;
export const CHECK_EVERY_MS = 6 * 60 * 60 * 1000;
const IDLE_TICK_MS = 60_000;
const MAX_ASSET_BYTES = 2 * 1024 ** 3;
const MAX_CHECKSUM_BYTES = 4096;
const MAX_PAST = 30;
const USER_AGENT = "exp-code-desktop";
/** Where the default feed's installers are published. */
const DOWNLOAD_PREFIX = "https://github.com/experientiallabs/experiential/releases/download/";

/** Saved between launches in the feature's data folder. */
interface SavedState {
  lastCheck: number | null;
  /** The version the last launch ran; null on a fresh install. */
  lastRunVersion: string | null;
  /** Notes still to show in What's new (cleared by Got it). */
  whatsNewVersion: string | null;
  /** The last version a notice went out for, so each version notifies once. */
  notifiedVersion: string | null;
  /** A verified download waiting to be installed. */
  downloaded: { version: string; file: string; sha256: string } | null;
}
const EMPTY_STATE: SavedState = { lastCheck: null, lastRunVersion: null, whatsNewVersion: null, notifiedVersion: null, downloaded: null };
const DEFAULT_PREFS: UpdatePrefs = { auto: true, idleInstall: false };

/** The files the updater keeps (named like the host's other feature files). */
export interface UpdaterStore {
  readJson<T>(file: string, fallback: T): Promise<T>;
  writeJson(file: string, value: unknown): Promise<void>;
}
export interface UpdaterDeps {
  store: UpdaterStore;
  /** Downloads go here: `<crew data>/updates/downloads`. */
  dir: string;
  platform: UpdatesPlatform;
  fetch: typeof fetch;
  /** The releases list; `EXP_CODE_DESKTOP_UPDATE_FEED` overrides the GitHub API for tests. */
  feedUrl?: string;
  /** Crew runs in progress. */
  activeRuns(): number;
  /** One notice through Crew's notification path; text already translated. */
  notify(kind: "ready" | "available", version: string): void;
  changed(status: UpdateStatus): void;
  now?(): number;
}

class UpdateFailure extends Error {
  constructor(readonly stage: UpdateStage, readonly key: string, readonly detail?: string) { super(detail ?? key); }
}
const note = ({ version, name, body, publishedAt, url }: ReleaseNote): ReleaseNote => ({ version, name, body, publishedAt, url });

/** Checks our own desktop releases, downloads and verifies the installer, and installs it on request or when idle. */
export class Updater {
  private prefs: UpdatePrefs = DEFAULT_PREFS;
  private state: SavedState = EMPTY_STATE;
  private releases: ReleaseNote[] = [];
  private offer: FeedRelease | null = null;
  private phase: UpdatePhase = "idle";
  private progress: number | null = null;
  private problem: UpdateProblem | null = null;
  private whatsNew: string | null = null;
  private busy: Promise<unknown> | null = null;
  private timers: Array<ReturnType<typeof setTimeout>> = [];
  private idleTimer: ReturnType<typeof setInterval> | null = null;
  private lastEmit = 0;
  readonly kind: InstallKind | null;
  private readonly feedUrl: string;
  private readonly custom: boolean;

  constructor(private readonly deps: UpdaterDeps) {
    this.kind = installKindFor(deps.platform.platform, deps.platform.arch, deps.platform.appImage);
    this.custom = !!deps.feedUrl;
    this.feedUrl = deps.feedUrl || RELEASES_URL;
  }
  private now() { return this.deps.now?.() ?? Date.now(); }
  private get current() { return this.deps.platform.version(); }

  status(): UpdateStatus {
    const whatsNew = this.whatsNew ? this.notesFor(this.whatsNew) : null;
    return {
      current: this.current, phase: this.phase, latest: this.offer ? note(this.offer) : null, progress: this.progress, problem: this.problem,
      lastCheck: this.state.lastCheck, prefs: { ...this.prefs }, kind: this.kind, whatsNew,
      past: this.releases.filter((release) => release.version !== this.offer?.version).slice(0, MAX_PAST),
    };
  }
  /** The cached notes of a version, or a note with an empty body (the window shows a short bundled line). */
  private notesFor(version: string): ReleaseNote {
    return this.releases.find((release) => release.version === version) ?? { version, name: version, body: "", publishedAt: null, url: null };
  }
  private emit(force = true) {
    const now = this.now();
    if (!force && now - this.lastEmit < 200) return;
    this.lastEmit = now;
    this.deps.changed(this.status());
  }
  private async save() { await this.deps.store.writeJson("state.json", this.state); }

  /** Loads what earlier launches saved, decides on What's new, and starts the schedule. */
  async start(): Promise<void> {
    const prefs = await this.deps.store.readJson<Partial<UpdatePrefs>>("prefs.json", {});
    this.prefs = { auto: prefs.auto !== false, idleInstall: prefs.idleInstall === true };
    this.state = { ...EMPTY_STATE, ...await this.deps.store.readJson<Partial<SavedState>>("state.json", {}) };
    const cache = await this.deps.store.readJson<{ releases?: ReleaseNote[] }>("releases.json", {});
    this.releases = Array.isArray(cache.releases) ? cache.releases.slice(0, MAX_PAST + 1) : [];
    const current = this.current;
    if (whatsNewDue(this.state.lastRunVersion, current)) this.state.whatsNewVersion = current;
    else if (this.state.whatsNewVersion && this.state.whatsNewVersion !== current) this.state.whatsNewVersion = null;
    this.whatsNew = this.state.whatsNewVersion;
    this.state.lastRunVersion = current;
    await this.restoreDownload();
    await this.save();
    this.schedule();
    this.emit();
  }
  /** A download from an earlier launch stays offered only while it is newer than this version and still matches. */
  private async restoreDownload() {
    const saved = this.state.downloaded;
    if (!saved) return void await this.clean(null);
    const path = join(this.deps.dir, basename(saved.file));
    const release = this.releases.find((entry) => entry.version === saved.version);
    const exists = await stat(path).then((info) => info.isFile(), () => false);
    if (!exists || typeof saved.sha256 !== "string" || (compareVersions(saved.version, this.current) ?? 0) <= 0) {
      this.state.downloaded = null;
      return void await this.clean(null);
    }
    this.offer = { ...(release ?? this.notesFor(saved.version)), assets: [] };
    this.phase = "ready";
    await this.clean(basename(saved.file));
  }
  /** Removes downloads other than the one kept. */
  private async clean(keep: string | null) {
    for (const name of await readdir(this.deps.dir).catch(() => [] as string[])) {
      if (name !== keep) await rm(join(this.deps.dir, name), { force: true, recursive: true }).catch(() => {});
    }
  }

  private schedule() {
    this.stop();
    if (this.prefs.auto) {
      this.timers.push(setTimeout(() => void this.autoCheck(), FIRST_CHECK_MS));
      this.timers.push(setInterval(() => void this.autoCheck(), CHECK_EVERY_MS));
    }
    this.idleTimer = setInterval(() => void this.idleTick(), IDLE_TICK_MS);
  }
  /** The computer woke: check again when automatic checks are on and the last one is not recent. */
  resumed(): void {
    if (this.prefs.auto && this.now() - (this.state.lastCheck ?? 0) > 60_000) void this.autoCheck();
  }
  stop(): void {
    for (const timer of this.timers) clearTimeout(timer);
    this.timers = [];
    if (this.idleTimer) clearInterval(this.idleTimer);
    this.idleTimer = null;
  }

  /** One job at a time: a second request while one runs waits for it. */
  private async exclusive<T>(job: () => Promise<T>): Promise<T> {
    while (this.busy) await this.busy.catch(() => {});
    const running = job();
    this.busy = running;
    try { return await running; } finally { this.busy = null; }
  }
  private fail(error: unknown, stage: UpdateStage) {
    if (error instanceof UpdateFailure) this.problem = { stage: error.stage, key: error.key, ...(error.detail ? { detail: error.detail } : {}) };
    else if (error instanceof ChecksumError) this.problem = { stage: "verify", key: `updates.error.checksum.${error.problem}` };
    else this.problem = { stage, key: `updates.error.${stage}`, detail: (error as Error).message?.slice(0, 300) };
    this.phase = "error";
    this.progress = null;
  }

  /** An automatic check: finds an update, downloads it, and tells the person once per version. */
  async autoCheck(): Promise<void> {
    await this.check().catch(() => {});
    if (this.phase === "available" && this.offer) await this.download().catch(() => {});
    const version = this.offer?.version;
    if (version && (this.phase === "ready" || this.phase === "available") && this.state.notifiedVersion !== version) {
      this.state.notifiedVersion = version;
      await this.save();
      this.deps.notify(this.phase === "ready" ? "ready" : "available", version);
    }
  }

  async check(): Promise<UpdateStatus> {
    return this.exclusive(async () => {
      if (this.phase === "ready" || this.phase === "installing") return this.status();
      this.phase = "checking"; this.problem = null; this.emit();
      try {
        const response = await this.deps.fetch(this.feedUrl, { headers: { accept: "application/vnd.github+json", "user-agent": USER_AGENT }, signal: AbortSignal.timeout(30_000) })
          .catch((error: Error) => { throw new UpdateFailure("check", "updates.error.offline", error.message); });
        if (!response.ok) throw new UpdateFailure("check", "updates.error.feed", `HTTP ${response.status}`);
        const releases = parseFeed(await response.json().catch(() => { throw new UpdateFailure("check", "updates.error.feed"); }));
        this.releases = releases.slice(0, MAX_PAST + 1).map(note);
        await this.deps.store.writeJson("releases.json", { at: this.now(), releases: this.releases });
        this.offer = pickUpdate(releases, this.current, this.kind);
        this.phase = this.offer ? "available" : "up-to-date";
        this.state.lastCheck = this.now();
        await this.save();
      } catch (error) { this.fail(error, "check"); }
      this.emit();
      return this.status();
    });
  }

  /** Only our release's own download location (or the test feed's origin) is fetched. */
  private allowed(asset: FeedAsset): boolean {
    let url: URL;
    try { url = new URL(asset.url); } catch { return false; }
    if (this.custom) return url.origin === new URL(this.feedUrl).origin;
    return url.href.startsWith(DOWNLOAD_PREFIX);
  }
  private async fetchAsset(asset: FeedAsset, stage: UpdateStage): Promise<Response> {
    if (!this.allowed(asset)) throw new UpdateFailure(stage, "updates.error.source");
    const response = await this.deps.fetch(asset.url, { headers: { accept: "application/octet-stream", "user-agent": USER_AGENT }, redirect: "follow" })
      .catch((error: Error) => { throw new UpdateFailure("download", "updates.error.offline", error.message); });
    if (!response.ok || !response.body) throw new UpdateFailure(stage, "updates.error.download", `HTTP ${response.status}`);
    return response;
  }
  private async readChecksum(asset: FeedAsset): Promise<string> {
    const response = await this.fetchAsset(asset, "verify").catch((error) => { if (error instanceof UpdateFailure && error.key === "updates.error.download") throw new ChecksumError("missing"); throw error; });
    const text = await response.text();
    if (text.length > MAX_CHECKSUM_BYTES) throw new ChecksumError("malformed");
    return text;
  }

  /** Downloads the offered installer with progress and verifies its sha256; a failed check deletes the file. */
  async download(): Promise<UpdateStatus> {
    return this.exclusive(async () => {
      const release = this.offer;
      if (!release || !this.kind || (this.phase !== "available" && this.phase !== "error")) return this.status();
      const pair = assetFor(release, this.kind);
      if (!pair) { this.fail(new ChecksumError("missing"), "verify"); this.emit(); return this.status(); }
      const { asset, checksum } = pair;
      this.phase = "downloading"; this.progress = 0; this.problem = null; this.emit();
      // A wake lock for the download: the computer must not sleep halfway through.
      this.deps.platform.holdAwake?.(true);
      await mkdir(this.deps.dir, { recursive: true, mode: 0o700 });
      await this.clean(null);
      const final = join(this.deps.dir, asset.name), part = `${final}.part`;
      try {
        // The checksum first: no checksum, no download.
        const expected = await this.readChecksum(checksum);
        const sha256 = parseChecksum(expected, asset.name);
        const response = await this.fetchAsset(asset, "download");
        const total = Number(response.headers.get("content-length")) || asset.size || 0;
        if (total > MAX_ASSET_BYTES) throw new UpdateFailure("download", "updates.error.download", "too large");
        const file = await open(part, "w", 0o600);
        let received = 0;
        try {
          const reader = response.body!.getReader();
          for (;;) {
            const { done, value } = await reader.read();
            if (done) break;
            received += value.byteLength;
            if (received > MAX_ASSET_BYTES) throw new UpdateFailure("download", "updates.error.download", "too large");
            await file.write(value);
            if (total) { this.progress = Math.min(1, received / total); this.emit(false); }
          }
        } finally { await file.close(); }
        await verifyFile(part, expected, asset.name);
        await rename(part, final);
        this.state.downloaded = { version: release.version, file: asset.name, sha256 };
        await this.save();
        this.phase = "ready"; this.progress = null;
      } catch (error) {
        await rm(part, { force: true }); await rm(final, { force: true });
        this.state.downloaded = null; await this.save();
        this.fail(error, "download");
      } finally { this.deps.platform.holdAwake?.(false); }
      this.emit();
      return this.status();
    });
  }

  /** Verifies the download again, then installs it the way this platform installs. Nothing unverified runs. */
  async install(): Promise<UpdateStatus> {
    return this.exclusive(async () => {
      const saved = this.state.downloaded, release = this.offer;
      if (this.phase !== "ready" || !saved || !release || !this.kind) return this.status();
      const path = join(this.deps.dir, basename(saved.file));
      this.phase = "installing"; this.problem = null; this.emit();
      try {
        // The hash the published checksum file gave at download time.
        const expected = `${saved.sha256}  ${basename(saved.file)}\n`;
        await verifyFile(path, expected, basename(saved.file)).catch(async (error) => {
          await rm(path, { force: true }); this.state.downloaded = null; await this.save();
          throw error;
        });
        switch (this.kind) {
          case "appimage": {
            const target = this.deps.platform.appImage!;
            const staged = join(dirname(target), `.${basename(target)}.update-${process.pid}`);
            try {
              await copyFile(path, staged);
              await chmod(staged, 0o755);
              await verifyFile(staged, expected, basename(saved.file));
              await rename(staged, target);
            } catch (error) {
              await rm(staged, { force: true });
              throw new UpdateFailure("install", "updates.error.install", (error as Error).message);
            }
            this.state.downloaded = null; await this.save();
            this.deps.platform.relaunch(target);
            break;
          }
          case "deb": case "dmg":
            await this.deps.platform.openPath(path).catch((error: Error) => { throw new UpdateFailure("install", "updates.error.install", error.message); });
            this.phase = "opened";
            break;
        }
      } catch (error) { this.fail(error, "install"); }
      this.emit();
      return this.status();
    });
  }

  /** Every minute: installs a ready AppImage update while the person is away and no bot works. */
  async idleTick(): Promise<void> {
    const decision = idleDecision({ enabled: this.prefs.idleInstall, ready: this.phase === "ready", kind: this.kind,
      idleSeconds: this.deps.platform.idleSeconds(), awaySince: this.deps.platform.awaySince(), activeRuns: this.deps.activeRuns(), now: this.now() });
    if (decision === "install") await this.install();
  }

  async setPrefs(change: Partial<UpdatePrefs>): Promise<UpdateStatus> {
    const next = { ...this.prefs };
    if (typeof change.auto === "boolean") next.auto = change.auto;
    if (typeof change.idleInstall === "boolean") next.idleInstall = change.idleInstall;
    const rescheduled = next.auto !== this.prefs.auto;
    this.prefs = next;
    await this.deps.store.writeJson("prefs.json", next);
    if (rescheduled) this.schedule();
    this.emit();
    return this.status();
  }
  /** Try again's other half: clears the problem and goes back to what was on offer. */
  dismissProblem(): UpdateStatus {
    this.problem = null;
    this.phase = this.state.downloaded ? "ready" : this.offer ? "available" : "idle";
    this.emit();
    return this.status();
  }
  openWhatsNew(): UpdateStatus { this.whatsNew = this.current; this.emit(); return this.status(); }
  async dismissWhatsNew(): Promise<UpdateStatus> {
    this.whatsNew = null;
    this.state.whatsNewVersion = null;
    await this.save();
    this.emit();
    return this.status();
  }
}
