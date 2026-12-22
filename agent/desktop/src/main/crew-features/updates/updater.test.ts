import { createHash } from "node:crypto";
import { mkdtemp, readdir, readFile, rm, stat, writeFile } from "node:fs/promises";
import { createServer, type Server } from "node:http";
import type { AddressInfo } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import type { UpdatesPlatform } from "./platform.js";
import type { UpdateStatus } from "./types.js";
import { Updater, type UpdaterStore } from "./updater.js";

const PAYLOAD = Buffer.alloc(256 * 1024, 7);
const hex = (data: Buffer | string) => createHash("sha256").update(data).digest("hex");

interface Fake { server: Server; base: string; files: Map<string, Buffer | string>; feed: unknown[]; hits: string[] }
async function serve(): Promise<Fake> {
  const fake = { files: new Map<string, Buffer | string>(), feed: [] as unknown[], hits: [] as string[] } as Omit<Fake, "server" | "base">;
  const server = createServer((request, response) => {
    fake.hits.push(request.url ?? "");
    if (request.url === "/releases") { response.setHeader("content-type", "application/json"); response.end(JSON.stringify(fake.feed)); return; }
    const body = fake.files.get(request.url ?? "");
    if (body === undefined) { response.statusCode = 404; response.end(); return; }
    response.setHeader("content-length", String(Buffer.byteLength(body)));
    response.end(body);
  });
  await new Promise<void>((done) => server.listen(0, "127.0.0.1", done));
  return { ...fake, server, base: `http://127.0.0.1:${(server.address() as AddressInfo).port}` };
}
function publish(fake: Fake, version: string, kind: "dmg" | "appimage", checksum?: string) {
  const name = kind === "dmg" ? `exp-code-${version}-macos-arm64.dmg` : `exp-code-${version}-linux-x64.AppImage`;
  fake.files.set(`/d/${name}`, PAYLOAD);
  fake.files.set(`/d/${name}.sha256`, checksum ?? `${hex(PAYLOAD)}  ${name}\n`);
  fake.feed.push({ tag_name: `exp-code-desktop-v${version}`, name: version, body: `## ${version}\n- Faster`, draft: false, prerelease: false, published_at: "2026-12-01T00:00:00Z",
    assets: [name, `${name}.sha256`].map((entry) => ({ name: entry, browser_download_url: `${fake.base}/d/${entry}`, size: PAYLOAD.length })) });
  return name;
}

function memoryStore(): UpdaterStore & { data: Map<string, unknown> } {
  const data = new Map<string, unknown>();
  return { data, readJson: async (file, fallback) => (data.has(file) ? structuredClone(data.get(file)) : fallback) as never, writeJson: async (file, value) => { data.set(file, structuredClone(value)); } };
}

describe("Updater", () => {
  let fake: Fake, dir: string, store: ReturnType<typeof memoryStore>, platform: UpdatesPlatform & { opened: string[]; relaunched: string[]; awake: boolean[] }, statuses: UpdateStatus[], notices: string[];
  let updater: Updater | null = null;
  beforeEach(async () => {
    fake = await serve();
    dir = await mkdtemp(join(tmpdir(), "crew-updater-"));
    store = memoryStore(); statuses = []; notices = [];
    platform = { version: () => "0.1.9", platform: "darwin", arch: "arm64", appImage: null, idleSeconds: () => 0, awaySince: () => null,
      onResume: () => {}, opened: [], relaunched: [], awake: [], holdAwake: (on) => { platform.awake.push(on); }, openPath: async (path) => { platform.opened.push(path); }, relaunch: (path) => { platform.relaunched.push(path); } };
  });
  afterEach(async () => { updater?.stop(); updater = null; await new Promise((done) => fake.server.close(done)); await rm(dir, { recursive: true, force: true }); });
  const make = () => updater = new Updater({ store, dir: join(dir, "downloads"), platform, fetch, feedUrl: `${fake.base}/releases`, activeRuns: () => 0,
    notify: (kind, version) => notices.push(`${kind} ${version}`), changed: (status) => statuses.push(status) });

  it("checks, downloads with progress, verifies and opens the disk image", async () => {
    const name = publish(fake, "0.2.0", "dmg");
    publish(fake, "0.1.5", "dmg");
    const updates = make(); await updates.start();
    expect((await updates.check()).phase).toBe("available");
    expect(updates.status().latest?.version).toBe("0.2.0");
    expect(updates.status().past.map((entry) => entry.version)).toEqual(["0.1.5"]);
    const ready = await updates.download();
    expect(ready.phase).toBe("ready");
    // A wake lock for the download only.
    expect(platform.awake).toEqual([true, false]);
    expect(statuses.some((status) => status.phase === "downloading" && status.progress !== null)).toBe(true);
    // The checksum is read before the installer.
    expect(fake.hits.indexOf(`/d/${name}.sha256`)).toBeLessThan(fake.hits.indexOf(`/d/${name}`));
    expect(await readFile(join(dir, "downloads", name))).toEqual(PAYLOAD);
    expect((await updates.install()).phase).toBe("opened");
    expect(platform.opened).toEqual([join(dir, "downloads", name)]);
  });

  it("deletes a download whose checksum does not match, and shows why", async () => {
    publish(fake, "0.2.0", "dmg", `${"0".repeat(64)}  exp-code-0.2.0-macos-arm64.dmg\n`);
    const updates = make(); await updates.start();
    await updates.check();
    const failed = await updates.download();
    expect(failed.phase).toBe("error");
    expect(failed.problem).toEqual({ stage: "verify", key: "updates.error.checksum.mismatch" });
    expect(await readdir(join(dir, "downloads"))).toEqual([]);
  });

  it("refuses a release without a checksum before downloading anything", async () => {
    const name = publish(fake, "0.2.0", "dmg");
    fake.files.delete(`/d/${name}.sha256`);
    const updates = make(); await updates.start();
    await updates.check();
    expect((await updates.download()).problem?.key).toBe("updates.error.checksum.missing");
    expect(fake.hits).not.toContain(`/d/${name}`);
  });

  it("never runs a file changed after the download", async () => {
    const name = publish(fake, "0.2.0", "dmg");
    const updates = make(); await updates.start();
    await updates.check(); await updates.download();
    await writeFile(join(dir, "downloads", name), "tampered");
    const result = await updates.install();
    expect(result.problem?.key).toBe("updates.error.checksum.mismatch");
    expect(platform.opened).toEqual([]);
    await expect(stat(join(dir, "downloads", name))).rejects.toThrow();
  });

  it("replaces a running AppImage in place and relaunches it, when idle", async () => {
    const target = join(dir, "exp-code.AppImage");
    await writeFile(target, "old");
    Object.assign(platform, { platform: "linux", arch: "x64", appImage: target, idleSeconds: () => 3600, awaySince: () => 0 });
    publish(fake, "0.2.0", "appimage");
    const updates = make(); await updates.start();
    await updates.setPrefs({ idleInstall: true });
    await updates.autoCheck();
    expect(updates.status().phase).toBe("ready");
    expect(notices).toEqual(["ready 0.2.0"]);
    await updates.autoCheck();
    expect(notices).toEqual(["ready 0.2.0"]);
    await updates.idleTick();
    expect(await readFile(target)).toEqual(PAYLOAD);
    expect((await stat(target)).mode & 0o111).toBeTruthy();
    expect(platform.relaunched).toEqual([target]);
  });

  it("only takes installers from the feed's own origin", async () => {
    publish(fake, "0.2.0", "dmg");
    (fake.feed[0] as { assets: Array<{ browser_download_url: string }> }).assets[0]!.browser_download_url = "https://example.invalid/evil.dmg";
    const updates = make(); await updates.start();
    await updates.check();
    expect((await updates.download()).problem?.key).toBe("updates.error.source");
  });

  it("is up to date when nothing newer is published", async () => {
    publish(fake, "0.1.9", "dmg");
    const updates = make(); await updates.start();
    expect((await updates.check()).phase).toBe("up-to-date");
  });

  it("shows What's new after the version changes, not on a fresh install, until Got it", async () => {
    let updates = make(); await updates.start();
    expect(updates.status().whatsNew).toBeNull();
    updates.stop();
    store.data.set("releases.json", { releases: [{ version: "0.2.0", name: "0.2.0", body: "Faster", publishedAt: null, url: null }] });
    platform.version = () => "0.2.0";
    updates = make(); await updates.start();
    expect(updates.status().whatsNew?.body).toBe("Faster");
    await updates.dismissWhatsNew();
    updates.stop();
    updates = make(); await updates.start();
    expect(updates.status().whatsNew).toBeNull();
    expect(updates.openWhatsNew().whatsNew?.version).toBe("0.2.0");
  });
});
