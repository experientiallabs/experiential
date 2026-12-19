import { _electron as electron, expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { createHash } from "node:crypto";
import { mkdir, mkdtemp, readdir, rm, writeFile } from "node:fs/promises";
import { createServer, type Server } from "node:http";
import type { AddressInfo } from "node:net";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import { encryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";

const MODELS = ["experiential-large"].map((id) => ({ id, object: "model", created: 0, owned_by: "exp" }));
const VERSION = "9.0.0";
const ASSET = process.platform === "darwin" ? `exp-code-${VERSION}-macos-arm64.dmg` : `exp-code-${VERSION}-linux-x64.deb`;
const PAYLOAD = Buffer.alloc(2 * 1024 * 1024, 3);

/** A fake release server: the GitHub releases JSON, the installer and its checksum file. */
async function releaseServer(checksum: string): Promise<{ server: Server; feed: string }> {
  let base = "";
  const server = createServer((request, response) => {
    if (request.url === "/releases") {
      response.setHeader("content-type", "application/json");
      response.end(JSON.stringify([
        { tag_name: "exp-code-cli-v99.0.0", draft: false, prerelease: false, assets: [] },
        { tag_name: `exp-code-desktop-v${VERSION}`, name: `exp-code ${VERSION}`, draft: false, prerelease: false, published_at: "2026-12-10T12:00:00Z",
          body: "## Highlights\n- Bots answer faster in busy channels.\n- Updates install from Settings.\n\n## Fixes\n- The sidebar keeps its scroll position.",
          assets: [ASSET, `${ASSET}.sha256`].map((name) => ({ name, size: PAYLOAD.length, browser_download_url: `${base}/download/${name}` })) },
        { tag_name: "exp-code-desktop-v0.1.5", name: "exp-code 0.1.5", draft: false, prerelease: false, published_at: "2026-11-20T12:00:00Z", body: "- Crew channels.", assets: [] },
        { tag_name: "exp-code-desktop-v9.1.0", name: "draft", draft: true, prerelease: false, assets: [] },
      ]));
      return;
    }
    if (request.url === `/download/${ASSET}`) { response.setHeader("content-length", String(PAYLOAD.length)); response.end(PAYLOAD); return; }
    if (request.url === `/download/${ASSET}.sha256`) { response.end(checksum); return; }
    response.statusCode = 404; response.end();
  });
  await new Promise<void>((done) => server.listen(0, "127.0.0.1", done));
  base = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
  return { server, feed: `${base}/releases` };
}

async function launch(root: string, gateway: FakeGateway, feed: string, connect = true): Promise<{ app: ElectronApplication; page: Page }> {
  const saved = await holdTestCredentials(root);
  const app = await electron.launch({ chromiumSandbox: true, args: [resolve("."), "--use-mock-keychain"], env: {
    PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", HOME: root, TMPDIR: tmpdir(),
    ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}),
    EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl,
    EXP_CODE_DESKTOP_VARIANT: "crew", EXP_CODE_DESKTOP_NOTIFICATIONS: "record", EXP_CODE_DESKTOP_ONBOARDING: "off", EXP_CODE_DESKTOP_TOUR: "off", EXP_CODE_DESKTOP_UPDATE_FEED: feed,
  } });
  await installTestEncryption(app, root, saved ?? encryptTestCredentials({ hostedKey: "xpl_crew_test_only", baseUrl: gateway.baseUrl, savedAt: new Date().toISOString(), keyName: "test" }));
  const page = await app.firstWindow();
  if (connect) await page.getByRole("button", { name: "Refresh connection", exact: true }).click();
  return { app, page };
}
async function openUpdates(app: ElectronApplication, page: Page) {
  await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.webContents.send("desktop:event", { type: "open-settings" }));
  await page.getByRole("tab", { name: "About", exact: true }).click();
  return page.getByRole("tabpanel");
}

test("Crew updates: checks our releases, downloads, verifies and offers the install", async ({}, testInfo) => {
  test.skip(!["darwin", "linux"].includes(process.platform), "Installers exist for macOS and Linux only.");
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-updates-"));
  const gateway = await startFakeGateway([], MODELS);
  const digest = createHash("sha256").update(PAYLOAD).digest("hex");
  const { server, feed } = await releaseServer(`${digest}  ${ASSET}\n`);
  let app: ElectronApplication | undefined;
  try {
    let page: Page;
    ({ app, page } = await launch(root, gateway, feed));
    const errors: string[] = []; page.on("pageerror", (error) => errors.push(error.message));
    const panel = await openUpdates(app, page);
    await panel.getByRole("button", { name: "Check now" }).click();
    await expect(panel.getByRole("status")).toHaveText(`Version ${VERSION} is available`);
    await expect(panel).toContainText("Bots answer faster in busy channels.");
    // Earlier releases list behind one Release notes row; drafts and other tools' tags do not.
    await panel.getByRole("button", { name: "Show", exact: true }).click();
    const notes = page.getByRole("dialog", { name: "Release notes" });
    await expect(notes.getByRole("button", { name: "Notes for 0.1.5" })).toBeVisible();
    await expect(notes).not.toContainText("99.0.0");
    await expect(notes).not.toContainText("9.1.0");
    await page.keyboard.press("Escape");
    await expect(notes).toHaveCount(0);
    await panel.getByRole("button", { name: "Download", exact: true }).click();
    await expect(panel.getByRole("status")).toHaveText(`Version ${VERSION} is ready to install`, { timeout: 30_000 });
    await expect(panel.getByRole("button", { name: "Install", exact: true })).toBeVisible();
    expect(await readdir(join(root, "app", "crew", "updates", "downloads"))).toEqual([ASSET]);
    await page.screenshot({ path: testInfo.outputPath("crew-updates-ready.png") });
    // The sidebar offers it in one line.
    await page.keyboard.press("Escape");
    await expect(page.getByRole("region", { name: "Update" })).toContainText("Update ready");
    expect(errors).toEqual([]);
  } finally {
    await app?.close(); await gateway.close(); await new Promise((done) => server.close(done)); await rm(root, { recursive: true, force: true });
  }
});

test("Crew updates: a checksum that does not match deletes the download and says so", async () => {
  test.skip(!["darwin", "linux"].includes(process.platform), "Installers exist for macOS and Linux only.");
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-updates-bad-"));
  const gateway = await startFakeGateway([], MODELS);
  const { server, feed } = await releaseServer(`${"0".repeat(64)}  ${ASSET}\n`);
  let app: ElectronApplication | undefined;
  try {
    let page: Page;
    ({ app, page } = await launch(root, gateway, feed));
    const panel = await openUpdates(app, page);
    await panel.getByRole("button", { name: "Check now" }).click();
    await panel.getByRole("button", { name: "Download", exact: true }).click();
    await expect(panel.getByRole("alert")).toHaveText("The download does not match its checksum and was deleted");
    await expect(panel.getByRole("button", { name: "Try again" })).toBeVisible();
    expect(await readdir(join(root, "app", "crew", "updates", "downloads"))).toEqual([]);
  } finally {
    await app?.close(); await gateway.close(); await new Promise((done) => server.close(done)); await rm(root, { recursive: true, force: true });
  }
});

test("Crew updates: What's new shows once after the version changes", async ({}, testInfo) => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-whatsnew-"));
  const gateway = await startFakeGateway([], MODELS);
  const data = join(root, "app", "crew", "updates");
  await mkdir(data, { recursive: true });
  const current = (JSON.parse(await (await import("node:fs/promises")).readFile(resolve("package.json"), "utf8")) as { version: string }).version;
  await writeFile(join(data, "state.json"), JSON.stringify({ lastRunVersion: "0.0.1" }));
  await writeFile(join(data, "releases.json"), JSON.stringify({ releases: [{ version: current, name: current, publishedAt: null, url: null,
    body: "## Highlights\n- Crew checks for updates on its own.\n- What's new appears after an update." }] }));
  let app: ElectronApplication | undefined;
  try {
    let page: Page;
    ({ app, page } = await launch(root, gateway, "http://127.0.0.1:9/releases", false));
    const dialog = page.getByRole("dialog", { name: `What's new in ${current}` });
    await expect(dialog).toBeVisible();
    await expect(dialog).toContainText("Crew checks for updates on its own.");
    await page.screenshot({ path: testInfo.outputPath("crew-updates-whatsnew.png") });
    await dialog.getByRole("button", { name: "Got it" }).click();
    await expect(dialog).toHaveCount(0);
    await app.close();
    ({ app, page } = await launch(root, gateway, "http://127.0.0.1:9/releases"));
    await expect(page.getByRole("heading", { name: "Build your crew" })).toBeVisible();
    await expect(page.getByRole("dialog", { name: `What's new in ${current}` })).toHaveCount(0);
    // It stays reachable from Settings.
    const panel = await openUpdates(app, page);
    await panel.getByRole("button", { name: "Show", exact: true }).click();
    await expect(page.getByRole("dialog", { name: "Release notes" })).toContainText("Crew checks for updates on its own.");
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});
