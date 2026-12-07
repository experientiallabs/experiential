import { _electron as electron, expect, test, type ElectronApplication } from "@playwright/test";
import { mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway } from "../../src/testing/fake-gateway.js";
import { decryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";
import { hostedPage, localChatPage, localView, startTestPlatform } from "./platform.js";

test("the same window signs in, switches accounts and organizations, and signs out", async ({}, testInfo) => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-sign-in-"));
  const earlierIndex = join(root, "app", "conversations", "index.json");
  const earlierHistory = JSON.stringify([{ id: "00000000-0000-4000-8000-000000000001", title: "Earlier local chat", workspace: root, runs: [], updatedAt: 1 }]);
  await mkdir(join(root, "app", "conversations"), { recursive: true });
  await writeFile(earlierIndex, earlierHistory);
  const gateway = await startFakeGateway();
  const platform = await startTestPlatform(null);
  let application: ElectronApplication | undefined;
  async function launch() {
    const saved = await holdTestCredentials(root);
    application = await electron.launch({
      chromiumSandbox: true,
      ...(process.env.EXP_DESKTOP_EXECUTABLE ? { executablePath: process.env.EXP_DESKTOP_EXECUTABLE, args: ["--use-mock-keychain"] } : { args: ["--use-mock-keychain", resolve(".")] }),
      env: { PATH: process.env.PATH ?? "/usr/bin:/bin", HOME: root, TMPDIR: tmpdir(), ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}),
        EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl,
        EXP_CODE_DESKTOP_PLATFORM_URL: platform.origin, EXP_CODE_GATEWAY: "local", EXP_CODE_BASE_URL: "http://127.0.0.1:1/v1", EXP_API_KEY: "xpl_old_environment_key" },
    });
    await installTestEncryption(application, root, saved);
    const page = await localChatPage(application);
    if (saved) await page.getByRole("button", { name: "Refresh connection" }).click();
    return page;
  }
  try {
    let page = await launch();
    await expect(page.getByRole("heading", { name: "Sign in to EXP Code" })).toBeVisible();
    await page.evaluate(() => document.fonts.ready);
    expect(await page.evaluate(() => [...document.fonts].some((font) => font.family === "Geist" && font.status === "loaded"))).toBe(true);
    await expect(page.getByRole("img", { name: "Experiential", exact: true })).toHaveCount(1);
    expect(await page.getByRole("img", { name: "Experiential", exact: true }).evaluateAll((images) => images.every((image) => (image as HTMLImageElement).naturalWidth > 0))).toBe(true);
    await expect(page.getByText("E", { exact: true })).toHaveCount(0);
    await page.screenshot({ path: testInfo.outputPath("remote-sign-in.png") });
    const { appPath, packaged } = await application!.evaluate(({ app }) => ({ appPath: app.getAppPath(), packaged: app.isPackaged }));
    expect((await readFile(join(appPath, "dist/branding/experiential.png"))).subarray(1, 4).toString()).toBe("PNG");
    if (packaged && process.platform === "darwin") {
      const plist = await readFile(resolve(appPath, "../../Info.plist"), "utf8");
      const icon = plist.match(/<key>CFBundleIconFile<\/key>\s*<string>([^<]+)<\/string>/)?.[1];
      expect(icon).toBeTruthy();
      expect(await readFile(resolve(appPath, "..", icon!))).toEqual(await readFile(join(appPath, "dist/branding/experiential.icns")));
    }
    await page.getByRole("button", { name: "Sign in with Experiential" }).click();
    let site = await hostedPage(application!, platform.origin);
    await expect(site.getByRole("heading")).toHaveText("/signin");
    await site.getByRole("link", { name: "Sign in as Alice" }).click();
    const connect = page.getByRole("button", { name: "Connect Chat to Lab" });
    await expect.poll(() => localView(application!).then((v) => v.visible)).toBe(true);
    await expect(connect).toBeVisible();
    expect(platform.grants).toHaveLength(0);
    await connect.click();
    await expect(page.getByText("Remote gateway connected", { exact: true })).toBeVisible();
    expect(platform.grants).toHaveLength(1);
    expect(await page.evaluate(async () => JSON.stringify([await window.desktop.state(), await window.desktop.shell()]))).not.toContain("xpl_");
    const ciphertext = await readFile(join(root, "app/login.enc"));
    expect(ciphertext.includes(Buffer.from("xpl_"))).toBe(false);
    expect(decryptTestCredentials(ciphertext).binding?.userId).toBe("alice");
    expect(await page.evaluate(async () => (await window.desktop.state()).conversations)).toHaveLength(0);
    expect(await readFile(earlierIndex, "utf8")).toBe(earlierHistory);

    await application!.evaluate(({ dialog }, folder) => { dialog.showOpenDialog = async () => ({ canceled: false, filePaths: [folder] }); }, root);
    await page.getByRole("button", { name: "Choose a folder" }).click();
    const aliceChat = await page.evaluate(async () => (await window.desktop.state()).conversations[0]!.id);
    await application!.close(); application = undefined;
    page = await launch();
    await expect(page.getByText("Remote gateway connected", { exact: true })).toBeVisible();
    expect(platform.grants).toHaveLength(1);
    site = await hostedPage(application!, platform.origin);
    await site.getByRole("button", { name: "Account menu" }).click();
    await site.getByRole("button", { name: "Sign out", exact: true }).click();
    await expect(site).toHaveURL(platform.origin + "/");
    await site.getByRole("link", { name: "Chat", exact: true }).click();
    await page.getByRole("button", { name: "Sign in with Experiential" }).click();
    await expect(site.getByRole("heading")).toHaveText("/signin");
    await site.getByRole("link", { name: "Sign in as Bob" }).click();
    await page.getByRole("button", { name: "Connect Chat to Lab" }).click();
    await expect(page.getByText("Remote gateway connected", { exact: true })).toBeVisible();
    expect(platform.revoked).toContain("key-1");
    expect(decryptTestCredentials(await readFile(join(root, "app/login.enc"))).binding?.userId).toBe("bob");
    expect(await page.evaluate(async () => (await window.desktop.state()).conversations)).toHaveLength(0);
    expect(await page.evaluate((id) => window.desktop.history(id).then(() => false, () => true), aliceChat)).toBe(true);

    await site.getByRole("button", { name: "Account menu" }).click();
    await site.getByRole("link", { name: "Switch organization" }).click();
    await expect(site).toHaveURL(platform.origin + "/usage");
    await site.getByRole("link", { name: "Chat", exact: true }).click();
    await expect(page.getByRole("button", { name: "Connect Chat to Studio" })).toBeVisible();
    await page.getByRole("button", { name: "Connect Chat to Studio" }).click();
    await expect(page.getByText("Remote gateway connected", { exact: true })).toBeVisible();
    expect(platform.revoked).toContain("key-2");
    await application!.evaluate(({ dialog }, folder) => { dialog.showOpenDialog = async () => ({ canceled: false, filePaths: [folder] }); }, root);
    await page.getByRole("button", { name: "Choose a folder" }).click();
    gateway.script([{ calls: [{ name: "bash", arguments: { command: "sleep 30", timeout: 40 } }] }]);
    await page.getByRole("textbox", { name: "Message" }).fill("Wait while I sign out");
    await page.getByRole("button", { name: "Send", exact: true }).click();
    await expect(page.getByText("bash", { exact: true })).toBeVisible();
    const run = await page.evaluate(async () => (await window.desktop.state()).active!);
    const events = join(root, "app", "conversations", "by-account", run.conversationId, "runs", run.runId, "events.jsonl");
    await site.getByRole("button", { name: "Account menu" }).click();
    await site.getByRole("button", { name: "Sign out", exact: true }).click();
    await expect(site).toHaveURL(platform.origin + "/");
    expect(platform.revoked).toContain("key-3");
    await site.getByRole("link", { name: "Chat", exact: true }).click();
    await expect(page.getByRole("heading", { name: "Sign in to EXP Code" })).toBeVisible();
    await expect.poll(() => readFile(join(root, "app/login.enc")).then(() => false, () => true)).toBe(true);
    await expect.poll(async () => (await readFile(events, "utf8")).includes('"type":"run_end"')).toBe(true);
    expect(platform.requests.some((request) => request.hasAuthorization)).toBe(false);
  } finally { await application?.close(); await gateway.close(); await platform.close(); await rm(root, { recursive: true, force: true }); }
});
