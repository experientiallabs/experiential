import { _electron as electron, expect, test, type ElectronApplication } from "@playwright/test";
import { mkdtemp, mkdir, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway } from "../../src/testing/fake-gateway.js";
import { hostedPage, localChatPage, localView, startTestPlatform } from "./platform.js";
import { encryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";

test("local file work, isolated rendering, cancellation, errors, and restart", async ({}, testInfo) => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-e2e-"));
  const workspace = join(root, "workspace"); await mkdir(workspace);
  const gateway = await startFakeGateway();
  const platform = await startTestPlatform();
  let application: ElectronApplication | undefined;
  const launch = async () => {
    const saved = await holdTestCredentials(root);
    application = await electron.launch({
      chromiumSandbox: true,
      ...(process.env.EXP_DESKTOP_EXECUTABLE ? { executablePath: process.env.EXP_DESKTOP_EXECUTABLE, args: ["--use-mock-keychain"] } : { args: ["--use-mock-keychain", resolve(".")] }),
      env: { PATH: process.env.PATH ?? "/usr/bin:/bin", HOME: root, TMPDIR: tmpdir(), ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}), EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_PLATFORM_URL: platform.origin, EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl },
    });
    await installTestEncryption(application, root, saved ?? encryptTestCredentials({ hostedKey: "xpl_desktop_test_only", baseUrl: gateway.baseUrl, savedAt: new Date().toISOString(), keyName: "test" }, platform.origin));
    const page = await localChatPage(application);
    await page.getByRole("button", { name: "Refresh connection", exact: true }).click();
    await expect(page.getByText("Remote gateway connected")).toBeVisible();
    return page;
  };
  try {
    let page = await launch();
    expect(await application!.evaluate(({ app }) => app.commandLine.hasSwitch("no-sandbox"))).toBe(false);
    const errors: string[] = []; page.on("pageerror", (error) => errors.push(error.message));
    await application!.evaluate(({ dialog }, folder) => { dialog.showOpenDialog = async () => ({ canceled: false, filePaths: [folder] }); }, workspace);
    await page.getByRole("button", { name: "Choose a folder", exact: true }).click();
    await expect(page.getByRole("textbox", { name: "Message" })).toBeVisible();
    await page.screenshot({ path: testInfo.outputPath("empty-workspace.png") });
    expect(await page.evaluate(() => ({ require: typeof (globalThis as unknown as { require?: unknown }).require, process: typeof (globalThis as unknown as { process?: unknown }).process }))).toEqual({ require: "undefined", process: "undefined" });
    gateway.script([{ calls: [{ name: "write", arguments: { path: "notes.md", content: "# Local result\nThe desktop agent wrote this file.\n" } }] }, { text: "## Done\nCreated **notes.md** in your folder.\n\n<script>window.compromised = true</script>\n\n![remote](https://example.invalid/pixel)\n\n[Example](https://example.invalid/guide)" }]);
    await page.getByRole("textbox", { name: "Message" }).fill("Create a notes file in this folder");
    await page.getByRole("button", { name: "Send", exact: true }).click();
    await expect(page.getByText("Created notes.md in your folder.", { exact: false })).toBeVisible({ timeout: 30_000 });
    await expect(page.getByRole("button", { name: "Stop", exact: true })).toHaveCount(0);
    expect(await readFile(join(workspace, "notes.md"), "utf8")).toContain("desktop agent");
    expect(await page.evaluate(() => (window as unknown as { compromised?: boolean }).compromised)).toBeUndefined();
    await expect(page.locator('img[src^="http"]')).toHaveCount(0);
    expect(await page.evaluate(() => "openLink" in window.desktop)).toBe(false);
    await page.getByRole("button", { name: "Example", exact: true }).click();
    await expect(page.getByRole("status").filter({ hasText: "Link copied. Paste it into your browser." })).toBeVisible();
    expect(await page.evaluate(async () => {
      const state = await window.desktop.state();
      return window.desktop.preview(state.conversations[0]!.id, "../config/credentials.json").then(() => false, () => true);
    })).toBe(true);
    await page.getByRole("button", { name: "notes.md", exact: true }).click();
    await expect(page.getByRole("dialog")).toContainText("The desktop agent wrote this file.");
    await page.getByRole("button", { name: "Close preview" }).click();
    await page.getByRole("button", { name: "notes.md", exact: true }).click();
    await page.keyboard.press("Escape");
    await expect(page.getByRole("dialog")).toHaveCount(0);
    await page.screenshot({ path: testInfo.outputPath("local-conversation.png") });
    expect(errors).toEqual([]);
    await application!.close(); application = undefined;
    page = await launch();
    await expect(page.getByText("Created notes.md in your folder.", { exact: false })).toBeVisible();
    gateway.script([{ text: "The notes file is still here." }]);
    await page.getByRole("textbox", { name: "Message" }).fill("What did you create?");
    await page.getByRole("button", { name: "Send", exact: true }).click();
    await expect(page.getByText("The notes file is still here.", { exact: true })).toBeVisible({ timeout: 30_000 });
    expect(JSON.stringify(gateway.completions().at(-1))).toContain("Create a notes file");
    await expect(page.getByRole("button", { name: "Stop", exact: true })).toHaveCount(0);
    gateway.script([{ calls: [{ name: "bash", arguments: { command: "sleep 30", timeout: 40 } }] }]);
    await page.getByRole("textbox", { name: "Message" }).fill("Wait for a while");
    await page.getByRole("button", { name: "Send", exact: true }).click();
    await expect(page.getByText("bash", { exact: true })).toBeVisible({ timeout: 30_000 });
    const active = await page.evaluate(async () => (await window.desktop.state()).active);
    expect(active).toBeTruthy();
    await page.getByRole("textbox", { name: "Message" }).fill("My next question");
    const site = await hostedPage(application!, platform.origin);
    const nav = site.getByRole("navigation", { name: "Platform" });
    const local = () => localView(application!);
    const chatLink = nav.getByRole("link", { name: "Chat" });
    await expect(chatLink).toHaveAttribute("aria-current", "page");
    await expect(page.getByRole("navigation", { name: "Desktop destinations" })).toHaveCount(0);
    const checkBounds = async () => {
      await expect.poll(async () => {
        const box = await site.locator("[data-exp-code-chat-outlet]").boundingBox();
        const view = await local();
        return !!box && view.visible && ["x", "y", "width", "height"].every((key) => {
          const k = key as keyof typeof box;
          return Math.abs(view.bounds[k] - box[k]) <= 1;
        });
      }).toBe(true);
    };
    await checkBounds();
    await site.getByRole("link", { name: "No-content navigation" }).click({ noWaitAfter: true });
    await expect.poll(() => platform.requests.some((r) => r.path === "/no-content")).toBe(true);
    await checkBounds();
    await expect(page.getByRole("textbox", { name: "Message" })).toHaveValue("My next question");
    const expanded = (await local()).bounds.x;
    await site.getByRole("button", { name: "Toggle sidebar" }).click();
    await checkBounds();
    expect((await local()).bounds.x).toBeLessThan(expanded);
    await site.getByRole("button", { name: "Change appearance" }).click();
    await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");
    expect(await page.evaluate(() => document.documentElement.style.getPropertyValue("--color-accent"))).toBe("#50e3c2");
    for (const [open, close] of [["Account menu", "Close menu"], ["Show credit offer", "Dismiss offer"]] as const) {
      await site.getByRole("button", { name: open }).click();
      const button = site.getByRole("button", { name: close });
      await expect.poll(async () => {
        const popup = await button.locator("..").boundingBox();
        const { visible, bounds } = await local();
        return !!popup && visible && (bounds.x >= popup.x + popup.width || bounds.x + bounds.width <= popup.x ||
          bounds.y >= popup.y + popup.height || bounds.y + bounds.height <= popup.y);
      }).toBe(true);
      await expect(page.getByRole("textbox", { name: "Message" })).toHaveValue("My next question");
      await button.click();
      await checkBounds();
    }
    await site.getByRole("button", { name: "Open dialog" }).click();
    await expect.poll(async () => (await local()).visible).toBe(false);
    await site.getByRole("button", { name: "Close dialog" }).click();
    await checkBounds();
    await nav.getByRole("link", { name: "Models" }).click();
    await expect(site.getByRole("heading")).toHaveText("/models");
    await expect.poll(async () => (await local()).visible).toBe(false);
    expect(await site.evaluate(() => [typeof window.desktop, typeof process, typeof require])).toEqual(["undefined", "undefined", "undefined"]);
    await site.getByRole("button", { name: "Open Chat in page" }).click();
    await expect(chatLink).toHaveAttribute("aria-current", "page");
    await checkBounds();
    await expect(page.getByRole("textbox", { name: "Message" })).toHaveValue("My next question");
    expect(await page.evaluate(async () => (await window.desktop.state()).active)).toEqual(active);
    for (const name of ["Usage", "Settings"]) {
      if (name === "Settings") await site.getByRole("button", { name: "Account menu" }).click();
      await site.getByRole("link", { name, exact: true }).click();
      await expect(site.getByRole("heading")).toHaveText("/" + name.toLowerCase());
      await expect.poll(async () => (await local()).visible).toBe(false);
    }
    await chatLink.click();
    await checkBounds();
    await expect(page.getByRole("textbox", { name: "Message" })).toHaveValue("My next question");
    expect(platform.requests.filter((r) => r.desktopChat).every((r) => r.path === "/chat")).toBe(true);
    await page.getByRole("button", { name: "Stop", exact: true }).click();
    await expect(page.getByText("Stopped. Send a message to continue.")).toBeVisible({ timeout: 15_000 });
    await expect(page.getByRole("button", { name: "Stop", exact: true })).toHaveCount(0);
    gateway.script([{ status: 400, error: "The test gateway refused this request." }]);
    await page.getByRole("textbox", { name: "Message" }).fill("Show a failure");
    await page.getByRole("button", { name: "Send", exact: true }).click();
    await expect(page.getByText("The run ended with an error.")).toBeVisible({ timeout: 30_000 });
    await expect(page.getByRole("button", { name: "Stop", exact: true })).toHaveCount(0);
    gateway.script([{ calls: [{ name: "bash", arguments: { command: "sleep 30", timeout: 40 } }] }]);
    await page.getByRole("textbox", { name: "Message" }).fill("Wait while the app is interrupted");
    await page.getByRole("button", { name: "Send", exact: true }).click();
    await expect(page.getByTestId("turn").last().getByText("bash", { exact: true })).toBeVisible({ timeout: 30_000 });
    const appProcess = application!.process();
    const exited = new Promise<void>((resolve) => appProcess.once("exit", () => resolve()));
    appProcess.kill("SIGKILL"); await exited; application = undefined;
    page = await launch();
    await expect(page.getByText("This run was interrupted. Review its work before continuing.")).toBeVisible();
    gateway.script([{ text: "Recovered after the app interruption." }]);
    await page.getByRole("textbox", { name: "Message" }).fill("Continue safely");
    await page.getByRole("button", { name: "Send", exact: true }).click();
    await expect(page.getByText("Recovered after the app interruption.")).toBeVisible({ timeout: 30_000 });
  } finally {
    await application?.close(); await platform.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});
