import { _electron as electron, expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import { encryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";

const MODELS = ["experiential-large", "experiential-small"].map((id) => ({ id, object: "model", created: 0, owned_by: "exp" }));

async function launch(root: string, gateway: FakeGateway, env: Record<string, string> = {}): Promise<{ app: ElectronApplication; page: Page }> {
  const saved = await holdTestCredentials(root);
  const app = await electron.launch({ chromiumSandbox: true, args: [resolve("."), "--use-mock-keychain"], env: {
    PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", HOME: root, TMPDIR: tmpdir(),
    ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}),
    EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl,
    EXP_CODE_DESKTOP_VARIANT: "crew", EXP_CODE_DESKTOP_NOTIFICATIONS: "record", EXP_CODE_DESKTOP_ONBOARDING: "off", EXP_CODE_DESKTOP_TOUR: "off", ...env } });
  await installTestEncryption(app, root, saved ?? encryptTestCredentials({ hostedKey: "xpl_crew_test_only", baseUrl: gateway.baseUrl, savedAt: new Date().toISOString(), keyName: "test" }));
  const page = await app.firstWindow();
  await page.getByRole("button", { name: "Refresh connection", exact: true }).click();
  return { app, page };
}
const bots = (page: Page, names: string[]) => page.evaluate(async (list) => {
  const ids: string[] = [];
  for (const [index, name] of list.entries()) ids.push((await window.desktop.crew.saveBot(null, { name, role: "", personality: "", model: "experiential-large", color: index ? "blue" : "green" })).id);
  return ids;
}, names);

test("Crew inbox: notifications open in the Inbox on its shortcut, a row opens its chat, and a New divider marks the first unseen reply", async ({}, testInfo) => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-inbox-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    let page: Page;
    ({ app, page } = await launch(root, gateway));
    const errors: string[] = []; page.on("pageerror", (error) => errors.push(error.message));
    const [ada] = await bots(page, ["Ada", "Bo"]);
    await page.reload();
    const sidebar = page.getByRole("navigation", { name: "Crew" });
    await sidebar.getByRole("button", { name: "Ada", exact: true }).click();
    // The test runner owns the system's focus, so the window reports focus as the person's would.
    await app.evaluate(({ BrowserWindow }) => { const window = BrowserWindow.getAllWindows()[0]!; window.isFocused = () => true; window.emit("focus"); });
    // A first exchange the person sees: no divider for it.
    gateway.script([{ text: "Seen reply." }]);
    const input = page.getByRole("textbox", { name: "Message" });
    await input.fill("First"); await input.press("Enter");
    await expect(page.getByText("Seen reply.")).toBeVisible({ timeout: 30_000 });
    await expect(page.getByRole("button", { name: "Stop", exact: true })).toHaveCount(0);

    // A reply lands in Ada while the person is in Bo.
    await sidebar.getByRole("button", { name: "Bo", exact: true }).click();
    gateway.script([{ text: "Unseen reply one." }]);
    await page.evaluate((id) => window.desktop.crew.send({ kind: "bot", id }, "Second"), ada!);
    // Its unread dot pulses, then stays.
    const dot = sidebar.locator(".crew-unread");
    await expect(dot).toHaveCount(1, { timeout: 30_000 });
    // A new dot carries the pulse (or has finished it); dots already there at startup never do.
    await expect.poll(() => dot.evaluate((element) => element.hasAttribute("data-inbox-settled") || getComputedStyle(element).animationName === "inbox-unread-pulse")).toBe(true);
    gateway.script([{ text: "Unseen reply two." }]);
    await page.evaluate((id) => window.desktop.crew.send({ kind: "bot", id }, "Third"), ada!);
    await expect(page.getByText("Unseen reply two.")).toHaveCount(0);
    await expect.poll(() => page.evaluate(() => window.desktop.crew.invoke("shell", "feed").then((feed) => (feed as unknown[]).length)), { timeout: 30_000 }).toBe(3);
    // The sidebar's Inbox row is the one way in: its notifications are counted there.
    await expect(sidebar.getByRole("button", { name: "Inbox, 2 unread", exact: true })).toBeVisible();

    // Cmd/Ctrl+Shift+I opens the Inbox; its Notifications list the feed. The same keys close it.
    await page.keyboard.press("ControlOrMeta+Shift+I");
    const inbox = page.getByRole("complementary", { name: "Inbox" });
    const notices = inbox.getByRole("region", { name: "Notifications" });
    await expect(notices).toBeVisible();
    await expect(notices.getByRole("region", { name: "Today" }).getByRole("button")).toHaveCount(3);
    // The reply the person saw is already read; the two others are not.
    await expect(notices.locator("[data-unread]")).toHaveCount(2);
    await page.screenshot({ path: testInfo.outputPath("inbox-notifications.png") });
    await page.keyboard.press("ControlOrMeta+Shift+I");
    await expect(inbox).toHaveCount(0);
    await page.keyboard.press("ControlOrMeta+Shift+I");
    await notices.getByRole("button", { name: /Unseen reply one/ }).click();
    await expect(inbox).toHaveCount(0);

    // Ada opens; "New" sits above the first unseen reply, below the one already seen.
    const divider = page.getByRole("separator", { name: "New replies below" });
    await expect(divider).toBeVisible();
    await expect(divider).toHaveCount(1);
    const box = async (text: string) => (await page.getByText(text).boundingBox())!.y;
    const at = (await divider.boundingBox())!.y;
    expect(at).toBeGreaterThan(await box("Seen reply."));
    expect(at).toBeLessThan(await box("Unseen reply one."));
    await page.screenshot({ path: testInfo.outputPath("inbox-divider.png") });
    // It stays while the person is here, and goes once they leave.
    await sidebar.getByRole("button", { name: "Bo", exact: true }).click();
    await sidebar.getByRole("button", { name: "Ada", exact: true }).click();
    await expect(page.getByText("Unseen reply two.")).toBeVisible();
    await expect(divider).toHaveCount(0);
    expect(errors).toEqual([]);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

test("Crew inbox: the guided tour runs once, the first chat shows one hint, and Help replays the tour and lists shortcuts", async ({}, testInfo) => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-tour-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    let page: Page;
    ({ app, page } = await launch(root, gateway, { EXP_CODE_DESKTOP_TOUR: "on" }));
    await bots(page, ["Ada"]);
    await page.reload();
    const tour = page.getByRole("group", { name: "Tour of Crew" });
    await expect(tour).toBeVisible({ timeout: 10_000 });
    const total = Number((await tour.getByText(/^1 of \d+$/).textContent())!.split(" of ")[1]);
    expect(total).toBeGreaterThanOrEqual(4);
    for (let step = 1; step <= total; step++) {
      await expect(tour.getByText(`${step} of ${total}`)).toBeVisible();
      await page.screenshot({ path: testInfo.outputPath(`inbox-tour-${step}.png`) });
      if (step === 2) {
        await tour.getByRole("button", { name: "Back" }).click();
        await expect(tour.getByText(`1 of ${total}`)).toBeVisible();
        await tour.getByRole("button", { name: "Next" }).click();
      }
      await tour.getByRole("button", { name: step === total ? "Done" : "Next" }).click();
    }
    await expect(tour).toHaveCount(0);

    // The first chat with a bot shows one hint on the message box.
    const hint = page.getByRole("note", { name: "Tip" });
    await expect(hint).toContainText("Say hi to Ada.");
    await page.screenshot({ path: testInfo.outputPath("inbox-hint.png") });
    await hint.getByRole("button", { name: "Got it" }).click();
    await expect(hint).toHaveCount(0);

    // Neither comes back.
    await page.reload();
    await expect(page.getByRole("heading", { name: "Say hi to Ada" })).toBeVisible();
    await page.waitForTimeout(2_000);
    await expect(tour).toHaveCount(0);
    await expect(hint).toHaveCount(0);

    // Cmd/Ctrl+/ shows the shortcuts.
    await page.keyboard.press("ControlOrMeta+/");
    const sheet = page.getByRole("dialog", { name: "Keyboard shortcuts" });
    await expect(sheet).toContainText("Show or hide the inbox");
    await page.screenshot({ path: testInfo.outputPath("inbox-shortcuts.png") });
    await page.keyboard.press("Escape");
    await expect(sheet).toHaveCount(0);

    // Help replays the tour; Escape skips it.
    await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.webContents.send("desktop:event", { type: "open-settings" }));
    await page.getByRole("tab", { name: "Help", exact: true }).click();
    await expect(page.getByRole("region", { name: "Keyboard shortcuts" })).toContainText("New line");
    await page.screenshot({ path: testInfo.outputPath("inbox-help.png") });
    await page.getByRole("button", { name: "Replay the tour" }).click();
    await expect(tour).toBeVisible();
    await expect(tour.getByText(/^1 of \d+$/)).toBeVisible();
    await page.keyboard.press("Escape");
    await expect(tour).toHaveCount(0);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});
