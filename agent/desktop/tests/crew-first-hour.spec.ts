import { _electron as electron, expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import { encryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";
import { MODELS } from "./crew-helpers.js";

/** A brand-new person's first hour in Crew: setup on, the staged model on, nothing switched off. */
async function launch(root: string, gateway: FakeGateway, signedIn = true): Promise<{ app: ElectronApplication; page: Page }> {
  const saved = await holdTestCredentials(root);
  const app = await electron.launch({ chromiumSandbox: true, args: [resolve("."), "--use-mock-keychain"], env: {
    PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", HOME: root, TMPDIR: tmpdir(),
    ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}),
    EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl,
    EXP_CODE_DESKTOP_VARIANT: "crew", EXP_CODE_DESKTOP_NOTIFICATIONS: "record", EXP_CODE_DESKTOP_DISCOVERY: "on" } });
  await app.evaluate(({ shell }) => { shell.openExternal = async () => {}; });
  await installTestEncryption(app, root, saved ?? (signedIn ? encryptTestCredentials({ hostedKey: "xpl_crew_test_only", baseUrl: gateway.baseUrl, savedAt: new Date().toISOString(), keyName: "test" }) : null));
  const page = await app.firstWindow();
  if (signedIn) await page.getByRole("button", { name: "Refresh connection", exact: true }).click();
  return { app, page };
}
const sidebar = (page: Page) => page.getByRole("navigation", { name: "Crew" });
async function send(page: Page, text: string): Promise<void> {
  const box = page.getByRole("textbox", { name: "Message" });
  await box.fill(text);
  await box.press("Enter");
}

test("Crew first hour: sign in, setup, a first reply, an approval, memory, an app, a schedule and the next step", async ({}, testInfo) => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-first-hour-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    let page: Page;
    // Signed out: one way forward, no Workspace, nothing to configure yet.
    ({ app, page } = await launch(root, gateway, false));
    await expect(page.getByRole("heading", { name: /^Sign in to / })).toBeVisible();
    await expect(sidebar(page).getByRole("button", { name: "Workspace", exact: true })).toHaveCount(0);
    await page.screenshot({ path: testInfo.outputPath("01-signed-out.png") });
    await app.close();

    // Signed in: setup makes the first bot and opens its chat; no tour follows.
    ({ app, page } = await launch(root, gateway));
    await page.getByRole("dialog", { name: "How do you want to start?" }).getByRole("button", { name: "Start fresh" }).click();
    await page.getByRole("dialog", { name: "Welcome to Crew" }).getByRole("button", { name: "Continue" }).click();
    const first = page.getByRole("dialog", { name: "Your first bot" });
    await first.getByRole("textbox", { name: "Name" }).fill("Ava");
    await first.getByRole("button", { name: "Create bot" }).click();
    await page.getByRole("dialog", { name: "Stay in the loop" }).getByRole("button", { name: "Start chatting" }).click();
    await expect(page.getByRole("heading", { name: "Say hi to Ava" })).toBeVisible();
    await page.waitForTimeout(1_000);
    await expect(page.getByRole("dialog")).toHaveCount(0);
    await expect(page.getByRole("group", { name: "Tour of Crew" })).toHaveCount(0);
    await expect(page.locator("#workspace-panel")).toBeHidden();
    await page.screenshot({ path: testInfo.outputPath("02-first-chat.png") });

    // A first reply: the call button and its one tip.
    gateway.script([{ text: "Hi! I'm Ava. What should we plan?" }]);
    await send(page, "Hi Ava");
    await expect(page.getByText("What should we plan?")).toBeVisible({ timeout: 30_000 });
    const tip = page.getByRole("note", { name: "Tip" });
    await expect(tip).toContainText("Talk to Ava instead of typing.");
    await tip.getByRole("button", { name: "Close tip" }).click();

    // A first approval, then the panel opens on what changed.
    gateway.script([{ calls: [{ name: "write", arguments: { path: "week.md", content: "# Week\n" } }] }, { text: "Saved week.md." }]);
    await send(page, "Write my week into a file");
    const review = page.getByRole("region", { name: "Tool approval" });
    await expect(review.getByRole("button", { name: "Allow once" })).toBeVisible({ timeout: 30_000 });
    await page.screenshot({ path: testInfo.outputPath("03-approval.png") });
    await review.getByRole("button", { name: "Allow once" }).click();
    await expect(page.getByText("Saved week.md.")).toBeVisible({ timeout: 30_000 });
    await expect(page.locator("#workspace-panel")).toBeVisible();
    await expect(page.locator(".crew-bp-body")).toContainText("week.md");

    // A first save to memory: one line under the reply leads to memory.
    gateway.script([{ calls: [{ name: "memory_update", arguments: { action: "add", text: "Likes plans by day" } }] }, { text: "Noted." }]);
    await send(page, "Remember that I like plans by day");
    await expect(page.getByText("Noted.")).toBeVisible({ timeout: 30_000 });
    const memoryLine = page.locator("[data-line='memory']");
    await expect(memoryLine).toContainText("Ava will remember this.");
    await page.screenshot({ path: testInfo.outputPath("04-remembered.png") });
    await memoryLine.getByRole("button", { name: "See memory" }).click();
    await expect(page.locator("aside.crew-settings")).toContainText("Likes plans by day");
    await expect(memoryLine).toHaveCount(0);
    await page.locator("aside.crew-settings .crew-settings-page-back, aside.crew-settings .crew-settings-back").first().click();

    // Talk that names an app offers to connect it, once.
    gateway.script([{ text: "I can do that once Slack is connected." }]);
    await send(page, "Can you read my Slack channels?");
    await expect(page.getByText("once Slack is connected")).toBeVisible({ timeout: 30_000 });
    const connectLine = page.locator("[data-line='connect']");
    await expect(connectLine.getByRole("button", { name: "Connect Slack" })).toBeVisible();
    await page.screenshot({ path: testInfo.outputPath("05-connect.png") });
    await connectLine.getByRole("button", { name: "Connect Slack" }).click();
    await expect(page.getByRole("dialog", { name: "Settings" })).toBeVisible();
    await page.keyboard.press("Escape");
    await expect(connectLine).toHaveCount(0);

    // A repeating request in another language offers an automation, written already.
    gateway.script([{ text: "Gern." }]);
    await send(page, "Schick mir jeden Morgen eine Wochenübersicht");
    await expect(page.getByText("Gern.")).toBeVisible({ timeout: 30_000 });
    await page.getByRole("button", { name: "Make it an automation" }).click();
    await expect(page.getByRole("dialog", { name: "What should happen?" }).getByRole("textbox")).toHaveValue("Schick mir jeden Morgen eine Wochenübersicht");
    await page.keyboard.press("Escape");

    // Home agrees with the Inbox: nothing needs you, no count; and suggests one next step.
    await sidebar(page).getByRole("button", { name: "Home", exact: true }).click();
    await expect(page.getByText("Nothing needs you right now.")).toBeVisible();
    await expect(sidebar(page).locator(".crew-inbox-row .ui-badge")).toHaveCount(0);
    await expect(page.locator("[data-next='second-bot']")).toContainText("Add a second bot");
    await page.screenshot({ path: testInfo.outputPath("06-home.png") });
    await page.locator("[data-next='second-bot']").getByRole("button", { name: "Browse bots" }).click();
    await expect(page.getByRole("dialog").first()).toBeVisible();
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});
