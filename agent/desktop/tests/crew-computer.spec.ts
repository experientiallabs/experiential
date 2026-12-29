import { _electron as electron, expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { catalogRow } from "../../src/testing/fake-catalog.js";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import { encryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";
import { composerAction } from "./crew-chat-helpers.js";
import { openBotSettings } from "./crew-profile-tabs.js";

// The bots' model sees pictures, so screenshots reach it.
const MODELS = ["experiential-large", "experiential-small"].map((id) => ({ id, object: "model", created: 0, owned_by: "exp", supports_image_input: true }));

/** Crew on a simulated screen: CI has no display to drive, and the tests must never touch the real one. */
async function launch(root: string, gateway: FakeGateway, screen: "stub" | "stub-denied" = "stub"): Promise<{ app: ElectronApplication; page: Page }> {
  const saved = await holdTestCredentials(root);
  const app = await electron.launch({ chromiumSandbox: true,
    ...(process.env.EXP_DESKTOP_EXECUTABLE ? { executablePath: process.env.EXP_DESKTOP_EXECUTABLE, args: ["--use-mock-keychain"] } : { args: [resolve("."), "--use-mock-keychain"] }),
    env: { PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", HOME: root, TMPDIR: tmpdir(),
      ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}),
      EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl,
      EXP_CODE_DESKTOP_VARIANT: "crew", EXP_CODE_DESKTOP_ONBOARDING: "off", EXP_CODE_DESKTOP_COMPUTER: screen },
  });
  await installTestEncryption(app, root, saved ?? encryptTestCredentials({ hostedKey: "xpl_crew_test_only", baseUrl: gateway.baseUrl, savedAt: new Date().toISOString(), keyName: "test" }));
  const page = await app.firstWindow();
  await page.getByRole("button", { name: "Refresh connection", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Build your crew" })).toBeVisible();
  await page.getByRole("button", { name: "Create this crew" }).click();
  // The new crew opens its channel when it is made; open Nova after that, or the channel would replace it.
  await expect(page.getByRole("heading", { name: "Launch team is ready" })).toBeVisible();
  await page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: "Nova", exact: true }).click();
  return { app, page };
}

/** Opens Nova's Screen tab and lets Nova use this Mac. */
async function letNovaUseTheMac(page: Page): Promise<void> {
  await openBotSettings(page, "Screen");
  await page.getByRole("button", { name: /^Where Nova works:/ }).click();
  await page.getByRole("menuitemcheckbox", { name: /^This Mac/ }).click();
  await page.locator("aside.crew-settings").getByRole("region", { name: "Screen", exact: true }).getByRole("button", { name: "Turn on" }).click();
  await expect(page.locator("aside.crew-settings").getByRole("region", { name: "Screen", exact: true }).getByRole("button", { name: "Turn on" })).toHaveCount(0);
}

async function send(page: Page, text: string): Promise<void> {
  const input = page.getByRole("textbox", { name: "Message" });
  await input.fill(text);
  await input.press("Enter");
}

test("Computer use: a screenshot shows in the Screen tab and the transcript; each action class asks once", async ({}, testInfo) => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-computer-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    const launched = await launch(root, gateway);
    app = launched.app;
    const page = launched.page;
    const errors: string[] = []; page.on("pageerror", (error) => errors.push(error.message));
    await letNovaUseTheMac(page);
    await page.screenshot({ path: testInfo.outputPath("computer-screen-tab-light.png") });

    gateway.script([
      { calls: [{ name: "computer_screenshot", arguments: {} }] },
      { calls: [{ name: "computer_click", arguments: { x: 100, y: 50, target: "Send button in Mail" } }] },
      { calls: [{ name: "computer_click", arguments: { x: 100, y: 50, target: "Send button in Mail" } }] },
      { calls: [{ name: "computer_click", arguments: { x: 200, y: 80, target: "Archive button" } }] },
      { text: "I sent it and archived the thread." },
    ]);
    await send(page, "Send the draft in Mail");
    const review = page.getByRole("region", { name: "Tool approval" });
    await expect(review.getByRole("heading", { name: "Look at your screen", exact: true })).toBeVisible({ timeout: 30_000 });
    await review.getByRole("button", { name: "Allow for this chat" }).click();

    // A click names the action and its target; Deny skips it.
    await expect(review.getByRole("heading", { name: "Click on your screen", exact: true })).toBeVisible({ timeout: 30_000 });
    await expect(review).toContainText("Send button in Mail");
    await review.getByRole("button", { name: "Decline" }).click();
    // The next click asks again; Allow for this chat covers the click after it.
    await expect(review.getByRole("heading", { name: "Click on your screen", exact: true })).toBeVisible({ timeout: 30_000 });
    await review.getByRole("button", { name: "Allow for this chat" }).click();
    await expect(page.getByText("I sent it and archived the thread.")).toBeVisible({ timeout: 30_000 });
    await expect(review).toHaveCount(0);

    // The screenshot is in the transcript (one card of steps with pictures) and in the Screen tab.
    const steps = page.getByRole("region", { name: "Computer steps" });
    await expect(steps.getByRole("button", { name: /Open picture: Looked at the screen/ })).toBeVisible();
    await expect(steps.getByRole("button", { name: /Open picture: Clicked Archive button/ })).toBeVisible();
    await expect(steps.locator("img")).toHaveCount(3);
    await expect(page.getByRole("region", { name: "Screen" }).getByRole("img")).toBeVisible();
    const activity = await page.evaluate(() => window.desktop.crew.invoke("computer", "activity")) as { action: string; outcome: string }[];
    expect(activity.filter((entry) => entry.action === "Click" && entry.outcome === "done")).toHaveLength(2);
    expect(activity.filter((entry) => entry.action === "Screenshot")).toHaveLength(1);

    // The model saw the picture, and only Nova (who may use the Mac) got the tools.
    const afterShot = gateway.completions()[1]!;
    expect(JSON.stringify(afterShot.messages)).toContain("data:image/");
    expect(JSON.stringify(afterShot.tools)).toContain("computer_click");

    // The picture queue: open the first picture, step to the next with the arrow key.
    await steps.getByRole("button", { name: /Open picture: Looked at the screen/ }).click();
    const viewer = page.locator("dialog.ui-media");
    await expect(viewer).toContainText("1 of 3");
    await page.keyboard.press("ArrowRight");
    await expect(viewer).toContainText("2 of 3");
    await page.screenshot({ path: testInfo.outputPath("computer-picture-queue-light.png") });
    await page.keyboard.press("Escape");
    await expect(viewer).toHaveCount(0);
    await page.screenshot({ path: testInfo.outputPath("computer-transcript-light.png") });
    await page.emulateMedia({ colorScheme: "dark" });
    await page.screenshot({ path: testInfo.outputPath("computer-transcript-dark.png") });
    await page.emulateMedia({ colorScheme: "light" });

    // Save the turn's steps, then run them again from the Screen tab without the model.
    const before = gateway.completions().length;
    // "Save these steps" is in the reply's menu; the name field opens in the steps card.
    const reply = steps.locator("xpath=ancestor::*[@data-message][1]");
    await reply.hover(); await reply.getByRole("button", { name: "More actions" }).click();
    await page.getByRole("menuitem", { name: "Save these steps" }).click();
    await steps.getByRole("textbox", { name: "Name for these steps" }).fill("Send and archive");
    await steps.getByRole("button", { name: "Save", exact: true }).click();
    await expect(steps).toContainText("Saved these steps · next time no AI");
    const saved = page.getByRole("region", { name: "Saved steps" });
    await saved.getByRole("button", { name: "Run Send and archive" }).click();
    await expect(saved.getByRole("status")).toContainText('Ran "Send and archive": 2 steps');
    expect(gateway.completions().length).toBe(before);
    await page.screenshot({ path: testInfo.outputPath("computer-saved-steps-light.png") });

    // This chat can be pinned to no computer without changing Nova's setting.
    // The choice is in the message box's "+" menu; while pinned, a chip says so and clears it.
    await expect(page.getByRole("button", { name: "Follow the bot's setting again" })).toHaveCount(0);
    await composerAction(page, "Where this conversation works", /^No computer, this chat only/);
    await expect(page.getByRole("note").filter({ hasText: "This chat is pinned to No computer" })).toBeVisible();
    await page.getByRole("button", { name: "Follow the bot's setting again" }).click();
    await expect(page.getByRole("button", { name: "Follow the bot's setting again" })).toHaveCount(0);

    // Another bot, not allowed on the Mac, gets no computer tools.
    gateway.script([{ text: "Hello from Orin." }]);
    await page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: "Orin", exact: true }).click();
    await send(page, "Hi");
    await expect(page.getByText("Hello from Orin.")).toBeVisible({ timeout: 30_000 });
    expect(JSON.stringify(gateway.completions().at(-1)!.tools)).not.toContain("computer_click");
    expect(errors).toEqual([]);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

test("Computer use: with Repeat computer tasks without AI off, a reply offers no Save these steps and the Screen tab lists no saved steps", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-computer-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    const launched = await launch(root, gateway);
    app = launched.app;
    const page = launched.page;
    const errors: string[] = []; page.on("pageerror", (error) => errors.push(error.message));
    await letNovaUseTheMac(page);
    const toggle = async (on: boolean) => {
      await app!.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.webContents.send("desktop:event", { type: "open-settings" }));
      const dialog = page.getByRole("dialog", { name: "Settings", exact: true });
      await dialog.getByRole("tab", { name: "Computer and browser", exact: true }).click();
      const setting = dialog.getByRole("switch", { name: "Repeat computer tasks without AI" });
      if (await setting.isChecked() !== on) await setting.click();
      await expect(setting).toBeChecked({ checked: on, timeout: 10_000 });
      await page.keyboard.press("Escape");
    };
    await toggle(false);

    gateway.script([{ calls: [{ name: "computer_screenshot", arguments: {} }] }, { calls: [{ name: "computer_click", arguments: { x: 100, y: 50, target: "Send button in Mail" } }] }, { text: "Clicked Send." }]);
    await send(page, "Click Send in Mail");
    const review = page.getByRole("region", { name: "Tool approval" });
    await expect(review.getByRole("heading", { name: "Look at your screen", exact: true })).toBeVisible({ timeout: 30_000 });
    await review.getByRole("button", { name: "Allow for this chat" }).click();
    await expect(review.getByRole("heading", { name: "Click on your screen", exact: true })).toBeVisible({ timeout: 30_000 });
    await review.getByRole("button", { name: "Allow for this chat" }).click();
    await expect(page.getByText("Clicked Send.")).toBeVisible({ timeout: 30_000 });
    const reply = page.getByRole("region", { name: "Computer steps" }).locator("xpath=ancestor::*[@data-message][1]");
    const menuOf = async () => { await reply.hover(); await reply.getByRole("button", { name: "More actions" }).click(); };
    await menuOf();
    await expect(page.getByRole("menuitem", { name: "Copy" }).or(page.getByRole("menu")).first()).toBeVisible();
    await expect(page.getByRole("menuitem", { name: "Save these steps" })).toHaveCount(0);
    await page.keyboard.press("Escape");
    await openBotSettings(page, "Screen");
    await expect(page.getByRole("region", { name: "Saved steps" })).toHaveCount(0);

    // Back on, the same reply offers it again.
    await toggle(true);
    await menuOf();
    await expect(page.getByRole("menuitem", { name: "Save these steps" })).toBeVisible();
    await page.keyboard.press("Escape");
    expect(errors).toEqual([]);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

test("Computer use: Take control pauses the bot until Hand back", async ({}, testInfo) => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-computer-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    const launched = await launch(root, gateway);
    app = launched.app;
    const page = launched.page;
    await letNovaUseTheMac(page);
    await page.getByRole("region", { name: "Screen" }).getByRole("button", { name: "Take control" }).click();
    const bar = page.getByRole("status", { name: "Screen control" });
    await expect(bar).toContainText("You have the screen");

    gateway.script([{ calls: [{ name: "computer_screenshot", arguments: {} }] }, { text: "Now I can see your screen." }]);
    const before = gateway.completions().length;
    await send(page, "Look at my screen");
    const review = page.getByRole("region", { name: "Tool approval" });
    await expect(review.getByRole("heading", { name: "Look at your screen", exact: true })).toBeVisible({ timeout: 30_000 });
    await review.getByRole("button", { name: "Allow for this chat" }).click();
    // Holding the screen is said once, in the dock above the message box; the header adds nothing.
    await expect(page.getByRole("button", { name: /^Computer use:/ })).toHaveCount(0);
    // Paused: no new model request while the user has the screen.
    await page.waitForTimeout(2500);
    expect(gateway.completions().length).toBe(before + 1);
    await page.screenshot({ path: testInfo.outputPath("computer-take-control-light.png") });
    await page.emulateMedia({ colorScheme: "dark" });
    await page.screenshot({ path: testInfo.outputPath("computer-take-control-dark.png") });
    await page.emulateMedia({ colorScheme: "light" });

    await bar.getByRole("button", { name: "Hand back" }).click();
    await expect(bar).toHaveCount(0);
    await expect(page.getByText("Now I can see your screen.")).toBeVisible({ timeout: 30_000 });
    expect(gateway.completions().length).toBe(before + 2);

    // The hold covers the bot's other tools too: a file read waits until Hand back.
    await page.getByRole("region", { name: "Screen" }).getByRole("button", { name: "Take control" }).click();
    gateway.script([{ calls: [{ name: "write", arguments: { path: "notes.md", content: "hi" } }] }, { text: "Wrote the notes." }]);
    const held = gateway.completions().length;
    await send(page, "Write a note");
    await expect.poll(() => gateway.completions().length, { timeout: 30_000 }).toBe(held + 1);
    await page.waitForTimeout(2500);
    expect(gateway.completions().length).toBe(held + 1);
    await expect(review).toHaveCount(0);
    await bar.getByRole("button", { name: "Hand back" }).click();
    await expect(review.getByRole("heading", { name: "Write a file", exact: true })).toBeVisible({ timeout: 30_000 });
    await review.getByRole("button", { name: "Allow for this chat" }).click();
    await expect(page.getByText("Wrote the notes.")).toBeVisible({ timeout: 30_000 });
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

test("Computer use: the stop switch cancels a running computer action and the run ends as stopped", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-computer-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    const launched = await launch(root, gateway);
    app = launched.app;
    const page = launched.page;
    await letNovaUseTheMac(page);
    // The global shortcut is registered while computer use is on.
    const overview = await page.evaluate(() => window.desktop.crew.invoke("computer", "overview")) as { shortcut: { accelerator: string; registered: boolean } };
    expect(overview.shortcut).toEqual({ accelerator: "CommandOrControl+Shift+Escape", registered: true });

    gateway.script([{ calls: [{ name: "computer_wait", arguments: { seconds: 30 } }] }, { text: "This should not arrive." }]);
    await send(page, "Wait for the page to load");
    const working = page.getByRole("button", { name: "Computer use: Nova is using this Mac" });
    await expect(working).toBeVisible({ timeout: 30_000 });
    const started = Date.now();
    await working.click();
    await page.getByRole("menuitem", { name: "Stop computer use" }).click();
    await expect(page.getByText("You stopped this.")).toBeVisible({ timeout: 15_000 });
    expect(Date.now() - started).toBeLessThan(15_000);
    await expect(page.getByText("This should not arrive.")).toHaveCount(0);
    const activity = await page.evaluate(() => window.desktop.crew.invoke("computer", "activity")) as { action: string; outcome: string }[];
    expect(activity[0]).toMatchObject({ action: "Wait", outcome: "stopped" });
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

test("Computer use: missing permissions show as not granted, with a way to grant them", async ({}, testInfo) => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-computer-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    // The catalog says Nova's model reads text only: the Screen tab warns.
    gateway.setCatalog([catalogRow({ slug: "experiential-large", input_modalities: ["text"] })]);
    const launched = await launch(root, gateway, "stub-denied");
    app = launched.app;
    const page = launched.page;
    await letNovaUseTheMac(page);
    const permissions = page.getByRole("group", { name: "Permissions" });
    await expect(permissions).toContainText("Screen Recording");
    await expect(permissions).toContainText("Accessibility");
    await expect(permissions.getByText("Not granted", { exact: true })).toHaveCount(2);
    await expect(permissions.getByRole("button", { name: "Open System Settings" })).toHaveCount(2);
    await expect(page.getByRole("button", { name: "Watch", exact: true })).toBeDisabled();
    const note = page.getByRole("note").filter({ hasText: "can't see pictures" });
    await expect(note).toContainText("gets no screen tools");
    await page.screenshot({ path: testInfo.outputPath("computer-permissions-light.png") });
    // Its fix: Choose a model opens the bot's model settings.
    await note.getByRole("button", { name: "Choose a model" }).click();
    await expect(page.locator("aside.crew-settings").getByRole("region", { name: "Model", exact: true })).toBeVisible();
    await openBotSettings(page, "Screen");

    // A model without pictures gets no screen tools, unless the user allows it for this chat.
    gateway.script([{ text: "I can't see screens." }]);
    await send(page, "Look at my screen");
    await expect(page.getByText("I can't see screens.")).toBeVisible({ timeout: 30_000 });
    expect(JSON.stringify(gateway.completions().at(-1)!.tools)).not.toContain("computer_screenshot");
    expect(JSON.stringify(gateway.completions().at(-1)!.messages)).toContain("Your model can't see pictures");
    await note.getByRole("button", { name: "Allow in this chat" }).click();
    await expect(note).toContainText("still gets the screen tools in this chat");

    // Without the permissions the bot's tools refuse instead of acting.
    gateway.script([{ calls: [{ name: "computer_screenshot", arguments: {} }] }, { text: "I need your permission first." }]);
    await send(page, "Look at my screen");
    const review = page.getByRole("region", { name: "Tool approval" });
    await review.getByRole("button", { name: "Allow for this chat" }).click({ timeout: 30_000 });
    await expect(page.getByText("I need your permission first.")).toBeVisible({ timeout: 30_000 });
    expect(JSON.stringify(gateway.completions().at(-1)!.messages)).toContain("needs Screen Recording and Accessibility");
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

test("Local apps: a server the bot's shell started is listed in its Screen tab and stops from there", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-computer-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  const port = 40_000 + Math.floor(Math.random() * 20_000);
  try {
    const launched = await launch(root, gateway);
    app = launched.app;
    const page = launched.page;
    // Nova has no computer yet: Screen is a section of its settings.
    await openBotSettings(page, "Screen");
    gateway.script([
      { calls: [{ name: "bash", arguments: { command: `nohup node -e "require('http').createServer((q, r) => r.end('hi')).listen(${port})" > /dev/null 2>&1 &\nsleep 1` } }] },
      { text: "The server is running." },
    ]);
    await send(page, "Start a small server");
    const review = page.getByRole("region", { name: "Tool approval" });
    await review.getByRole("button", { name: "Allow for this chat" }).click({ timeout: 30_000 });
    await expect(page.getByText("The server is running.")).toBeVisible({ timeout: 30_000 });
    const apps = page.getByRole("region", { name: "Local apps" });
    await expect(apps).toContainText(`localhost:${port}`, { timeout: 15_000 });
    await apps.getByRole("button", { name: `Stop the server on localhost:${port}` }).click();
    await expect(apps).toHaveCount(0, { timeout: 15_000 });
    await expect.poll(async () => fetch(`http://127.0.0.1:${port}`).then(() => "up", () => "down"), { timeout: 10_000 }).toBe("down");
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

test("Show and tell: record from the Screen tab with narration; the bot gets the pictures, the video and what was said", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-computer-"));
  const gateway = await startFakeGateway([], [...MODELS, { id: "deepgram/nova-3", object: "model", created: 0, owned_by: "exp" }]);
  gateway.onPost((request) => request.path === "/v1/audio/transcriptions" ? { status: 200, body: { text: "Click send for every row." } } : { status: 404, body: {} });
  let app: ElectronApplication | undefined;
  try {
    const launched = await launch(root, gateway);
    app = launched.app;
    const page = launched.page;
    await letNovaUseTheMac(page);
    const section = page.getByRole("region", { name: "Show and tell" });
    await section.getByRole("checkbox", { name: "With my voice" }).check();
    await section.getByRole("button", { name: "Record" }).click();
    await expect(section.getByRole("button", { name: "Stop recording" })).toBeVisible();
    await page.waitForTimeout(2500);
    gateway.script([{ text: "I'll do that for every row." }]);
    await section.getByRole("textbox", { name: "What should the bot do with this recording" }).fill("Do this for the other rows");
    await section.getByRole("button", { name: "Stop recording" }).click();
    await expect(page.getByText("I'll do that for every row.")).toBeVisible({ timeout: 30_000 });
    const prompt = JSON.stringify(gateway.completions().at(-1)!.messages);
    expect(prompt).toContain("Do this for the other rows");
    expect(prompt).toContain("I recorded what I did, one picture a second");
    expect(prompt).toContain('While recording I said: \\"Click send for every row.\\"');
    expect(prompt).toMatch(/The video is saved at [^"]+recording-[a-z0-9]+\.webm/);
    expect(gateway.requests.some((request) => request.path === "/v1/audio/transcriptions")).toBe(true);
    await expect(section.getByRole("button", { name: /^Play recording-/ })).toBeVisible();
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});
